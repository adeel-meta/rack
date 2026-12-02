"""File backed status for long offline video runs."""
import asyncio
import json
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.cv.video_pipeline import VideoRunCancelled, video_test_pipeline
from app.db.database import SessionLocal

logger = logging.getLogger(__name__)
_run_lock = threading.Lock()
_active = set()
_cancelled = set()
_preview_lock = threading.Lock()
_previews = {}
PREVIEW_BUFFER_SEC = 2.0


def publish_preview(job_id, timestamp_sec, jpeg):
    """Keep a bounded sequence instead of overwriting frames during CPU bursts."""
    with _preview_lock:
        frames = _previews.setdefault(job_id, deque(maxlen=240))
        sequence = frames[-1][0] + 1 if frames else 0
        frames.append((sequence, timestamp_sec, jpeg, time.monotonic()))


def _path(job_id):
    directory = Path(settings.media_dir) / "video_jobs"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{job_id}.json"


def read_status(job_id):
    path = _path(job_id)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["status"] in {"queued", "running"} and job_id not in _active:
        data["status"] = "interrupted"
        data["error"] = "The server restarted before this run finished. Upload the video again."
        save_status(data)
    return data


def save_status(data):
    path = _path(data["job_id"])
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def queue_job(job_id, filename, camera_id):
    _active.add(job_id)
    data = {"job_id": job_id, "status": "queued", "phase": "queued",
            "source_video": filename, "camera_id": camera_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "processed_frames": 0, "total_frames": 0,
            "logs": [f"Upload saved: {filename}"]}
    save_status(data)
    return data


def _remove_cancelled_source(filename):
    for active_id in tuple(_active):
        status = read_status(active_id)
        if (status and status.get("source_video") == filename and
                status.get("status") in {"queued", "running"}):
            return
    (Path(settings.media_dir) / "uploads" / filename).unlink(missing_ok=True)


def cancel_previous_jobs(camera_id):
    """Replace this camera's active runs without interrupting other cameras."""
    sources = set()
    for job_id in tuple(_active):
        status = read_status(job_id)
        if (not status or status.get("camera_id") != camera_id or
                status.get("status") not in {"queued", "running"}):
            continue
        _cancelled.add(job_id)
        sources.add(status["source_video"])
        if status["status"] == "queued":
            status["status"] = "cancelled"
            status["phase"] = "cancelled"
            status["error"] = "A newer video was uploaded."
            save_status(status)
    for filename in sources:
        _remove_cancelled_source(filename)
    return len(sources)


def source_has_active_job(filename):
    """Whether an in-process video job still needs this uploaded source."""
    for job_id in tuple(_active):
        status = read_status(job_id)
        if (status and status.get("source_video") == filename and
                status.get("status") in {"queued", "running"}):
            return True
    return False


def active_job_for_source(filename):
    """Return the existing run so repeated clicks do not queue the same source again."""
    for job_id in tuple(_active):
        status = read_status(job_id)
        if (status and status.get("source_video") == filename and
                status.get("status") in {"queued", "running"}):
            return status
    return None


async def stream_preview(job_id):
    """Play completed frames in source order with a small inference buffer."""
    preview = Path(settings.media_dir) / "snapshots" / f"preview_{job_id}.jpg"
    last_modified = None
    sequence = -1
    anchor_source = None
    anchor_wall = None
    due_sequence = None
    due_at = None
    while True:
        status = read_status(job_id)
        finished = status is None or status["status"] in {"completed", "failed", "interrupted", "cancelled"}
        if status and status["status"] in {"failed", "interrupted", "cancelled"}:
            break
        with _preview_lock:
            frames = list(_previews.get(job_id, ()))
        pending = [frame for frame in frames if frame[0] > sequence]
        if pending:
            if sequence >= 0 and sequence + 1 < pending[0][0]:
                anchor_source = None
                anchor_wall = None
            if anchor_source is None:
                if not finished and pending[-1][1] - pending[0][1] < PREVIEW_BUFFER_SEC:
                    await asyncio.sleep(0.02)
                    continue
                # A newly connected viewer starts close to the current output.
                cutoff = pending[-1][1] - PREVIEW_BUFFER_SEC
                pending = [frame for frame in pending if frame[1] >= cutoff]
                anchor_source = pending[0][1]
                anchor_wall = time.monotonic()
                due_sequence = None
            seq, source_time, frame, _ = pending[0]
            if due_sequence != seq:
                elapsed = frames[-1][3] - frames[0][3]
                span = frames[-1][1] - frames[0][1]
                # Match sustained production speed before the buffer empties.
                # Keep source timestamps honest; only preview playback is paced.
                rate = span / elapsed if elapsed > 0.1 and span > 0 else 1.0
                backlog = frames[-1][1] - source_time
                speed = max(0.1, min(1.5, rate * (0.9 + 0.05 * backlog)))
                due_at = max(anchor_wall, time.monotonic()) + max(0.0, source_time - anchor_source) / speed
                due_sequence = seq
            delay = due_at - time.monotonic()
            if delay > 0:
                await asyncio.sleep(min(delay, 0.1))
                continue
            sequence = seq
            anchor_source = source_time
            anchor_wall = due_at
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(frame)).encode("ascii") + b"\r\n\r\n" + frame + b"\r\n")
            continue
        if frames:
            if finished:
                break
            await asyncio.sleep(0.02)
            continue
        if status and status.get("buffered_preview") and not finished:
            await asyncio.sleep(0.02)
            continue
        # Completed runs and older workers still have a static snapshot.
        try:
            modified = preview.stat().st_mtime_ns
            if modified != last_modified:
                frame = preview.read_bytes()
                last_modified = modified
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(frame)).encode("ascii") + b"\r\n\r\n" + frame + b"\r\n")
        except FileNotFoundError:
            pass

        if finished:
            break
        await asyncio.sleep(0.05)


def run_job(job_id, video_path, camera_id, station_id, sample_fps, use_calibration=True):
    _active.add(job_id)
    data = read_status(job_id)
    db = None
    try:
        with _run_lock:
            if job_id in _cancelled or data["status"] == "cancelled":
                raise VideoRunCancelled("A newer video was uploaded")
            data["status"] = "running"
            data["buffered_preview"] = True
            data["logs"].append("Model inference and station rules started")
            save_status(data)

            def progress(update):
                old_phase = data.get("phase")
                data.update(update)
                if update["phase"] != old_phase:
                    data["logs"].append(f"{update['phase'].capitalize()} started")
                elif (update.get("timestamp_sec") is not None and
                      (update.get("sampled_frames") == 1 or
                       update["timestamp_sec"] - data.get("last_log_timestamp_sec", -10) >= 10)):
                    data["logs"].append(
                        f"Video {update['timestamp_sec']:.1f}s: {update['sampled_frames']} sampled frames, "
                        f"state {update['station_state']}, {update['events_count']} events"
                    )
                    data["last_log_timestamp_sec"] = update["timestamp_sec"]
                save_status(data)

            db = SessionLocal()
            report = video_test_pipeline.run_video_file(
                db=db, video_path=video_path, camera_id=camera_id,
                station_id=station_id, sample_fps=sample_fps,
                progress_callback=progress, preview_id=job_id,
                use_calibration=use_calibration,
                cancel_check=lambda: job_id in _cancelled,
                preview_callback=lambda timestamp, jpeg: publish_preview(job_id, timestamp, jpeg),
            )
            data["report"] = report
            data["status"] = "completed"
            data["phase"] = "completed"
            data["logs"].append(f"Completed: {len(report['generated_events'])} rule events; report saved")
            save_status(data)
    except VideoRunCancelled as exc:
        if db:
            db.rollback()
        data["status"] = "cancelled"
        data["phase"] = "cancelled"
        data["error"] = str(exc)
        data["logs"].append(f"Cancelled: {exc}")
        save_status(data)
    except Exception as exc:
        logger.exception("Video test job %s failed", job_id)
        if db:
            db.rollback()
        data["status"] = "failed"
        data["error"] = str(exc)
        data["logs"].append(f"Failed: {exc}")
        save_status(data)
    finally:
        if db:
            db.close()
        _active.discard(job_id)
        _cancelled.discard(job_id)
        if data and data.get("status") == "cancelled":
            _remove_cancelled_source(data["source_video"])
        # Keep only the most recent run's buffer; completed runs have an MP4.
        with _preview_lock:
            if data and data.get("status") == "cancelled":
                _previews.pop(job_id, None)
            for previous in list(_previews):
                if previous != job_id and previous not in _active:
                    _previews.pop(previous, None)
