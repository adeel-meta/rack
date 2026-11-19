import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.cv.attribution import AttributionEngine
from app.cv.calibration import calibration_status
from app.cv.detector import AllRackDetector, Detection
from app.cv.face_service import enrolled_roster
from app.cv.state_machine import StationStateMachine
from app.cv.tracker import TrackedObject
from app.cv.byte_tracker import ByteTrackMultiCameraTracker
from app.cv.track_identity import TrackIdentityService
from app.cv.deferred_identity import DeferredIdentityResolver
from app.cv.zones import evaluate_equipment_zones
from app.db.models import Camera, ComplianceEvent, Member, Station, SystemPolicy, VideoInferenceJob
from app.services.rule_engine import apply_rule_for_event

# BGR colors for OpenCV annotation rendering
CLASS_COLORS_BGR = {
    "Person": (214, 74, 0),       # Cobalt Blue (#004ac6)
    "Dumbbell": (163, 222, 78),   # Mint Green (#4edea3)
    "Barbell": (99, 106, 0),      # Teal (#006a63)
    "Leg Press": (95, 185, 255),  # Amber Gold (#ffb95f)
    "Smith Machine": (255, 198, 173),  # Light Cobalt (#adc6ff)
}


def frame_stride_for_fps(native_fps: float, sample_fps: float) -> int:
    """Map the selected analysis cadence to source frames."""
    return max(1, int(round(native_fps / max(0.5, sample_fps))))


def playback_timing(output_frames: int, native_fps: float, last_timestamp_sec: float) -> tuple[float, float]:
    """Return output duration and PTS scale for variable-frame-rate sources."""
    raw_duration = output_frames / max(1.0, native_fps)
    duration = max(raw_duration, last_timestamp_sec + 1 / max(1.0, native_fps))
    return duration, duration / raw_duration if raw_duration else 1.0


class VideoRunCancelled(Exception):
    """A newer upload replaced this video run."""


class OverlappedDetection:
    """Run one model call at a time while the caller keeps publishing frames."""

    def __init__(self, detect: Callable[..., Any]):
        self._detect = detect
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-detect")
        self._pending = None
        self._meta = None

    def running(self) -> bool:
        return self._pending is not None and not self._pending.done()

    def submit(self, *args, meta: Optional[Dict[str, Any]] = None) -> None:
        if self._pending is not None:
            raise RuntimeError("A detection is already in flight")
        self._meta = meta
        self._pending = self._executor.submit(self._detect, *args)

    def poll(self):
        """Return the finished call without waiting. None while it is still running."""
        if self._pending is None or not self._pending.done():
            return None
        result = self._pending.result()
        meta = self._meta
        self._pending = None
        self._meta = None
        return result, meta

    def finish(self):
        if self._pending is None:
            return None
        result = (self._pending.result(), self._meta)
        self._pending = None
        self._meta = None
        return result

    def close(self) -> None:
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)


class H264PipeWriter:
    """Encode annotated frames once, directly into browser-playable H.264."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        width, height = size
        self.path = path
        self.process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error", "-f", "rawvideo",
                "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", str(fps), "-i", "pipe:0", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                "-threads", "2", "-pix_fmt", "yuv420p", str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        try:
            self.process.stdin.write(memoryview(frame).cast("B"))
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("H.264 encoder stopped while writing video") from exc

    def close(self) -> None:
        self.process.stdin.close()
        self.process.stdin = None
        try:
            _, stderr = self.process.communicate(timeout=1800)
        except subprocess.TimeoutExpired as exc:
            self.process.kill()
            self.process.communicate()
            raise RuntimeError("H.264 encoder timed out") from exc
        if self.process.returncode:
            raise RuntimeError(f"H.264 encoder failed: {stderr.decode(errors='replace')[-500:]}")

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        if self.process.stdin is not None:
            self.process.stdin.close()
            self.process.stdin = None
        self.process.wait()
        self.path.unlink(missing_ok=True)

    def __del__(self):
        if getattr(self, "process", None) is not None:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            if self.process.returncode:
                self.path.unlink(missing_ok=True)


class OfflineVideoTestPipeline:
    """
    Processes pre-recorded CCTV / gym video files (.mp4, .mov, .avi) through the full
    ALL Rack CV workflow when live RTSP streams are unavailable:
      Decode Video Frames -> YOLOv8s + CCTV Dumbbell Detection -> ByteTrack + ReID Member Matching
      -> Polygon Zone Evaluation -> Station State Machine (FSM) -> Person Attribution & INCONCLUSIVE Gate
      -> Annotated H.264 MP4 Video + Keyframe JPG Rendering -> Database Event Persistence.
    """

    def __init__(self, detector: Optional[AllRackDetector] = None):
        self.detector = detector or AllRackDetector()
        self.face_service = TrackIdentityService()

    @staticmethod
    def list_sample_videos() -> List[Dict[str, Any]]:
        sample_dir = Path(settings.media_dir) / "sample_videos"
        sample_dir.mkdir(parents=True, exist_ok=True)
        catalog = [
            {
                "filename": "cam01_dumbbell_rack.mp4",
                "camera_id": "CAM_01",
                "station_id": "STA_01",
                "title": "Camera View 1 — Primary Dumbbell Rack CCTV (10s, 1280x720)",
                "description": "Wide overhead CCTV feed of 3-tier dumbbell rack with 2 members un-racking & returning dumbbells.",
            },
            {
                "filename": "cam02_secondary_dumbbells.mp4",
                "camera_id": "CAM_02",
                "station_id": "STA_02",
                "title": "Camera View 2 — Secondary Dumbbell Rack CCTV (10s, 1280x720)",
                "description": "Secondary dumbbell rack & benches with multiple members and displaced floor dumbbells.",
            },
            {
                "filename": "cam03_leg_press_squat.mp4",
                "camera_id": "CAM_03",
                "station_id": "STA_03",
                "title": "Camera View 3 — Leg Press + Guided Squat (Smith Machine) CCTV (10s, 1280x720)",
                "description": "Foreground Left Leg Press + Foreground Right Smith Machine with active member sets.",
            },
        ]
        result = []
        for item in catalog:
            p = sample_dir / item["filename"]
            result.append(
                {
                    **item,
                    "exists": p.exists(),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0,
                    "source_url": f"/media/sample_videos/{item['filename']}" if p.exists() else None,
                }
            )
        return result

    @staticmethod
    def _draw_annotated_frame(
        frame_bgr: np.ndarray,
        camera_id: str,
        station_name: str,
        timestamp_sec: float,
        current_state: str,
        polygon_zones: Dict[str, List[List[float]]],
        tracks: List[TrackedObject],
        members_by_id: Dict[str, Dict],
        latest_event_banner: Optional[str] = None,
    ) -> np.ndarray:
        import cv2

        annotated = frame_bgr.copy()
        h, w = annotated.shape[:2]

        # A rack zone is a saved user calibration, never a model detection.
        if polygon_zones.get("calibrated"):
            rack_poly = polygon_zones.get("rack_home_polygon", [])
            if len(rack_poly) >= 3:
                pts = np.array([[int(px * w), int(py * h)] for px, py in rack_poly], dtype=np.int32)
                overlay = annotated.copy()
                zone_color = (
                    (163, 222, 78)
                    if current_state in ("COMPLIANT", "RESTORED")
                    else ((95, 185, 255) if current_state in ("IN_USE", "BETWEEN_SETS_GRACE") else (26, 26, 186))
                )
                cv2.fillPoly(overlay, [pts], zone_color)
                cv2.addWeighted(overlay, 0.16, annotated, 0.84, 0, annotated)
                cv2.polylines(annotated, [pts], isClosed=True, color=zone_color, thickness=2)
                cv2.putText(
                    annotated,
                    f"SAVED RACK ZONE ({station_name})",
                    (int(pts[0][0]) + 8, max(24, int(pts[0][1]) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA,
                )
            floor_poly = polygon_zones.get("floor_drop_polygon", [])
            if len(floor_poly) >= 3:
                floor_pts = np.array([[int(px * w), int(py * h)] for px, py in floor_poly], dtype=np.int32)
                cv2.polylines(annotated, [floor_pts], isClosed=True, color=(0, 185, 255), thickness=2)
                cv2.putText(annotated, "SAVED FLOOR ZONE", tuple(floor_pts[0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 185, 255), 2, cv2.LINE_AA)

        # 2. Draw tracked bounding boxes (Person, Dumbbell, Barbell, Leg Press, Smith Machine)
        for trk in tracks:
            x1, y1, x2, y2 = trk.bbox_xyxy
            px1, py1 = int(x1 * w), int(y1 * h)
            px2, py2 = int(x2 * w), int(y2 * h)
            color = CLASS_COLORS_BGR.get(trk.class_name, (163, 222, 78))

            cv2.rectangle(annotated, (px1, py1), (px2, py2), color, 2)

            if trk.class_name == "Person" and trk.member_id and trk.member_id in members_by_id:
                m_info = members_by_id[trk.member_id]
                label = f"{trk.member_id} {m_info['short_name']} | Verified | score {trk.match_score:.2f} | {trk.local_track_id}"
            else:
                z_eval = evaluate_equipment_zones(trk.center, polygon_zones) if polygon_zones.get("calibrated") else None
                z_tag = ("FLOOR" if z_eval["in_floor_drop"] else
                         ("RACKED" if z_eval["in_rack_home"] else "ACTIVE")) if z_eval else None
                label = (
                    f"{trk.class_name} #{trk.track_id} [{trk.confidence:.2f}]" + (f" ({z_tag})" if z_tag else "")
                    if trk.class_name in ("Dumbbell", "Barbell")
                    else f"{trk.class_name} #{trk.track_id} [{trk.confidence:.2f}]"
                )
            if trk.class_name == "Person":
                if not trk.member_id:
                    label = f"Person | {trk.verification_state.title()} | {trk.local_track_id}"
                if trk.detection_source == "MOTION":
                    label = label.replace(f"[{trk.confidence:.2f}]", "[motion]")
                if trk.coast_frames:
                    label += " ~"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            lbl_y1 = max(0, py1 - th - 10)
            cv2.rectangle(annotated, (px1, lbl_y1), (min(w - 1, px1 + tw + 12), py1), color, -1)
            cv2.putText(
                annotated,
                label,
                (px1 + 6, max(12, py1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255) if trk.class_name == "Person" else (48, 28, 11),
                1,
                cv2.LINE_AA,
            )

        # 3. Draw Top HUD Bar
        cv2.rectangle(annotated, (0, 0), (w, 46), (48, 28, 11), -1)
        display_state = (current_state if polygon_zones.get("calibrated") else
                         "DETECTION ONLY" if polygon_zones.get("calibration_disabled") else "UNCALIBRATED")
        hud_left = f"ALL RACK CV PIPELINE  |  {camera_id}  |  t={timestamp_sec:05.2f}s  |  STATE: {display_state}"
        cv2.putText(
            annotated,
            hud_left,
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (163, 222, 78),
            2,
            cv2.LINE_AA,
        )

        # 4. Draw Bottom Event Banner if a transition occurred
        if latest_event_banner:
            cv2.rectangle(annotated, (0, h - 42), (w, h), (48, 28, 11), -1)
            cv2.putText(
                annotated,
                latest_event_banner,
                (16, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated

    def run_video_file(
        self,
        db: Session,
        video_path: str,
        camera_id: str = "CAM_01",
        station_id: Optional[str] = None,
        sample_fps: float = 5.0,
        grace_override_sec: Optional[float] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        preview_id: Optional[str] = None,
        use_calibration: bool = True,
        cancel_check: Optional[Callable[[], bool]] = None,
        preview_callback: Optional[Callable[[float, bytes], None]] = None,
    ) -> Dict[str, Any]:
        """
        Runs the end-to-end ALL Rack CV pipeline on a video file and produces:
        - Annotated H.264 MP4 video (`/media/clips/annotated_<cam>_<job>.mp4`)
        - Annotated keyframe JPG snapshot (`/media/snapshots/keyframe_<cam>_<job>.jpg`)
        - Full frame-by-frame detection & state timeline
        - Persisted ComplianceEvent records in the database
        """
        import cv2

        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if self.detector._yolo_model is None:
            raise RuntimeError("Primary YOLO model is unavailable; cannot test this video")

        station = (
            db.query(Station).filter(Station.id == station_id, Station.camera_id == camera_id).first()
            if station_id
            else db.query(Station).filter(Station.camera_id == camera_id).first()
        )
        if not station:
            raise ValueError(f"No station configured for {camera_id}")

        policy = db.query(SystemPolicy).first()
        roster, templates = enrolled_roster(db)
        if templates:
            self.face_service.ensure_available()
        members_by_id = {m["id"]: m for m in roster}

        attribution_engine = AttributionEngine(
            min_state_confidence=policy.min_state_confidence if policy else 0.70,
            min_attribution_margin=self.face_service.min_margin,
        )

        # Use a short grace window when testing short 10s clips if requested, else station config
        effective_grace = (
            int(grace_override_sec)
            if grace_override_sec is not None
            else (station.grace_period_sec if station else 180)
        )
        detection_zones = station.polygon_zones or {}
        calibration = calibration_status(detection_zones, camera_id, path.name)
        if use_calibration and not calibration["valid"]:
            raise ValueError("Invalid calibration: " + " ".join(calibration["errors"]))
        polygon_zones = dict(detection_zones) if use_calibration else {"calibration_disabled": True}
        if not use_calibration:
            calibration = {"valid": False, "errors": ["Calibrated rules were disabled for this run."], "mode": "disabled"}

        fsm = StationStateMachine(
            station_id=station.id if station else "STA_01",
            polygon_zones=polygon_zones,
            grace_period_sec=effective_grace,
            displacement_window_sec=station.displacement_window_sec if station else 300,
            restoration_confirm_frames=settings.restoration_confirm_frames,
        )

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        if use_calibration:
            calibration = calibration_status(detection_zones, camera_id, path.name, (width, height))
            if not calibration["valid"]:
                cap.release()
                raise ValueError("Invalid calibration: " + " ".join(calibration["errors"]))
        duration_sec = round(total_frames / max(1.0, native_fps), 2)
        if progress_callback:
            progress_callback({"phase": "processing", "total_frames": total_frames, "duration_sec": duration_sec, "processed_frames": 0})
        # The requested sampling rate controls model inference as well as rules.
        # Running the model every third frame made CPU jobs many times slower than
        # the source video even when the user selected a 1 FPS analysis.
        tracking_fps = min(native_fps, max(5.0, min(sample_fps, 10.0)))
        detect_stride = frame_stride_for_fps(native_fps, tracking_fps)
        tracker = ByteTrackMultiCameraTracker(
            tracking_fps=tracking_fps,
            max_age_sec=settings.person_track_buffer_sec,
        )
        deferred_identity = DeferredIdentityResolver(tracker.run_id)
        output_fps = float(native_fps)

        job_id = uuid.uuid4().hex[:8].upper()
        clips_dir = Path(settings.media_dir) / "clips"
        snaps_dir = Path(settings.media_dir) / "snapshots"
        clips_dir.mkdir(parents=True, exist_ok=True)
        snaps_dir.mkdir(parents=True, exist_ok=True)

        intermediate_mp4_path = clips_dir / f"raw_{camera_id.lower()}_{job_id}.mp4"
        final_mp4_name = f"annotated_{camera_id.lower()}_{job_id}.mp4"
        final_mp4_path = clips_dir / final_mp4_name
        keyframe_jpg_name = f"keyframe_{camera_id.lower()}_{job_id}.jpg"
        keyframe_jpg_path = snaps_dir / keyframe_jpg_name
        preview_path = snaps_dir / f"preview_{preview_id}.jpg" if preview_id else None

        out_w, out_h = 960, 540
        writer = H264PipeWriter(intermediate_mp4_path, output_fps, (out_w, out_h))

        start_wall = time.time()
        last_preview_source = -1.0
        prev_rgb: Optional[np.ndarray] = None
        frame_idx = 0
        output_frames = 0
        sampled_count = 0
        last_source_timestamp_sec = 0.0

        class_counts: Dict[str, int] = {}
        class_conf_sums: Dict[str, float] = {}
        timeline: List[Dict[str, Any]] = []
        generated_events: List[Dict[str, Any]] = []
        latest_banner: Optional[str] = None
        keyframe_saved = False
        event_snapshot_path: Optional[Path] = None
        last_tracks: List[TrackedObject] = []
        last_state = fsm.state
        last_transition_occurred = False
        applied_detection = False

        def apply_detection(detections, meta) -> None:
            nonlocal latest_banner, event_snapshot_path, last_state, last_transition_occurred
            nonlocal last_tracks, sampled_count, applied_detection
            nonlocal roster, templates, members_by_id

            applied_detection = True
            rule_timestamp_sec = meta["timestamp_sec"]
            rule_frame_idx = meta["frame_index"]
            rule_frame_bgr = meta["frame_bgr"]
            # Refresh database state on every sampled frame, not once per video.
            # populate_existing in enrolled_roster bypasses stale ORM identities.
            roster, templates = enrolled_roster(db)
            members_by_id = {m["id"]: m for m in roster}
            for d in detections:
                class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
                class_conf_sums[d.class_name] = class_conf_sums.get(d.class_name, 0.0) + d.confidence

            fresh_tracks = tracker.update(
                camera_id=camera_id,
                detections=detections,
                checked_in_roster=roster,
                timestamp_sec=rule_timestamp_sec,
                frame_size=meta["frame_size"],
            )
            identity_tracks = list(tracker.active_tracks.get(camera_id, []))
            identity_tracks += [t for t in (fsm.creator_track, fsm.last_interactor_track) if t is not None]
            self.face_service.invalidate_unenrolled(identity_tracks, templates)
            if templates and rule_frame_bgr is not None:
                self.face_service.identify_tracks(rule_frame_bgr, fresh_tracks, templates, rule_timestamp_sec)
            deferred_identity.resolve(fresh_tracks, members_by_id, rule_timestamp_sec)
            retired = tracker.drain_retired(camera_id)
            self.face_service.finalize_tracks(retired, templates)
            deferred_identity.resolve(retired, members_by_id, rule_timestamp_sec)
            tracks = tracker.visible(camera_id)
            last_tracks = tracks

            transition = fsm.step(tracks=tracks, timestamp_sec=rule_timestamp_sec, occluded=False)
            if polygon_zones.get("calibrated") and transition.transition_occurred and transition.event_trigger in (
                "RESTORED",
                "NON_COMPLIANT",
                "INCONCLUSIVE",
            ):
                decision = attribution_engine.evaluate(
                    transition=transition,
                    members_by_id=members_by_id,
                    require_verified_member=True,
                )
                evt_id = f"EVT-{uuid.uuid4().hex[:6].upper()}"
                event_snapshot_path = snaps_dir / f"{evt_id.lower()}.jpg"
                rule_res = apply_rule_for_event(
                    db=db,
                    station=station,
                    decision=decision,
                    policy=policy,
                    event_id=evt_id,
                )
                now = datetime.now(timezone.utc)
                now_str = now.strftime("%H:%M:%S UTC")

                latest_banner = (
                    f"EVENT {evt_id}: {transition.event_type} | {decision.status_badge} | "
                    f"Member: {decision.attributed_member_name} {decision.attributed_member_number or ''} | "
                    f"{rule_res['points_delta']:+d} Pts"
                )

                db_event = ComplianceEvent(
                    id=evt_id,
                    camera_id=camera_id,
                    station_id=station.id if station else "STA_01",
                    station_name=station.name if station else "Dumbbell Rack Area",
                    event_type=transition.event_type or "Equipment State Transition",
                    outcome_category=decision.outcome_category,
                    status_badge=decision.status_badge,
                    transition_summary=transition.transition_summary or "Displaced → Restored",
                    offender_member_id=decision.offender_member_id,
                    restorer_member_id=decision.restorer_member_id,
                    attributed_member_id=decision.attributed_member_id,
                    attributed_member_name=decision.attributed_member_name,
                    attributed_member_number=decision.attributed_member_number,
                    attribution_status=decision.attribution_status,
                    confidence=decision.confidence,
                    attribution_margin=decision.attribution_margin,
                    points_delta=rule_res["points_delta"],
                    rule_id=rule_res["rule_id"],
                    clip_url=f"/media/clips/{final_mp4_name}",
                    snapshot_url=f"/media/snapshots/{event_snapshot_path.name}",
                    clip_duration_sec=int(max(1, round(duration_sec))),
                    audit_date=now.strftime("%b %d, %Y"),
                    display_time=now_str,
                    endorsed_by_admin=(decision.attribution_status == "CONFIRMED"),
                    event_metadata={
                        "camera_label": f"{camera_id} • {path.name}",
                        "member_full_name": (
                            f"{decision.attributed_member_name} ({decision.attributed_member_number})"
                            if decision.attributed_member_number
                            else "Unattributed"
                        ),
                        "source_video": path.name,
                        "job_id": job_id,
                        "self_restoration": decision.self_restoration,
                        "inconclusive_reason": decision.inconclusive_reason,
                        "identity_score": decision.identity_score,
                        "second_best_score": decision.second_best_score,
                        "identity_model": settings.face_model_id,
                    },
                )
                db.add(db_event)
                deferred_identity.register(db_event, transition)
                actors = [t for t in (transition.creator_track, transition.restorer_track) if t is not None]
                deferred_identity.resolve(actors, members_by_id, rule_timestamp_sec)
                generated_events.append(
                    {
                        "id": evt_id,
                        "timestamp_sec": rule_timestamp_sec,
                        "event_type": db_event.event_type,
                        "outcome_category": db_event.outcome_category,
                        "status_badge": db_event.status_badge,
                        "attributed_member_name": db_event.attributed_member_name,
                        "attributed_member_number": db_event.attributed_member_number,
                        "confidence": db_event.confidence,
                        "points_delta": db_event.points_delta,
                        "clip_url": db_event.clip_url,
                        "snapshot_url": db_event.snapshot_url,
                    }
                )

            last_state = transition.current_state
            last_transition_occurred = transition.transition_occurred
            timeline.append(
                {
                    "frame_index": rule_frame_idx,
                    "timestamp_sec": rule_timestamp_sec,
                    "station_state": last_state,
                    "detections_count": len(detections),
                    "active_tracks": [
                        {
                            "track_id": t.track_id,
                            "local_track_id": t.local_track_id,
                            "identity_epoch": t.identity_epoch,
                            "face_sample_count": t.face_sample_count,
                            "face_batch_done": t.face_batch_done,
                            "identity_reason": t.face_feedback,
                            "class_name": t.class_name,
                            "confidence": round(t.confidence, 3),
                            "member_id": t.member_id,
                            "verification_state": t.verification_state,
                            "identity_source": t.identity_source,
                            "match_score": round(t.match_score, 4),
                            "second_best_score": round(t.second_best_score, 4),
                            "bbox": [round(c, 3) for c in t.bbox_xyxy],
                            "detection_source": t.detection_source,
                            "predicted": bool(t.coast_frames),
                        }
                        for t in tracks
                    ],
                }
            )
            sampled_count += 1

        # Apply each sampled result before advancing its source frame. Decoding
        # ahead of inference applied old boxes to newer frames and skipped samples.
        resized_out = None
        try:
            while True:
                if cancel_check and cancel_check():
                    raise VideoRunCancelled("A newer video was uploaded")
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                capture_timestamp_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if capture_timestamp_sec > 0:
                    last_source_timestamp_sec = max(last_source_timestamp_sec, capture_timestamp_sec)
                else:
                    last_source_timestamp_sec = max(last_source_timestamp_sec, frame_idx / max(1.0, native_fps))
                timestamp_sec = last_source_timestamp_sec
                tracker.advance_frame(camera_id, frame_bgr, timestamp_sec)
                applied_detection = False
                if frame_idx % detect_stride == 0:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    detections = self.detector.detect_frame(
                        frame_rgb=frame_rgb, prev_frame_rgb=prev_rgb,
                        camera_id=camera_id, polygon_zones=detection_zones,
                    )
                    if cancel_check and cancel_check():
                        raise VideoRunCancelled("A newer video was uploaded")
                    apply_detection(detections, {
                        "timestamp_sec": timestamp_sec,
                        "frame_index": frame_idx,
                        "frame_size": frame_bgr.shape[1::-1],
                        "frame_bgr": frame_bgr.copy() if templates else None,
                    })
                    prev_rgb = frame_rgb
                    tracker.correct_frame(camera_id, frame_bgr)
                if applied_detection:
                    tracks = last_tracks
                else:
                    tracks = tracker.visible(camera_id)
                    last_tracks = tracks

                # Annotations are delivered at 960x540; draw at that size instead
                # of drawing on every 2560x1440 source frame and shrinking it later.
                resized_bgr = cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                resized_out = self._draw_annotated_frame(
                    frame_bgr=resized_bgr,
                    camera_id=camera_id,
                    station_name=station.name if station else "Station",
                    timestamp_sec=timestamp_sec,
                    current_state=last_state,
                    polygon_zones=polygon_zones,
                    tracks=last_tracks,
                    members_by_id=members_by_id,
                    latest_event_banner=latest_banner,
                )
                writer.write(resized_out)
                output_frames += 1
                if event_snapshot_path is not None:
                    cv2.imwrite(str(event_snapshot_path), resized_out)
                    event_snapshot_path = None

                if applied_detection and (not keyframe_saved or last_transition_occurred):
                    cv2.imwrite(str(keyframe_jpg_path), resized_out)
                    keyframe_saved = True
                last_transition_occurred = False

                # Preserve a source-timed sequence so the viewer can play through
                # short inference pauses instead of repeatedly fetching one JPEG.
                if preview_path and timestamp_sec - last_preview_source >= 1 / 30 - 0.005:
                    pending_preview = preview_path.with_name(f"{preview_path.stem}_new.jpg")
                    preview_frame = cv2.resize(resized_out, (640, 360), interpolation=cv2.INTER_LINEAR)
                    encoded, jpeg = cv2.imencode(".jpg", preview_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if encoded:
                        content = jpeg.tobytes()
                        pending_preview.write_bytes(content)
                        pending_preview.replace(preview_path)
                        if preview_callback:
                            preview_callback(timestamp_sec, content)
                        last_preview_source = timestamp_sec
                if progress_callback and (frame_idx % detect_stride == 0 or frame_idx == 0):
                    progress_callback({"phase": "processing", "processed_frames": frame_idx + 1,
                                       "total_frames": total_frames, "timestamp_sec": timestamp_sec,
                                       "sampled_frames": sampled_count, "station_state": last_state,
                                       "events_count": len(generated_events),
                                       "calibration_status": calibration,
                                       "preview_url": f"/media/snapshots/{preview_path.name}" if preview_path else None})
                frame_idx += 1

        except VideoRunCancelled:
            cap.release()
            writer.abort()
            final_mp4_path.unlink(missing_ok=True)
            keyframe_jpg_path.unlink(missing_ok=True)
            if preview_path:
                preview_path.unlink(missing_ok=True)
            raise
        finally:
            cap.release()

        cap.release()
        if cancel_check and cancel_check():
            writer.abort()
            raise VideoRunCancelled("A newer video was uploaded")
        if sampled_count == 0:
            del writer
            intermediate_mp4_path.unlink(missing_ok=True)
            raise ValueError("Video contains no readable frames")
        writer.close()
        if cancel_check and cancel_check():
            intermediate_mp4_path.unlink(missing_ok=True)
            raise VideoRunCancelled("A newer video was uploaded")
        output_duration_sec, playback_scale = playback_timing(output_frames, native_fps, last_source_timestamp_sec)
        duration_sec = round(output_duration_sec, 2)
        output_fps = output_frames / output_duration_sec
        if progress_callback:
            progress_callback({"phase": "encoding", "processed_frames": frame_idx,
                               "total_frames": frame_idx, "duration_sec": duration_sec,
                               "sampled_frames": sampled_count,
                               "events_count": len(generated_events)})

        # Re-time the encoded stream without a second video encode.
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-itsscale",
                    f"{playback_scale:.8f}",
                    "-i",
                    str(intermediate_mp4_path),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(final_mp4_path),
                ],
                check=True,
                timeout=1800,
            )
            intermediate_mp4_path.unlink(missing_ok=True)
        except Exception as exc:
            intermediate_mp4_path.unlink(missing_ok=True)
            final_mp4_path.unlink(missing_ok=True)
            raise RuntimeError("Could not finalize annotated MP4; check ffmpeg installation") from exc

        if cancel_check and cancel_check():
            final_mp4_path.unlink(missing_ok=True)
            keyframe_jpg_path.unlink(missing_ok=True)
            if preview_path:
                preview_path.unlink(missing_ok=True)
            raise VideoRunCancelled("A newer video was uploaded")

        final_tracks = tracker.active_tracks.get(camera_id, []) + tracker.drain_retired(camera_id)
        self.face_service.finalize_tracks(final_tracks, templates)
        deferred_identity.resolve(final_tracks, members_by_id, last_source_timestamp_sec)
        deferred_identity.finish()
        for item in generated_events:
            event = db.get(ComplianceEvent, item["id"])
            item.update(attributed_member_id=event.attributed_member_id,
                        attributed_member_name=event.attributed_member_name,
                        attributed_member_number=event.attributed_member_number,
                        local_track_id=event.event_metadata.get("local_track_id"),
                        identification_status=event.event_metadata.get("identification_status", "UNKNOWN"))
        if station and polygon_zones.get("calibrated"):
            station.current_state = fsm.state
        cam_row = db.query(Camera).filter(Camera.id == camera_id).first()
        if cam_row:
            cam_row.uploaded_video_path = f"/media/clips/{final_mp4_name}"
            cam_row.status = "STREAMING"
        db.commit()

        elapsed_sec = round(time.time() - start_wall, 2)
        class_summary = {
            cls_name: {
                "total_detections": cnt,
                "avg_confidence": round(class_conf_sums[cls_name] / max(1, cnt), 4),
            }
            for cls_name, cnt in class_counts.items()
        }

        job_row = VideoInferenceJob(
            id=f"JOB-{job_id}",
            camera_id=camera_id,
            station_id=station.id if station else "STA_01",
            source_video=path.name,
            annotated_video_url=f"/media/clips/{final_mp4_name}",
            keyframe_snapshot_url=f"/media/snapshots/{keyframe_jpg_name}",
            sampled_frames=sampled_count,
            processing_time_sec=elapsed_sec,
            final_station_state=fsm.state,
            class_summary=class_summary,
        )
        db.add(job_row)
        db.commit()

        return {
            "job_id": job_id,
            "source_video": path.name,
            "camera_id": camera_id,
            "station_id": station.id if station else "STA_01",
            "station_name": station.name if station else "Dumbbell Rack Area",
            "video_metadata": {
                "width": width,
                "height": height,
                "native_fps": round(native_fps, 2),
                "output_fps": round(output_fps, 2),
                "duration_sec": duration_sec,
                "total_frames": frame_idx,
                "output_frames": output_frames,
                "sampled_frames": sampled_count,
                "inference_stride": detect_stride,
                "requested_inference_fps": sample_fps,
                "tracking_fps": tracking_fps,
                "tracking_engine": "ByteTrack",
                "tracking_run_id": tracker.run_id,
                "processing_time_sec": elapsed_sec,
            },
            "annotated_video_url": f"/media/clips/{final_mp4_name}",
            "keyframe_snapshot_url": f"/media/snapshots/{keyframe_jpg_name}",
            "class_summary": class_summary,
            "final_station_state": fsm.state,
            "calibrated": bool(polygon_zones.get("calibrated")),
            "calibration_status": calibration,
            "generated_events": generated_events,
            "timeline": timeline,
        }


# Both API paths use the same loaded weights; initialization used to load two
# copies of every network into CPU/GPU memory.
from app.cv.pipeline import cv_pipeline

video_test_pipeline = OfflineVideoTestPipeline(detector=cv_pipeline.detector)
