import asyncio
import os
import time

from app.config import settings
from app.services import video_jobs


def test_preview_stream_sends_new_frames_and_stops_with_job(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "media_dir", str(tmp_path))
    job_id = "a" * 12
    preview = tmp_path / "snapshots" / f"preview_{job_id}.jpg"
    preview.parent.mkdir()
    video_jobs.queue_job(job_id, "cam_01_clip.mp4", "CAM_01")

    async def check():
        stream = video_jobs.stream_preview(job_id)
        preview.write_bytes(b"first-jpeg")
        first = await asyncio.wait_for(anext(stream), 1)
        assert b"Content-Type: image/jpeg" in first
        assert b"first-jpeg" in first

        previous_mtime = preview.stat().st_mtime_ns
        preview.write_bytes(b"second-jpeg")
        os.utime(preview, ns=(previous_mtime + 1_000_000, previous_mtime + 1_000_000))
        second = await asyncio.wait_for(anext(stream), 1)
        assert b"second-jpeg" in second

        status = video_jobs.read_status(job_id)
        status["status"] = "completed"
        video_jobs.save_status(status)
        try:
            await asyncio.wait_for(anext(stream), 1)
            assert False, "completed stream should stop"
        except StopAsyncIteration:
            pass

    try:
        asyncio.run(check())
    finally:
        video_jobs._active.discard(job_id)


def test_buffered_preview_preserves_frames_and_paces_bursty_production(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "media_dir", str(tmp_path))
    monkeypatch.setattr(video_jobs, "PREVIEW_BUFFER_SEC", 0.2)
    job_id = "c" * 12
    video_jobs.queue_job(job_id, "cam_01_clip.mp4", "CAM_01")

    async def check():
        video_jobs.publish_preview(job_id, 0.0, b"frame-zero")
        stream = video_jobs.stream_preview(job_id)
        first_pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0.05)
        assert not first_pending.done(), "wait for a buffer before playback"
        # Frames produced together must still be delivered at their source cadence.
        video_jobs.publish_preview(job_id, 0.1, b"frame-one")
        video_jobs.publish_preview(job_id, 0.2, b"frame-two")
        first = await asyncio.wait_for(first_pending, 1)
        start = time.monotonic()
        second = await asyncio.wait_for(anext(stream), 1)
        third = await asyncio.wait_for(anext(stream), 1)
        assert b"frame-zero" in first
        assert b"frame-one" in second
        assert b"frame-two" in third
        assert time.monotonic() - start >= 0.15
        status = video_jobs.read_status(job_id)
        status["status"] = "completed"
        video_jobs.save_status(status)
        try:
            await asyncio.wait_for(anext(stream), 1)
            assert False, "completed stream should stop after buffered frames"
        except StopAsyncIteration:
            pass

    try:
        asyncio.run(check())
    finally:
        video_jobs._active.discard(job_id)
        video_jobs._previews.pop(job_id, None)
