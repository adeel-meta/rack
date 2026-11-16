import asyncio

import httpx

from app.api.routes import cameras
from app.config import settings
from app.main import app
from app.services import video_jobs


def test_remove_uploaded_video_rejects_active_job_and_deletes_source(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "media_dir", str(tmp_path))
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    filename = "cam_01_abcdef123456.mkv"
    source = uploads / filename
    source.write_bytes(b"video")
    active = {"value": True}
    monkeypatch.setattr(cameras, "source_has_active_job", lambda name: active["value"])

    async def check():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            path = f"/api/cv/upload-video/CAM_01/{filename}"
            blocked = await client.delete(path)
            assert blocked.status_code == 409
            assert source.exists()

            active["value"] = False
            removed = await client.delete(path)
            assert removed.status_code == 200
            assert removed.json() == {"removed": True, "filename": filename}
            assert not source.exists()

            repeated = await client.delete(path)
            assert repeated.status_code == 200
            assert repeated.json()["removed"] is False

            invalid = await client.delete("/api/cv/upload-video/CAM_01/other.mkv")
            assert invalid.status_code == 400

    asyncio.run(check())


def test_new_upload_cancels_running_job_and_removes_old_source(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "media_dir", str(tmp_path))
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    old_name = "cam_01_abcdef123456.mkv"
    (uploads / old_name).write_bytes(b"old video")
    job_id = "b" * 12
    video_jobs.queue_job(job_id, old_name, "CAM_01")
    status = video_jobs.read_status(job_id)
    status["status"] = "running"
    video_jobs.save_status(status)
    assert video_jobs.active_job_for_source(old_name)["job_id"] == job_id

    async def upload():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/api/cv/upload-video/CAM_01",
                files={"file": ("new.mkv", b"new video", "video/x-matroska")},
            )

    try:
        response = asyncio.run(upload())
        assert response.status_code == 200
        assert (uploads / response.json()["uploaded_file"]).exists()
        assert job_id in video_jobs._cancelled
        assert video_jobs.active_job_for_source(old_name) is not None
        assert (uploads / old_name).exists()  # worker still owns the open source

        video_jobs.run_job(job_id, str(uploads / old_name), "CAM_01", "STA_01", 1.0)
        assert video_jobs.read_status(job_id)["status"] == "cancelled"
        assert video_jobs.active_job_for_source(old_name) is None
        assert not (uploads / old_name).exists()
    finally:
        video_jobs._active.discard(job_id)
        video_jobs._cancelled.discard(job_id)
