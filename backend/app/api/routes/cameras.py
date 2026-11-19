from pathlib import Path
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import settings
from app.cv.detector import Detection
from app.cv.calibration import calibration_status, polygon_error
from app.cv.face_service import FaceModelsUnavailable
from app.cv.pipeline import cv_pipeline
from app.cv.video_pipeline import video_test_pipeline
from app.cv.webcam import MAX_FRAME_BYTES, WebcamBusy, analyze_webcam_frame, discard_webcam_session, finish_webcam_session
from app.services.video_jobs import active_job_for_source, cancel_previous_jobs, queue_job, read_status, run_job, source_has_active_job, stream_preview
from app.db.database import get_db
from app.db.models import (
    Camera,
    ComplianceEvent,
    DailyComplianceLog,
    Member,
    MemberPointTransaction,
    RoiConfig,
    RuleConfig,
    Station,
    SystemPolicy,
    VideoInferenceJob,
)
from app.schemas import CameraOut, CameraUpdate, StationOut, StationZoneUpdate

router = APIRouter(prefix="/api", tags=["cameras-and-cv"])

ALLOWED_CAMERA_IDS = {"CAM_01", "CAM_02", "CAM_03"}


class ScenarioSimulationRequest(BaseModel):
    camera_id: str = "CAM_01"
    station_id: str = "STA_01"
    scenario_type: str = "SELF_RESTORATION"


class SampleVideoRunRequest(BaseModel):
    filename: str = "cam01_dumbbell_rack.mp4"
    camera_id: str = "CAM_01"
    station_id: Optional[str] = None
    sample_fps: float = 5.0


@router.post("/cv/webcam/{camera_id}/detect")
async def detect_webcam_frame(camera_id: str, file: UploadFile = File(...),
                              session_id: Optional[UUID] = Form(default=None),
                              timestamp_sec: Optional[float] = Form(default=None), db: Session = Depends(get_db)):
    """Detect people and verify enrolled identity in an isolated webcam session."""
    if camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Unknown camera")
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=415, detail="Send JPEG or PNG webcam frames")
    content = await file.read(MAX_FRAME_BYTES + 1)
    if len(content) > MAX_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="Webcam frame exceeds the 2 MB limit")
    try:
        return await run_in_threadpool(analyze_webcam_frame, cv_pipeline.detector, content, camera_id, db, session_id, timestamp_sec)
    except WebcamBusy as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "1"}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.delete("/cv/webcam/{camera_id}/sessions/{session_id}")
async def end_webcam_session(camera_id: str, session_id: UUID):
    if camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Unknown camera")
    await run_in_threadpool(discard_webcam_session, camera_id, session_id)
    return {"ended": True}


@router.post("/cv/webcam/{camera_id}/sessions/{session_id}/finish")
async def finish_video_identity_session(camera_id: str, session_id: UUID, db: Session = Depends(get_db)):
    if camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Unknown camera")
    try:
        return await run_in_threadpool(finish_webcam_session, camera_id, session_id, db)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/cameras", response_model=List[CameraOut])
def list_cameras(db: Session = Depends(get_db)):
    """Strictly returns the 3 MVP cameras defined in SOW Section 3.1."""
    return db.query(Camera).order_by(Camera.id).all()


@router.get("/db/status")
def get_database_status(db: Session = Depends(get_db)):
    """Returns live PostgreSQL connection info, table row counts, and latest point transactions."""
    from sqlalchemy import text

    version_row = db.execute(text("SELECT version()")).scalar() if "postgresql" in settings.database_url else "SQLite"
    db_name = db.execute(text("SELECT current_database()")).scalar() if "postgresql" in settings.database_url else "sqlite"
    recent_txs = (
        db.query(MemberPointTransaction)
        .order_by(MemberPointTransaction.created_at.desc())
        .limit(10)
        .all()
    )
    recent_jobs = (
        db.query(VideoInferenceJob)
        .order_by(VideoInferenceJob.created_at.desc())
        .limit(10)
        .all()
    )
    return {
        "engine": "PostgreSQL" if "postgresql" in settings.database_url else "SQLite",
        "database_name": db_name,
        "server_version": version_row,
        "table_counts": {
            "cameras": db.query(Camera).count(),
            "stations": db.query(Station).count(),
            "members": db.query(Member).count(),
            "events": db.query(ComplianceEvent).count(),
            "rules": db.query(RuleConfig).count(),
            "system_policies": db.query(SystemPolicy).count(),
            "daily_compliance_logs": db.query(DailyComplianceLog).count(),
            "roi_configs": db.query(RoiConfig).count(),
            "member_point_transactions": db.query(MemberPointTransaction).count(),
            "video_inference_jobs": db.query(VideoInferenceJob).count(),
        },
        "recent_point_transactions": [
            {
                "id": tx.id,
                "member_id": tx.member_id,
                "event_id": tx.event_id,
                "rule_id": tx.rule_id,
                "points_delta": tx.points_delta,
                "balance_after": tx.balance_after,
                "reason": tx.reason,
            }
            for tx in recent_txs
        ],
        "recent_video_jobs": [
            {
                "id": j.id,
                "camera_id": j.camera_id,
                "station_id": j.station_id,
                "source_video": j.source_video,
                "sampled_frames": j.sampled_frames,
                "processing_time_sec": j.processing_time_sec,
                "final_station_state": j.final_station_state,
            }
            for j in recent_jobs
        ],
    }


@router.patch("/cameras/{camera_id}", response_model=CameraOut)
def update_camera(camera_id: str, payload: CameraUpdate, db: Session = Depends(get_db)):
    if camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(
            status_code=400,
            detail="SOW Section 3.1 Fixed Boundary: Only CAM_01, CAM_02, and CAM_03 are permitted in the MVP.",
        )
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if payload.rtsp_url is not None:
        cam.rtsp_url = payload.rtsp_url
    if payload.status is not None:
        cam.status = payload.status
    db.commit()
    db.refresh(cam)
    return cam


@router.get("/stations", response_model=List[StationOut])
def list_stations(db: Session = Depends(get_db)):
    return db.query(Station).order_by(Station.id).all()


@router.patch("/stations/{station_id}", response_model=StationOut)
def update_station_zones(station_id: str, payload: StationZoneUpdate, db: Session = Depends(get_db)):
    station = db.query(Station).filter(Station.id == station_id).first()
    if not station:
        raise HTTPException(status_code=404, detail="Station not found")
    if payload.grace_period_sec is not None:
        station.grace_period_sec = payload.grace_period_sec
    if payload.displacement_window_sec is not None:
        station.displacement_window_sec = payload.displacement_window_sec
    if payload.polygon_zones is not None:
        zones = payload.polygon_zones
        if zones.get("calibrated"):
            status = calibration_status(zones, station.camera_id)
            if not status["valid"]:
                raise HTTPException(status_code=422, detail=" ".join(status["errors"]))
            filename = zones["reference_video"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise HTTPException(status_code=422, detail="Invalid reference video filename")
            source = Path(settings.media_dir) / "uploads" / filename
            if not source.is_file() or not filename.startswith(station.camera_id.lower() + "_"):
                raise HTTPException(status_code=422, detail="Reference video must be an existing upload for this camera")
            import cv2
            cap = cv2.VideoCapture(str(source))
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
            if size != (zones["reference_width"], zones["reference_height"]):
                raise HTTPException(status_code=422, detail="Reference dimensions do not match this video; reload its calibration frame")
            if zones.get("detection_roi"):
                error = polygon_error(zones["detection_roi"])
                if error:
                    raise HTTPException(status_code=422, detail=f"detection_roi {error}")
            for polygon in zones.get("ignore_zones", []):
                error = polygon_error(polygon)
                if error:
                    raise HTTPException(status_code=422, detail=f"ignore zone {error}")
            zones["camera_id"] = station.camera_id
            zones["schema_version"] = 1
            zones["calibrated_at"] = datetime.now(timezone.utc).isoformat()
        station.polygon_zones = payload.polygon_zones
    if payload.non_compliant_description is not None:
        station.non_compliant_description = payload.non_compliant_description
    if payload.restoration_description is not None:
        station.restoration_description = payload.restoration_description
    db.commit()
    db.refresh(station)
    return station


@router.get("/cv/calibration-status/{camera_id}")
def get_calibration_status(camera_id: str, filename: Optional[str] = None, db: Session = Depends(get_db),
                           station_id: Optional[str] = None):
    query = db.query(Station).filter(Station.camera_id == camera_id)
    if station_id:
        query = query.filter(Station.id == station_id)
    station = query.first()
    if not station:
        raise HTTPException(status_code=404, detail="Station not configured")
    status = calibration_status(station.polygon_zones, camera_id, filename)
    filename = filename or (station.polygon_zones or {}).get("reference_video")
    if filename and not isinstance(filename, str):
        status["valid"] = False
        return status
    if filename:
        if Path(filename).name != filename:
            raise HTTPException(status_code=400, detail="Invalid video filename")
        source = Path(settings.media_dir) / "uploads" / filename
        if not source.is_file():
            status["errors"].append("Reference upload is no longer available; upload a video and review the saved zones.")
            status["valid"] = False
        elif status["valid"]:
            import cv2
            capture = cv2.VideoCapture(str(source))
            size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            capture.release()
            status = calibration_status(station.polygon_zones, camera_id, filename, size)
    return status


@router.get("/cv/calibration-frame/{camera_id}")
def get_calibration_frame(camera_id: str, filename: Optional[str] = None, db: Session = Depends(get_db)):
    """Extract a clean frame from the latest uploaded video for camera-zone calibration."""
    if camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Unknown camera")
    import cv2

    latest = db.query(VideoInferenceJob).filter(
        VideoInferenceJob.camera_id == camera_id
    ).order_by(VideoInferenceJob.created_at.desc()).first()
    uploads = Path(settings.media_dir) / "uploads"
    if filename:
        if Path(filename).name != filename or not filename.startswith(f"{camera_id.lower()}_"):
            raise HTTPException(status_code=400, detail="Invalid calibration video")
        source = uploads / filename
        if not source.is_file():
            raise HTTPException(status_code=404, detail="Calibration video not found")
    else:
        source = uploads / latest.source_video if latest else None
    if not source or not source.is_file():
        samples = {
            "CAM_01": "cam01_dumbbell_rack.mp4",
            "CAM_02": "cam02_secondary_dumbbells.mp4",
            "CAM_03": "cam03_leg_press_squat.mp4",
        }
        source = Path(settings.media_dir) / "sample_videos" / samples[camera_id]
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise HTTPException(status_code=404, detail="No calibration video available")
    capture.set(cv2.CAP_PROP_POS_MSEC, 2000)
    ok, frame = capture.read()
    if not ok:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = capture.read()
    capture.release()
    if not ok:
        raise HTTPException(status_code=422, detail="Could not read calibration frame")
    target = Path(settings.media_dir) / "snapshots" / f"calibration_{source.stem}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), frame)
    height, width = frame.shape[:2]
    return {"image_url": f"/media/snapshots/{target.name}?v={uuid.uuid4().hex[:8]}",
            "source_video": source.name, "width": width, "height": height}


@router.get("/cv/model-info")
def get_trained_model_info():
    """Returns metadata and validation metrics from `ALL_Rack_YOLOv8s_baselineB.pt`."""
    return {
        "model_file": "ALL_Rack_YOLOv8s_baselineB.pt",
        "ultralytics_runtime_loaded": cv_pipeline.detector._yolo_model is not None,
        "cctv_dumbbell_model_loaded": cv_pipeline.detector._cctv_dumbbell_model is not None,
        "person_model_loaded": cv_pipeline.detector._person_model is not None,
        "person_conf_threshold": cv_pipeline.detector.person_conf_threshold,
        "person_tracking_conf_threshold": settings.person_tracking_conf_threshold,
        "person_nms_iou": settings.person_nms_iou,
        "tracker": "source-timed two-stage body association; IDs are local to one run",
        "checkpoint": cv_pipeline.detector.checkpoint_metadata,
        "sow_camera_views": [
            {
                "camera_id": "CAM_01",
                "view_name": "Camera View 1 — Dumbbell Rack Area",
                "classes": ["Dumbbell (1)", "Person (3)", "Barbell (0)"],
            },
            {
                "camera_id": "CAM_02",
                "view_name": "Camera View 2 — Secondary Dumbbell Rack Area / Secondary View",
                "classes": ["Dumbbell (1)", "Person (3)"],
            },
            {
                "camera_id": "CAM_03",
                "view_name": "Camera View 3 — Leg Press + Guided Squat Machine Area",
                "classes": ["Leg Press (2)", "Smith Machine (4)", "Barbell (0)", "Person (3)"],
            },
        ],
    }


@router.get("/cv/sample-videos")
def list_available_sample_videos():
    """Lists pre-recorded CCTV gym videos staged for testing without a live RTSP stream."""
    return video_test_pipeline.list_sample_videos()


@router.post("/cv/run-sample-video")
def run_sample_video_pipeline(payload: SampleVideoRunRequest, db: Session = Depends(get_db)):
    """
    Runs YOLOv8s + ByteTrack + deferred identity + Zone FSM + annotated H.264 MP4 output
    on one of the staged CCTV sample videos.
    """
    if payload.camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Only CAM_01, CAM_02, and CAM_03 are in MVP scope")
    if not 5 <= payload.sample_fps <= 10:
        raise HTTPException(status_code=400, detail="sample_fps must be between 5 and 10 for body tracking")

    sample_path = Path(settings.media_dir) / "sample_videos" / Path(payload.filename).name
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample video {payload.filename} not found")

    try:
        return video_test_pipeline.run_video_file(
            db=db,
            video_path=str(sample_path),
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            sample_fps=payload.sample_fps,
        )
    except FaceModelsUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/cv/upload-video/{camera_id}")
async def upload_and_analyze_video(
    camera_id: str,
    file: UploadFile = File(...),
):
    """
    Accepts an uploaded gym video file (.mp4, .mov, .avi, .mkv),
    stages it for calibration before model inference.
    """
    if camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Camera ID must be CAM_01, CAM_02, or CAM_03")

    uploads_dir = Path(settings.media_dir) / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    extension = Path(file.filename or "").suffix.lower()
    if extension not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise HTTPException(status_code=400, detail="Upload an MP4, MOV, AVI, or MKV video")
    safe_name = f"{camera_id.lower()}_{uuid.uuid4().hex[:12]}{extension}"
    dest = uploads_dir / safe_name

    size_bytes = 0
    with dest.open("wb") as output:
        while chunk := await file.read(1024 * 1024):
            size_bytes += len(chunk)
            output.write(chunk)
    cancel_previous_jobs(camera_id)
    return {"uploaded_file": safe_name, "size_bytes": size_bytes,
            "source_url": f"/media/uploads/{safe_name}"}


@router.delete("/cv/upload-video/{camera_id}/{filename}")
def remove_uploaded_video(camera_id: str, filename: str):
    """Remove a staged source video after it is no longer being processed."""
    if camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Unknown camera")
    if not re.fullmatch(rf"{camera_id.lower()}_[0-9a-f]{{12}}\.(mp4|mov|avi|mkv)", filename):
        raise HTTPException(status_code=400, detail="Invalid uploaded video")
    if source_has_active_job(filename):
        raise HTTPException(status_code=409, detail="Wait for video processing to finish before removing it")

    source = Path(settings.media_dir) / "uploads" / filename
    if source.exists():
        source.unlink()
        return {"removed": True, "filename": filename}
    return {"removed": False, "filename": filename}


class UploadedVideoRunRequest(BaseModel):
    filename: str
    sample_fps: float = 5.0
    use_calibration: bool = True
    station_id: Optional[str] = None


@router.post("/cv/run-uploaded-video/{camera_id}")
def run_uploaded_video(camera_id: str, payload: UploadedVideoRunRequest,
                       background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    if camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Unknown camera")
    if not 5 <= payload.sample_fps <= 10:
        raise HTTPException(status_code=400, detail="sample_fps must be between 5 and 10 for body tracking")
    filename = payload.filename
    if Path(filename).name != filename or not filename.startswith(f"{camera_id.lower()}_"):
        raise HTTPException(status_code=400, detail="Invalid uploaded video")
    dest = Path(settings.media_dir) / "uploads" / filename
    if not dest.is_file():
        raise HTTPException(status_code=404, detail="Uploaded video not found")
    station_query = db.query(Station).filter(Station.camera_id == camera_id)
    if payload.station_id:
        station_query = station_query.filter(Station.id == payload.station_id)
    station = station_query.first()
    if not station:
        raise HTTPException(status_code=404, detail="Station not configured for this camera")
    zones = station.polygon_zones if station else {}
    status = calibration_status(zones, camera_id, filename)
    if payload.use_calibration and not status["valid"]:
        raise HTTPException(status_code=409, detail=" ".join(status["errors"]))
    existing = active_job_for_source(filename)
    if existing:
        return {**existing, "station_id": station.id,
                "model_used": video_test_pipeline.detector.model_path}

    job_id = uuid.uuid4().hex[:12]
    status = queue_job(job_id, filename, camera_id)
    background_tasks.add_task(run_job, job_id, str(dest), camera_id, station.id,
                              payload.sample_fps, payload.use_calibration)
    return {**status, "station_id": station.id,
            "model_used": video_test_pipeline.detector.model_path}


@router.get("/cv/video-jobs/{job_id}")
def get_video_job(job_id: str):
    if not job_id.isalnum() or len(job_id) != 12:
        raise HTTPException(status_code=404, detail="Video job not found")
    status = read_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Video job not found")
    return status


@router.get("/cv/video-jobs/{job_id}/preview")
def get_video_job_preview(job_id: str):
    if not job_id.isalnum() or len(job_id) != 12 or read_status(job_id) is None:
        raise HTTPException(status_code=404, detail="Video job not found")
    return StreamingResponse(
        stream_preview(job_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/cv/simulate-scenario")
def run_cv_scenario_simulation(payload: ScenarioSimulationRequest, db: Session = Depends(get_db)):
    """
    Executes deterministic equipment and state-machine steps from synthetic detections.
    No BGR frames are supplied, so this route does not test YuNet/SFace identity or
    award automatic identity-based points while face scoring is disabled.
    """
    if payload.camera_id not in ALLOWED_CAMERA_IDS:
        raise HTTPException(status_code=400, detail="Only CAM_01, CAM_02, and CAM_03 are in MVP scope")

    eq_cls_id = 1 if payload.camera_id in ("CAM_01", "CAM_02") else 0
    eq_cls_name = "Dumbbell" if eq_cls_id == 1 else "Barbell"

    alex_hist = [0.35, 0.45, 0.20]
    jordan_hist = [0.25, 0.55, 0.20]
    sam_hist = [0.70, 0.15, 0.15]

    steps_trace: List[Dict[str, Any]] = []

    if payload.scenario_type == "SELF_RESTORATION":
        s1 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.96, (0.45, 0.82, 0.55, 0.90)),
                Detection(3, "Person", 0.97, (0.40, 0.30, 0.60, 0.88), appearance_hist=alex_hist),
            ],
            timestamp_sec=100.0,
            frame_index=1,
        )
        steps_trace.append(s1)
        s2 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.98, (0.30, 0.52, 0.42, 0.62)),
                Detection(3, "Person", 0.98, (0.32, 0.25, 0.52, 0.82), appearance_hist=alex_hist),
            ],
            timestamp_sec=145.0,
            frame_index=2,
        )
        steps_trace.append(s2)

    elif payload.scenario_type == "GOOD_SAMARITAN":
        s1 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.95, (0.50, 0.84, 0.60, 0.92)),
                Detection(3, "Person", 0.95, (0.46, 0.30, 0.64, 0.89), appearance_hist=sam_hist),
            ],
            timestamp_sec=200.0,
            frame_index=1,
        )
        steps_trace.append(s1)
        s2 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.97, (0.35, 0.50, 0.45, 0.60)),
                Detection(3, "Person", 0.96, (0.33, 0.26, 0.53, 0.84), appearance_hist=jordan_hist),
            ],
            timestamp_sec=240.0,
            frame_index=2,
        )
        steps_trace.append(s2)

    elif payload.scenario_type == "WALK_AWAY_ABANDON":
        s1 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.94, (0.48, 0.85, 0.58, 0.93)),
                Detection(3, "Person", 0.95, (0.44, 0.32, 0.62, 0.88), appearance_hist=sam_hist),
            ],
            timestamp_sec=300.0,
            frame_index=1,
        )
        steps_trace.append(s1)
        s2 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.94, (0.48, 0.85, 0.58, 0.93)),
            ],
            timestamp_sec=520.0,
            frame_index=2,
        )
        steps_trace.append(s2)

    elif payload.scenario_type == "BETWEEN_SETS_GRACE":
        s1 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.96, (0.45, 0.84, 0.55, 0.92)),
                Detection(3, "Person", 0.96, (0.40, 0.30, 0.60, 0.88), appearance_hist=alex_hist),
            ],
            timestamp_sec=600.0,
            frame_index=1,
        )
        steps_trace.append(s1)
        s2 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.96, (0.45, 0.84, 0.55, 0.92)),
            ],
            timestamp_sec=645.0,
            frame_index=2,
        )
        steps_trace.append(s2)

    else:
        s1 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.91, (0.45, 0.84, 0.55, 0.92)),
                Detection(3, "Person", 0.89, (0.40, 0.30, 0.58, 0.88), appearance_hist=alex_hist),
            ],
            timestamp_sec=700.0,
            frame_index=1,
        )
        steps_trace.append(s1)
        s2 = cv_pipeline.process_detections_step(
            db=db,
            camera_id=payload.camera_id,
            station_id=payload.station_id,
            detections=[
                Detection(eq_cls_id, eq_cls_name, 0.88, (0.35, 0.52, 0.45, 0.62)),
                Detection(3, "Person", 0.82, (0.30, 0.26, 0.50, 0.84), appearance_hist=alex_hist),
                Detection(3, "Person", 0.79, (0.34, 0.28, 0.54, 0.85), appearance_hist=jordan_hist),
            ],
            timestamp_sec=730.0,
            occluded=(payload.scenario_type == "OCCLUDED_INCONCLUSIVE"),
            frame_index=2,
        )
        steps_trace.append(s2)

    final_step = steps_trace[-1]
    return {
        "scenario_type": payload.scenario_type,
        "camera_id": payload.camera_id,
        "station_id": payload.station_id,
        "steps_executed": len(steps_trace),
        "final_station_state": final_step["current_state"],
        "generated_event": final_step["generated_event"],
        "trace": steps_trace,
    }
