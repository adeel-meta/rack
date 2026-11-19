"""Webcam detection and short-lived identity sessions; no media or events are saved."""
from collections import OrderedDict
from dataclasses import dataclass, field
import io
import math
import threading
import time

import cv2
import numpy as np
from PIL.JpegImagePlugin import JpegImageFile
from PIL.PngImagePlugin import PngImageFile

from app.cv.face_service import FaceModelsUnavailable, enrolled_roster
from app.cv.byte_tracker import ByteTrackMultiCameraTracker
from app.cv.track_identity import TrackIdentityService

MAX_FRAME_BYTES = 2_000_000
_webcam_lock = threading.Lock()
_sessions = OrderedDict()
SESSION_IDLE_SEC = 60
MAX_SESSIONS = 32
face_service = TrackIdentityService()


@dataclass
class WebcamSession:
    tracker: ByteTrackMultiCameraTracker = field(default_factory=lambda: ByteTrackMultiCameraTracker(max_age_sec=4.0))
    last_timestamp: float = -1.0
    last_used: float = field(default_factory=time.monotonic)


def discard_webcam_session(camera_id, session_id):
    with _webcam_lock:
        _sessions.pop((camera_id, str(session_id)), None)


def finish_webcam_session(camera_id, session_id, db):
    with _webcam_lock:
        session = _sessions.pop((camera_id, str(session_id)), None)
        if session is None:
            return {"ended": True, "verified_members": []}
        roster, templates = enrolled_roster(db)
        members = {member["id"]: member for member in roster}
        tracks = session.tracker.active_tracks.get(camera_id, []) + session.tracker.drain_retired(camera_id)
        face_service.invalidate_unenrolled(tracks, templates)
        face_service.finalize_tracks(tracks, templates)
        return {"ended": True, "verified_members": [
            {"member_id": track.member_id, "member_name": members[track.member_id]["full_name"],
             "local_track_id": track.local_track_id}
            for track in tracks if track.verification_state == "VERIFIED" and track.member_id in members]}


def _session(camera_id, session_id):
    now = time.monotonic()
    for key in list(_sessions):
        if now - _sessions[key].last_used > SESSION_IDLE_SEC:
            del _sessions[key]
    if session_id is None:
        return WebcamSession()
    key = (camera_id, str(session_id))
    current = _sessions.pop(key, None) or WebcamSession()
    current.last_used = now
    _sessions[key] = current
    while len(_sessions) > MAX_SESSIONS:
        _sessions.popitem(last=False)
    return current


class WebcamBusy(RuntimeError):
    pass


def analyze_webcam_frame(detector, content: bytes, camera_id: str, db, session_id=None, timestamp_sec=None):
    # Bound work across clients; a slow inference must not build a frame backlog.
    if not _webcam_lock.acquire(blocking=False):
        raise WebcamBusy("A webcam frame is already processing. Retrying shortly")
    try:
        started = time.perf_counter()
        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            parser = PngImageFile
        elif content.startswith(b"\xff\xd8"):
            parser = JpegImageFile
        else:
            raise ValueError("Send a valid JPEG or PNG webcam frame")
        try:
            # Use explicit parsers because Ultralytics patches Image.open.
            with parser(io.BytesIO(content)) as source:
                width, height = source.size
                if min(width, height) < 32 or max(width, height) > 1920 or width * height > 2_073_600:
                    raise ValueError("Webcam frames must be at least 32px and no larger than 1920px / 2 megapixels")
                source.verify()
            frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Could not decode the webcam frame")
        except (OSError, SyntaxError, cv2.error) as exc:
            raise ValueError("Could not decode the webcam frame; retry with JPEG or PNG") from exc
        height, width = frame.shape[:2]
        timestamp = time.monotonic() if timestamp_sec is None else timestamp_sec
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Frame timestamp must be finite and non-negative")
        session = _session(camera_id, session_id)
        if timestamp <= session.last_timestamp:
            raise ValueError("Frame timestamp must increase within a webcam session")
        people = detector.detect_webcam_people(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        roster, templates = enrolled_roster(db)
        members = {member["id"]: member for member in roster}
        tracks = session.tracker.update(camera_id, people, timestamp_sec=timestamp, frame_size=(width, height))
        face_service.invalidate_unenrolled(session.tracker.active_tracks.get(camera_id, []), templates)
        recognition_error = None
        if templates:
            try:
                face_service.identify_tracks(frame, tracks, templates, timestamp)
            except FaceModelsUnavailable as exc:
                recognition_error = str(exc)
                for track in session.tracker.active_tracks.get(camera_id, []):
                    track.clear_identity()
        retired = session.tracker.drain_retired(camera_id)
        if not recognition_error:
            face_service.finalize_tracks(retired, templates)
        session.last_timestamp = timestamp
        persons = []
        for track in tracks:
            member = members.get(track.member_id)
            reason = ("FACE_MODELS_UNAVAILABLE" if recognition_error else
                      "NO_ELIGIBLE_MEMBERS" if not templates else
                      "VERIFIED" if member else
                      "CONFIRMING" if track.verification_state == "PENDING" else track.face_feedback)
            persons.append({"class_name": "Person", "confidence": track.confidence,
                            "bbox": list(track.bbox_xyxy), "source": track.detection_source,
                            "track_id": track.track_id, "member_id": track.member_id,
                            "local_track_id": track.local_track_id, "identity_epoch": track.identity_epoch,
                            "face_sample_count": track.face_sample_count, "face_batch_done": track.face_batch_done,
                            "face_batch_count": track.face_batch_count,
                            "member_name": member["full_name"] if member else None,
                            "verification_state": track.verification_state,
                            "identity_source": track.identity_source, "identity_score": track.match_score,
                            "identity_reason": reason})
        return {
            "camera_id": camera_id,
            "width": width,
            "height": height,
            "model": "YOLOv8n person detector",
            "person_count": len(persons),
            "processing_ms": round((time.perf_counter() - started) * 1000, 1),
            "persons": persons,
            "timestamp_sec": timestamp,
            "tracking": {"engine": "ByteTrack", "target_fps": 5, "run_id": session.tracker.run_id},
            "retired_identities": [{"member_id": track.member_id, "member_name": members[track.member_id]["full_name"],
                                     "local_track_id": track.local_track_id}
                                    for track in retired if track.verification_state == "VERIFIED" and track.member_id in members],
            "recognition": {"available": recognition_error is None, "eligible_members": len(templates),
                            "message": recognition_error or ("Face recognition active" if templates else
                                        "No active, checked-in members have face enrollment")},
        }
    finally:
        _webcam_lock.release()
