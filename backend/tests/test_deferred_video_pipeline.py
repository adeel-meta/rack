"""Exercise delayed identity through the real video loop, event persistence, and report."""
import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import settings
from app.cv import video_pipeline
from app.cv.detector import Detection
from app.cv.state_machine import StateTransitionResult
from app.cv.track_identity import FaceCandidate, TrackIdentityService
from app.db.database import Base
from app.db.models import ComplianceEvent, FaceTemplate, Member, Station
from app.db.seed import seed_initial_data


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Video rendering requires ffmpeg")
def test_video_event_created_before_face_confirmation_is_resolved_later(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "media_dir", str(tmp_path / "media"))
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    source = tmp_path / "delayed-identity.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 240))
    assert writer.isOpened()
    for _ in range(10):
        writer.write(np.full((240, 320, 3), 100, np.uint8))
    writer.release()

    class RecordedEquipmentAction:
        def __init__(self, station_id, **kwargs):
            self.station_id = station_id
            self.state = "NON_COMPLIANT"
            self.creator_track = self.last_interactor_track = None

        def step(self, tracks, timestamp_sec, occluded=False):
            first_action = self.creator_track is None
            if first_action:
                self.creator_track = self.last_interactor_track = next(t for t in tracks if t.class_name == "Person")
            return StateTransitionResult(self.station_id, "IN_USE", self.state, first_action,
                                         event_trigger="NON_COMPLIANT" if first_action else None,
                                         event_type="Equipment left outside rack", creator_track=self.creator_track,
                                         nearby_person_tracks=[self.creator_track])

    monkeypatch.setattr(video_pipeline, "StationStateMachine", RecordedEquipmentAction)
    monkeypatch.setattr(video_pipeline, "calibration_status", lambda *args: {"valid": True, "errors": []})
    pipeline = video_pipeline.OfflineVideoTestPipeline.__new__(video_pipeline.OfflineVideoTestPipeline)
    pipeline.detector = SimpleNamespace(_yolo_model=object(), detect_frame=lambda **kwargs: [
        Detection(3, "Person", .95, (.1, .1, .8, .9), [1., 0., 0.], source="COCO_PERSON")])
    pipeline.face_service = TrackIdentityService()
    vector = [1.] + [0.] * 127
    monkeypatch.setattr(pipeline.face_service, "ensure_available", lambda: None)
    monkeypatch.setattr(pipeline.face_service, "_candidate", lambda frame, timestamp: (
        FaceCandidate(timestamp, timestamp + 100, 80, 120, .95, frame), "COLLECTING_FACE"))
    monkeypatch.setattr(pipeline.face_service, "_candidate_embedding", lambda item: np.array(vector))
    with Session(engine) as db:
        seed_initial_data(db)
        member = db.get(Member, "MEM-1084")
        member.is_checked_in, member.account_state = True, "Active"
        member.face_template = FaceTemplate(embedding=vector, model_id=settings.face_model_id)
        db.get(Station, "STA_01").polygon_zones = {"calibrated": True}
        db.commit()
        report = pipeline.run_video_file(db, str(source), sample_fps=5, use_calibration=True)
        assert report["video_metadata"]["tracking_engine"] == "ByteTrack"
        assert report["timeline"][0]["active_tracks"][0]["member_id"] is None
        assert report["timeline"][-1]["active_tracks"][0]["member_id"] == member.id
        assert len(report["generated_events"]) == 1
        event = db.get(ComplianceEvent, report["generated_events"][0]["id"])
        assert event.attributed_member_id == member.id
        assert event.event_metadata["local_track_id"] == "CAM_01_T_1"
        assert event.event_metadata["identity_resolved_at_sec"] > report["generated_events"][0]["timestamp_sec"]
        assert report["generated_events"][0]["identification_status"] == "VERIFIED"
        assert report["generated_events"][0]["attributed_member_id"] == member.id
        assert event.points_delta == 0 and event.attribution_status == "INCONCLUSIVE"
        assert (tmp_path / "media" / report["annotated_video_url"].removeprefix("/media/")).is_file()
    engine.dispose()
