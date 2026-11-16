import numpy as np
import pytest
import base64
import asyncio
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.cv.attribution import AttributionEngine
from app.cv.detector import Detection
import cv2
from app.cv.face_service import FaceIdentityService, FaceModelsUnavailable, enrolled_roster
from app.cv.state_machine import StateTransitionResult
from app.cv.tracker import MultiCameraTracker, TrackedObject
from app.services.rule_engine import apply_rule_for_event
from app.db.database import Base
from app.db.models import FaceTemplate, Member
from app.schemas import MemberOut
from app.schemas import MemberCreate
from app.api.routes.members import create_member, _require_enrollment_access, _embedding_from_photo
from app.api.routes.cameras import upload_and_analyze_video, remove_uploaded_video
from app.config import settings


def person():
    return TrackedObject(1, 3, "Person", (0.1, 0.1, 0.8, 0.9), 0.97, "CAM_01")


def test_hsv_continues_body_track_but_never_assigns_member():
    tracker = MultiCameraTracker()
    detection = Detection(3, "Person", 0.97, (0.1, 0.1, 0.8, 0.9), [0.3, 0.5, 0.2])
    roster = [{"id": "MEM-1", "appearance_signature": {"hist": [0.3, 0.5, 0.2]}}]
    first = tracker.update("CAM_01", [detection], roster)[0]
    second = tracker.update("CAM_01", [detection], roster)[0]
    assert first.track_id == second.track_id
    assert second.member_id is None


def test_no_face_keeps_identity_pending():
    service = FaceIdentityService()
    track = person()
    service.extract_embedding = lambda crop: None
    service.identify_tracks(np.zeros((200, 200, 3), np.uint8), [track], {"MEM-1": [1, 0, 0]})
    assert track.verification_state == "UNKNOWN"


def test_repeated_match_and_face_away_continuity():
    service = FaceIdentityService(min_cosine=0.4, min_margin=0.08)
    track = person()
    templates = {"MEM-1": [1, 0, 0], "MEM-2": [0, 1, 0]}
    for expected in ("PENDING", "PENDING", "VERIFIED"):
        service.observe_embedding(track, [1, 0, 0], templates)
        assert track.verification_state == expected
    assert track.member_id == "MEM-1"
    service.extract_embedding = lambda crop: None
    service.identify_tracks(np.zeros((200, 200, 3), np.uint8), [track], templates)
    assert track.member_id == "MEM-1"


def test_close_second_and_contradiction_clear_identity():
    service = FaceIdentityService(min_cosine=0.4, min_margin=0.08)
    track = person()
    close = {"MEM-1": [1, 0, 0], "MEM-2": [0.999, 0.04, 0]}
    service.observe_embedding(track, [1, 0, 0], close)
    assert track.verification_state == "UNKNOWN"
    clear = {"MEM-1": [1, 0, 0], "MEM-2": [0, 1, 0]}
    for _ in range(3):
        service.observe_embedding(track, [1, 0, 0], clear)
    assert track.member_id == "MEM-1"
    service.observe_embedding(track, [0, 1, 0], clear)
    assert track.member_id is None
    assert track.verification_state == "UNKNOWN"


def test_weak_face_frame_preserves_verified_identity_and_last_good_scores():
    service = FaceIdentityService(min_cosine=0.4, min_margin=0.08)
    track = person()
    clear = {"MEM-1": [1, 0, 0], "MEM-2": [0, 1, 0]}
    for _ in range(3):
        service.observe_embedding(track, [1, 0, 0], clear)
    last_score = track.match_score
    service.observe_embedding(track, [0.1, 0.1, 0.98], clear)
    assert track.member_id == "MEM-1"
    assert track.verification_state == "VERIFIED"
    assert track.match_score == last_score


def test_pending_identity_survives_short_camera_handoff():
    tracker = MultiCameraTracker()
    detection = Detection(3, "Person", 0.97, (0.1, 0.1, 0.8, 0.9), [0.3, 0.5, 0.2])
    first = tracker.update("CAM_01", [detection])[0]
    first.pending_member_id = "MEM-1"
    first.consistent_face_observations = 2
    first.verification_state = "PENDING"
    tracker.update("CAM_01", [])
    second = tracker.update("CAM_02", [detection])[0]
    assert second.track_id == first.track_id
    assert second.pending_member_id == "MEM-1"
    assert second.consistent_face_observations == 2


def test_empty_enrollment_key_cannot_authorize(monkeypatch):
    monkeypatch.setattr(settings, "face_enrollment_enabled", True)
    monkeypatch.setattr(settings, "face_enrollment_admin_key", "")
    with pytest.raises(HTTPException) as exc:
        _require_enrollment_access("")
    assert exc.value.status_code == 403


def test_missing_models_report_service_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "face_detector_path", "/tmp/no_yunet_model.onnx")
    monkeypatch.setattr(settings, "face_recognizer_path", "/tmp/no_sface_model.onnx")
    with pytest.raises(FaceModelsUnavailable):
        FaceIdentityService().ensure_available()
    ok, encoded = cv2.imencode(".png", np.zeros((100, 100, 3), dtype=np.uint8))
    assert ok
    photo = "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode()
    with pytest.raises(HTTPException) as exc:
        _embedding_from_photo(photo)
    assert exc.value.status_code == 503


def test_upload_stages_video_until_explicit_removal(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "media_dir", str(tmp_path))

    class Upload:
        filename = "pilot.mp4"

        def __init__(self):
            self.remaining = b"fake mp4"

        async def read(self, size):
            chunk, self.remaining = self.remaining, b""
            return chunk

    staged = asyncio.run(upload_and_analyze_video("CAM_01", Upload()))
    source = tmp_path / "uploads" / staged["uploaded_file"]
    assert source.read_bytes() == b"fake mp4"
    assert staged["source_url"] == f"/media/uploads/{source.name}"
    assert remove_uploaded_video("CAM_01", source.name)["removed"] is True
    assert list((tmp_path / "uploads").iterdir()) == []


def test_unenrolled_or_checked_out_identity_is_removed():
    track = person()
    track.member_id = "MEM-1"
    track.verification_state = "VERIFIED"
    FaceIdentityService.invalidate_unenrolled([track], {})
    assert track.member_id is None


def test_roster_filters_enrollment_and_public_response_hides_template():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        enrolled = Member(id="MEM-1", member_number="#1", full_name="One Person", short_name="One P.",
                          initials="OP", email="one@example.com", phone="1", account_state="Active", is_checked_in=True)
        unenrolled = Member(id="MEM-2", member_number="#2", full_name="Two Person", short_name="Two P.",
                            initials="TP", email="two@example.com", phone="2", account_state="Active", is_checked_in=True)
        db.add_all([enrolled, unenrolled])
        db.add(FaceTemplate(member_id="MEM-1", embedding=[1.0, 0.0, 0.0], model_id="sface_2021dec"))
        db.commit()
        roster, templates = enrolled_roster(db)
        assert [item["id"] for item in roster] == ["MEM-1"]
        assert list(templates) == ["MEM-1"]
        public = MemberOut.model_validate(enrolled).model_dump()
        assert public["face_enrollment_status"] == "ENROLLED"
        assert "embedding" not in public and "appearance_signature" not in public
        enrolled.is_checked_in = False
        db.commit()
        assert enrolled_roster(db) == ([], {})


def test_member_creation_does_not_fake_enrollment():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        payload = MemberCreate(member_id="MEM-42", full_name="New Person",
                               email="new@example.com", phone="123")
        member = create_member(payload, db, x_face_enrollment_key="")
        assert member.face_template is None
        assert member.appearance_signature == {}
        with pytest.raises(HTTPException) as exc:
            create_member(payload.model_copy(update={"member_id": "MEM-43", "avatar_base64": "data:image/png;base64,AAAA"}),
                          db, x_face_enrollment_key="")
        assert exc.value.status_code == 403


def test_unverified_event_has_zero_points():
    track = person()
    transition = StateTransitionResult(
        station_id="STA_01", previous_state="IN_USE", current_state="RESTORED",
        transition_occurred=True, event_trigger="RESTORED", restorer_track=track,
        nearby_person_tracks=[track],
    )
    decision = AttributionEngine(auto_score_enabled=True).evaluate(transition, {})
    assert decision.outcome_category == "INCONCLUSIVE"
    assert apply_rule_for_event(None, None, decision, None, "EVT-TEST")["points_delta"] == 0


def test_verified_face_does_not_override_ambiguous_action_or_pilot_gate():
    track = person()
    track.member_id = "MEM-1"
    track.verification_state = "VERIFIED"
    track.match_score = 0.8
    track.second_best_score = 0.2
    transition = StateTransitionResult(
        station_id="STA_01", previous_state="IN_USE", current_state="RESTORED",
        transition_occurred=True, event_trigger="RESTORED", restorer_track=track,
        nearby_person_tracks=[track], action_ambiguous=True,
    )
    member = {"MEM-1": {"short_name": "One P.", "member_number": "#1"}}
    decision = AttributionEngine(auto_score_enabled=True).evaluate(transition, member)
    assert decision.outcome_category == "INCONCLUSIVE"
    assert "equally close" in decision.inconclusive_reason
    transition.action_ambiguous = False
    assert AttributionEngine(auto_score_enabled=False).evaluate(transition, member).outcome_category == "INCONCLUSIVE"
