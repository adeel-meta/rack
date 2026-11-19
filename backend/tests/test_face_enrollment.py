"""API enrollment lifecycle and identity regressions without requiring model inference."""
import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.routes import members
from app.config import settings
from app.cv.detector import Detection
from app.cv.face_service import FaceIdentityService, FaceModelsUnavailable, enrolled_roster
from app.cv.tracker import MultiCameraTracker, TrackedObject
from app.db.database import Base, get_db
from app.db.models import FaceSample, FaceTemplate, Member
from app.main import app


def photo(level):
    ok, encoded = cv2.imencode(".png", np.full((160, 160, 3), level, np.uint8))
    assert ok
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode()


def enrollment():
    return {"face_photos": [{"pose": pose, "image": photo(level)}
                            for pose, level in zip(("front", "left", "right"), (90, 100, 110))]}


def profile(**updates):
    return {"full_name": "New Member", "email": "member@example.com", "phone": "123", **updates}


@pytest.fixture
def api(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    vector = [1.0] + [0.0] * 127
    monkeypatch.setattr(members.face_service, "extract_embedding", lambda image, enrollment=False: vector)
    monkeypatch.setattr(members.face_service, "ensure_available", lambda: None)
    with Session(engine) as db:
        def dependency():
            yield db
        app.dependency_overrides[get_db] = dependency
        try:
            yield TestClient(app), db
        finally:
            app.dependency_overrides.pop(get_db, None)
    engine.dispose()


def test_create_replace_delete_enrollment_preserves_member_and_history(api):
    client, db = api
    response = client.post("/api/members", json=profile(**enrollment()))
    assert response.status_code == 200, response.text
    member_id = response.json()["id"]
    assert member_id.startswith("MEM-") and len(member_id) <= 32
    assert response.json()["face_sample_count"] == 3
    assert response.json()["face_enrollment_status"] == "ENROLLED"
    assert db.query(FaceSample).count() == 3
    member = db.get(Member, member_id)
    member.points = 25
    db.commit()
    replaced = client.put(f"/api/members/{member_id}/face", json=enrollment())
    assert replaced.status_code == 200, replaced.text
    assert replaced.json()["points"] == 25
    assert db.query(FaceSample).count() == 3
    assert "embedding" not in replaced.text and "face_photos" not in replaced.text
    removed = client.delete(f"/api/members/{member_id}/face")
    assert removed.status_code == 200, removed.text
    assert removed.json()["face_sample_count"] == 0
    assert removed.json()["face_enrollment_status"] == "UNENROLLED"
    assert removed.json()["points"] == 25
    assert db.query(FaceSample).count() == 0
    assert db.query(FaceTemplate).count() == 0
    assert client.delete(f"/api/members/{member_id}/face").status_code == 200


def test_failed_enrollment_is_atomic_and_replacement_keeps_old_samples(api, monkeypatch):
    client, db = api
    member_id = client.post("/api/members", json=profile(**enrollment())).json()["id"]
    before = [sample.embedding for sample in db.query(FaceSample).all()]
    monkeypatch.setattr(members.face_service, "extract_embedding", lambda image, enrollment=False: None)
    failed = client.post("/api/members", json=profile(member_id="MEM-FAIL", **enrollment()))
    assert failed.status_code == 422
    assert db.get(Member, "MEM-FAIL") is None
    failed = client.put(f"/api/members/{member_id}/face", json=enrollment())
    assert failed.status_code == 422 and "front" in failed.text
    assert [sample.embedding for sample in db.query(FaceSample).all()] == before


def test_enrollment_rejects_missing_duplicate_mismatched_and_invalid_photos(api, monkeypatch):
    client, db = api
    payload = enrollment()
    payload["face_photos"].pop()
    assert client.post("/api/members", json=profile(**payload)).status_code == 422
    payload = enrollment()
    payload["face_photos"][1]["pose"] = "front"
    assert client.post("/api/members", json=profile(**payload)).status_code == 422
    payload = enrollment()
    payload["face_photos"][1]["image"] = payload["face_photos"][0]["image"]
    assert client.post("/api/members", json=profile(**payload)).status_code == 422
    monkeypatch.setattr(members.face_service, "extract_embedding", lambda image, enrollment=False:
                        ([1., 0.] if image[0, 0, 0] == 90 else [0., 1.]))
    mismatch = client.post("/api/members", json=profile(**enrollment()))
    assert mismatch.status_code == 422 and "same member" in mismatch.text
    for image in ("bad", "data:image/png;base64,%%%%", "data:image/png;base64,AAAA", photo(10).replace("image/png", "image/gif")):
        assert client.post("/api/face/validate-photo", json={"pose": "front", "image": image}).status_code == 422
    assert db.query(Member).count() == 0


def test_enrollment_readiness_and_legacy_write_errors_without_operator_key(api):
    client, db = api
    payload = {"pose": "front", "image": photo(90)}
    assert client.post("/api/face/validate-photo", json=payload).json()["valid"] is True
    assert client.get("/api/face/readiness").json()["enrollment_enabled"] is True
    created = client.post("/api/members", json=profile(**enrollment()))
    assert created.status_code == 200
    member_id = created.json()["id"]
    response = client.post("/api/members", json=profile(avatar_base64=photo(90)))
    assert response.status_code == 422 and "three labeled" in response.text
    assert client.put(f"/api/members/{member_id}/face", json={"avatar_base64": photo(90)}).status_code == 422
    assert client.delete(f"/api/members/{member_id}/face").status_code == 200


def test_retired_operator_key_header_is_ignored(api):
    client, db = api
    response = client.post("/api/face/validate-photo", json={"pose": "front", "image": photo(90)},
                           headers={"X-Face-Enrollment-Key": "obsolete-key"})
    assert response.status_code == 200


def test_missing_models_are_actionable(api, monkeypatch):
    client, db = api
    def unavailable(*args, **kwargs):
        raise FaceModelsUnavailable("Face models missing")
    monkeypatch.setattr(members.face_service, "ensure_available", unavailable)
    monkeypatch.setattr(members.face_service, "extract_embedding", unavailable)
    readiness = client.get("/api/face/readiness").json()
    assert readiness["models_ready"] is False and readiness["enrollment_enabled"] is False
    response = client.post("/api/members", json=profile(**enrollment()))
    assert response.status_code == 503 and "Face models missing" in response.text
    assert db.query(Member).count() == 0


def test_legacy_enrollment_and_multiple_samples_rank_distinct_members(api):
    client, db = api
    member_id = client.post("/api/members", json=profile()).json()["id"]
    db.add(FaceTemplate(member_id=member_id, embedding=[1., 0., 0.], model_id=settings.face_model_id))
    db.commit()
    assert client.get("/api/members").json()[0]["face_sample_count"] == 1
    assert enrolled_roster(db)[1][member_id] == [1., 0., 0.]
    track = TrackedObject(1, 3, "Person", (.1, .1, .3, .7), .9, "CAM_01")
    templates = {member_id: [[1., 0., 0.], [.99, .01, 0.], [.98, .02, 0.]], "OTHER": [[0., 1., 0.]]}
    service = FaceIdentityService()
    for timestamp in range(3):
        service.observe_embedding(track, [1., 0., 0.], templates, timestamp)
    assert track.member_id == member_id
    assert track.second_best_score == 0


def test_cross_camera_confirmation_duplicate_frames_and_changed_enrollment():
    service = FaceIdentityService()
    tracker = MultiCameraTracker()
    detection = Detection(3, "Person", .95, (.1, .1, .3, .7), [.3, .5, .2])
    templates = {"MEM-STABLE": [[1., 0., 0.]]}
    first = tracker.update("CAM_01", [detection], timestamp_sec=0)[0]
    for timestamp in range(3):
        service.observe_embedding(first, [1., 0., 0.], templates, timestamp)
    second = tracker.update("CAM_02", [detection], timestamp_sec=0)[0]
    assert second.track_id != first.track_id
    assert second.member_id is None
    for _ in range(3):
        service.observe_embedding(second, [1., 0., 0.], templates, 0)
    assert second.verification_state == "PENDING"
    assert second.consistent_face_observations == 1
    for timestamp in (1, 2):
        service.observe_embedding(second, [1., 0., 0.], templates, timestamp)
    assert second.member_id == first.member_id == "MEM-STABLE"
    service.invalidate_unenrolled([first, second], {"MEM-STABLE": [[0., 1., 0.]]})
    assert first.member_id is None and second.member_id is None
    assert first.match_score == 0 and first.identity_source is None


def test_roster_refresh_sees_replacement_checkout_and_deleted_pending_identity(api):
    client, db = api
    member_id = client.post("/api/members", json=profile(**enrollment())).json()["id"]
    roster, templates = enrolled_roster(db)
    service = FaceIdentityService()
    track = TrackedObject(1, 3, "Person", (.1, .1, .3, .7), .9, "CAM_01")
    for timestamp in range(3):
        service.observe_embedding(track, templates[member_id][0], templates, timestamp)
    assert track.member_id == member_id
    with Session(db.bind) as writer:
        writer.get(FaceSample, (member_id, "front")).embedding = [0.] + [1.] + [0.] * 126
        writer.commit()
    fresh = enrolled_roster(db)[1]
    service.invalidate_unenrolled([track], fresh)
    assert track.member_id is None
    for timestamp in range(3, 6):
        service.observe_embedding(track, fresh[member_id][0], fresh, timestamp)
    assert track.member_id == member_id
    client.patch(f"/api/members/{member_id}/checkin")
    service.invalidate_unenrolled([track], enrolled_roster(db)[1])
    assert track.member_id is None
    track.pending_member_id = member_id
    track.verification_state = "PENDING"
    service.invalidate_unenrolled([track], {})
    assert track.pending_member_id is None and track.verification_state == "UNKNOWN"


def test_ambiguous_body_association_clears_verified_identity():
    tracker = MultiCameraTracker()
    first = Detection(3, "Person", .95, (.1, .1, .3, .7), [.3, .5, .2])
    second = Detection(3, "Person", .95, (.11, .1, .31, .7), [.3, .5, .2])
    track = tracker.update("CAM_01", [first], timestamp_sec=0)[0]
    track.member_id = "MEM-1"
    track.verification_state = "VERIFIED"
    tracker.update("CAM_01", [first, second], timestamp_sec=1)
    assert track.member_id is None and track.verification_state == "UNKNOWN"


def test_enrollment_and_member_points_survive_database_reopen(tmp_path):
    url = f"sqlite:///{tmp_path / 'identity.db'}"
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        member = Member(id="MEM-PERSIST", member_number="#PERSIST", full_name="Persistent Member",
                        short_name="Persistent M.", initials="PM", email="test@example.com", phone="123",
                        points=25, is_checked_in=True, account_state="Active")
        member.face_template = FaceTemplate(embedding=[1., 0., 0.], model_id=settings.face_model_id,
                                           samples=[FaceSample(pose=pose, embedding=[1., 0., 0.])
                                                    for pose in ("front", "left", "right")])
        db.add(member)
        db.commit()
    engine.dispose()
    reopened = create_engine(url)
    with Session(reopened) as db:
        assert db.get(Member, "MEM-PERSIST").points == 25
        assert db.get(Member, "MEM-PERSIST").face_sample_count == 3
        assert list(enrolled_roster(db)[1]) == ["MEM-PERSIST"]
    reopened.dispose()


def test_face_quality_rejects_multiple_small_blurry_and_badly_lit_faces():
    service = FaceIdentityService()
    face = np.zeros(15, np.float32)
    face[2:4] = 100
    face[14] = .95

    class Detector:
        faces = np.array([face])

        def setInputSize(self, size):
            pass

        def detect(self, image):
            return None, self.faces

    class Recognizer:
        aligned = np.repeat(((np.indices((112, 112)).sum(axis=0) % 2) * 255).astype(np.uint8)[:, :, None], 3, axis=2)

        def alignCrop(self, image, detected):
            return self.aligned

        def feature(self, image):
            return np.ones((1, 128), np.float32)

    detector, recognizer = Detector(), Recognizer()
    service._detector, service._recognizer = detector, recognizer
    image = np.zeros((160, 160, 3), np.uint8)
    assert len(service.extract_embedding(image, enrollment=True)) == 128
    detector.faces = np.array([face, face])
    assert service.extract_embedding(image, enrollment=True) is None
    detector.faces = np.array([face])
    detector.faces[0, 2:4] = 60
    assert service.extract_embedding(image, enrollment=True) is None
    assert service.extract_embedding(image) is not None  # distant runtime face gate remains 40px
    detector.faces = np.array([face])
    recognizer.aligned = np.full((112, 112, 3), 128, np.uint8)
    assert service.extract_embedding(image, enrollment=True) is None
    # Sharp but too dark/bright still fails the illumination guard.
    texture = (np.indices((112, 112)).sum(axis=0) % 2).astype(np.uint8) * 10
    for aligned in (texture, texture + 240):
        recognizer.aligned = np.repeat(aligned[:, :, None], 3, axis=2)
        assert service.extract_embedding(image, enrollment=True) is None
