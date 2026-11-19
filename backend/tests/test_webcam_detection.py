import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from uuid import uuid4

from app.config import settings
from app.cv import webcam
from app.cv.detector import AllRackDetector, Detection
from app.cv.pipeline import cv_pipeline
from app.cv.track_identity import FaceCandidate
from app.main import app
from app.db.database import Base, get_db
from app.db.models import FaceSample, FaceTemplate, Member


@pytest.fixture(autouse=True)
def webcam_database():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        def dependency():
            yield db
        app.dependency_overrides[get_db] = dependency
        webcam._sessions.clear()
        try:
            yield db
        finally:
            app.dependency_overrides.pop(get_db, None)
            webcam._sessions.clear()
    engine.dispose()


def encoded_frame(size=(96, 160), color=(0, 0, 255)):
    frame = np.full((*size, 3), color, np.uint8)
    ok, encoded = cv2.imencode(".png", frame)
    assert ok
    return encoded.tobytes()


def test_webcam_accepts_close_up_people_and_uses_the_full_frame():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector._person_model = object()
    detector.person_conf_threshold = .25
    frame = np.zeros((240, 320, 3), np.uint8)
    seen = []

    def detect(model, image, conf_thresh):
        assert model is detector._person_model and image is frame
        seen.append(conf_thresh)
        return [(0, .92, (0., 0., 1., 1.)),  # close-up covering > CCTV's 55% area limit
                (0, .8, (.01, .01, .1, .15)),  # would be inside CAM_01's mirror mask
                (0, .1, (.2, .2, .4, .5)), (1, .9, (.2, .2, .4, .5)),
                (0, float("nan"), (.2, .2, .4, .5)), (0, .9, (.9, .9, .1, .1))]

    detector._run_raw_torch_yolo = detect
    people = detector.detect_webcam_people(frame)
    assert len(people) == 2 and seen == [settings.person_tracking_conf_threshold]
    assert all(person.class_name == "Person" and person.source == "COCO_PERSON" for person in people)
    assert people[0].bbox_xyxy == (0., 0., 1., 1.)


def test_webcam_missing_person_model_has_no_motion_or_equipment_fallback():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector._person_model = None
    with pytest.raises(RuntimeError, match="Person detector is unavailable"):
        detector.detect_webcam_people(np.zeros((96, 160, 3), np.uint8))


@pytest.mark.parametrize("camera_id", ["CAM_01", "CAM_02", "CAM_03"])
def test_webcam_api_returns_real_model_boxes_without_saving(camera_id, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(settings, "media_dir", str(tmp_path))

    def detect(frame):
        seen.append(frame)
        return [Detection(3, "Person", .92, (.1, .2, .9, .95), source="COCO_PERSON")]

    monkeypatch.setattr(cv_pipeline.detector, "detect_webcam_people", detect)
    client = TestClient(app)
    response = client.post(f"/api/cv/webcam/{camera_id}/detect", files={"file": ("webcam.png", encoded_frame(), "image/png")})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["camera_id"] == camera_id
    assert (result["width"], result["height"], result["person_count"]) == (160, 96, 1)
    assert result["persons"][0]["bbox"] == [.1, .2, .9, .95]
    assert result["persons"][0]["confidence"] == .92
    assert result["persons"][0]["source"] == "COCO_PERSON"
    assert result["processing_ms"] >= 0
    assert seen[0][0, 0].tolist() == [255, 0, 0]  # RGB input to the model
    assert list(tmp_path.iterdir()) == []


def test_webcam_empty_scene_is_a_successful_zero_count(monkeypatch):
    monkeypatch.setattr(cv_pipeline.detector, "detect_webcam_people", lambda frame: [])
    response = TestClient(app).post("/api/cv/webcam/CAM_01/detect", files={"file": ("frame.png", encoded_frame(), "image/png")})
    assert response.status_code == 200
    assert response.json()["person_count"] == 0 and response.json()["persons"] == []


@pytest.mark.parametrize("camera_id,content,content_type,status", [
    ("CAM_99", b"image", "image/png", 400),
    ("CAM_01", b"image", "text/plain", 415),
    ("CAM_01", b"", "image/png", 422),
    ("CAM_01", b"not a png", "image/png", 422),
    ("CAM_01", b"x" * (webcam.MAX_FRAME_BYTES + 1), "image/jpeg", 413),
])
def test_webcam_rejects_invalid_input_before_inference(camera_id, content, content_type, status, monkeypatch):
    def unexpected(frame):
        pytest.fail("Invalid input must not invoke the detector")
    monkeypatch.setattr(cv_pipeline.detector, "detect_webcam_people", unexpected)
    response = TestClient(app).post(f"/api/cv/webcam/{camera_id}/detect", files={"file": ("frame.png", content, content_type)})
    assert response.status_code == status


def test_webcam_dimension_guard_rejects_large_images(monkeypatch):
    monkeypatch.setattr(cv_pipeline.detector, "detect_webcam_people", lambda frame: pytest.fail("Oversized frame reached inference"))
    response = TestClient(app).post("/api/cv/webcam/CAM_01/detect",
                                    files={"file": ("large.png", encoded_frame((32, 1921)), "image/png")})
    assert response.status_code == 422


def test_webcam_busy_response_is_bounded_and_service_recovers(monkeypatch):
    monkeypatch.setattr(cv_pipeline.detector, "detect_webcam_people", lambda frame: [])
    client = TestClient(app)
    assert webcam._webcam_lock.acquire(blocking=False)
    try:
        response = client.post("/api/cv/webcam/CAM_01/detect", files={"file": ("frame.png", encoded_frame(), "image/png")})
        assert response.status_code == 429 and response.headers["Retry-After"] == "1"
    finally:
        webcam._webcam_lock.release()
    recovered = client.post("/api/cv/webcam/CAM_01/detect", files={"file": ("frame.png", encoded_frame(), "image/png")})
    assert recovered.status_code == 200


def test_webcam_model_failure_reports_unavailable_and_releases_capacity(monkeypatch):
    def unavailable(frame):
        raise RuntimeError("Person detector is unavailable")
    monkeypatch.setattr(cv_pipeline.detector, "detect_webcam_people", unavailable)
    client = TestClient(app)
    result = client.post("/api/cv/webcam/CAM_01/detect", files={"file": ("frame.png", encoded_frame(), "image/png")})
    assert result.status_code == 503
    monkeypatch.setattr(cv_pipeline.detector, "detect_webcam_people", lambda frame: [])
    assert client.post("/api/cv/webcam/CAM_01/detect", files={"file": ("frame.png", encoded_frame(), "image/png")}).status_code == 200


@pytest.fixture
def identity_camera(webcam_database, monkeypatch):
    db = webcam_database
    member = Member(id="MEM-WEBCAM-QA", member_number="#WEBCAM-QA", full_name="Webcam QA Member",
                    short_name="Webcam Q.", initials="WQ", email="qa@example.test", phone="0",
                    account_state="Active", is_checked_in=True)
    member.face_template = FaceTemplate(embedding=[1., 0., 0.], model_id=settings.face_model_id,
                                       samples=[FaceSample(pose=pose, embedding=[1., 0., 0.])
                                                for pose in ("front", "left", "right")])
    db.add(member)
    db.commit()
    monkeypatch.setattr(cv_pipeline.detector, "detect_webcam_people", lambda frame:
                        [Detection(3, "Person", .95, (.1, .1, .9, .95), source="COCO_PERSON")])
    monkeypatch.setattr(webcam.face_service, "_candidate", lambda frame, timestamp: (
        FaceCandidate(timestamp, timestamp + 100, 80, 120, .95, frame), "COLLECTING_FACE"))
    monkeypatch.setattr(webcam.face_service, "_candidate_embedding", lambda candidate: np.array([1., 0., 0.]))
    client = TestClient(app)

    def observe(session_id, timestamp, camera="CAM_01"):
        response = client.post(f"/api/cv/webcam/{camera}/detect",
                               data={"session_id": str(session_id), "timestamp_sec": str(timestamp)},
                               files={"file": ("frame.png", encoded_frame(), "image/png")})
        assert response.status_code == 200, response.text
        return response.json()

    return db, member, client, observe


def test_webcam_confirms_member_name_and_id_after_three_frames(identity_camera):
    db, member, client, observe = identity_camera
    session_id = uuid4()
    first = observe(session_id, 0)["persons"][0]
    assert first["verification_state"] == "PENDING" and first["member_id"] is None
    assert first["identity_reason"] == "CONFIRMING"
    assert observe(session_id, .5)["persons"][0]["member_id"] is None
    assert observe(session_id, 1)["persons"][0]["member_id"] is None
    result = observe(session_id, 1.5)
    person = result["persons"][0]
    assert person["track_id"] == first["track_id"]
    assert person["member_id"] == member.id and person["member_name"] == member.full_name
    assert person["verification_state"] == "VERIFIED" and person["identity_source"] == "SFACE"
    assert result["recognition"]["eligible_members"] == 1
    assert "embedding" not in str(result)


def test_webcam_identity_is_isolated_by_session_and_camera(identity_camera):
    db, member, client, observe = identity_camera
    session_id = uuid4()
    for timestamp in (0, .5, 1, 1.5):
        observe(session_id, timestamp)
    assert observe(uuid4(), 2)["persons"][0]["member_id"] is None
    assert observe(session_id, 2, "CAM_02")["persons"][0]["member_id"] is None
    assert client.delete(f"/api/cv/webcam/CAM_01/sessions/{session_id}").status_code == 200
    assert observe(session_id, 3)["persons"][0]["member_id"] is None


def test_webcam_weak_face_preserves_identity_but_checkout_removes_it(identity_camera, monkeypatch):
    db, member, client, observe = identity_camera
    session_id = uuid4()
    for timestamp in (0, .5, 1, 1.5):
        observe(session_id, timestamp)
    monkeypatch.setattr(webcam.face_service, "_candidate", lambda frame, timestamp: (None, "LOOKING_FOR_FACE"))
    assert observe(session_id, 2)["persons"][0]["member_id"] == member.id
    member.is_checked_in = False
    db.commit()
    person = observe(session_id, 2.5)["persons"][0]
    assert person["member_id"] is None and person["identity_reason"] == "NO_ELIGIBLE_MEMBERS"


def test_webcam_replaced_enrollment_invalidates_a_verified_identity(identity_camera):
    db, member, client, observe = identity_camera
    session_id = uuid4()
    for timestamp in (0, .5, 1, 1.5):
        observe(session_id, timestamp)
    for sample in member.face_template.samples:
        sample.embedding = [0., 1., 0.]
    db.commit()
    for timestamp in (2, 2.5, 3, 3.5):
        person = observe(session_id, timestamp)["persons"][0]
    assert person["member_id"] is None and person["identity_reason"] == "NO_CONFIDENT_MATCH"


def test_webcam_duplicate_or_reversed_timestamps_cannot_verify_identity(identity_camera):
    db, member, client, observe = identity_camera
    session_id = uuid4()
    observe(session_id, 1)
    for timestamp in (1, .5, "nan", "inf", -1):
        response = client.post("/api/cv/webcam/CAM_01/detect", data={"session_id": str(session_id), "timestamp_sec": str(timestamp)},
                               files={"file": ("frame.png", encoded_frame(), "image/png")})
        assert response.status_code == 422
    assert observe(session_id, 2)["persons"][0]["verification_state"] == "PENDING"


def test_webcam_missing_face_models_keeps_video_detection_available(identity_camera, monkeypatch):
    from app.cv.face_service import FaceModelsUnavailable
    db, member, client, observe = identity_camera
    def unavailable(*args, **kwargs):
        raise FaceModelsUnavailable("Face models missing")
    monkeypatch.setattr(webcam.face_service, "identify_tracks", unavailable)
    result = observe(uuid4(), 0)
    assert result["person_count"] == 1 and result["persons"][0]["member_id"] is None
    assert result["recognition"]["available"] is False
    assert result["persons"][0]["identity_reason"] == "FACE_MODELS_UNAVAILABLE"


def test_video_finish_resolves_short_three_frame_closeup_and_discards_session(identity_camera):
    db, member, client, observe = identity_camera
    session_id = uuid4()
    for timestamp in (0, .5, 1):
        assert observe(session_id, timestamp)["persons"][0]["member_id"] is None
    url = f"/api/cv/webcam/CAM_01/sessions/{session_id}/finish"
    response = client.post(url)
    assert response.status_code == 200
    assert response.json()["verified_members"][0]["member_id"] == member.id
    assert response.json()["verified_members"][0]["local_track_id"].startswith("CAM_01_T_")
    assert client.post(url).json() == {"ended": True, "verified_members": []}
    assert ("CAM_01", str(session_id)) not in webcam._sessions


def test_expired_body_track_finalizes_face_batch_without_losing_its_identity(identity_camera):
    db, member, client, observe = identity_camera
    session_id = uuid4()
    for timestamp in (0, .5, 1):
        observe(session_id, timestamp)
    result = observe(session_id, 5.5)
    assert result["retired_identities"][0]["member_id"] == member.id
    assert all(person["member_id"] is None for person in result["persons"])


def test_two_crops_or_checkout_cannot_be_verified_at_finish(identity_camera):
    db, member, client, observe = identity_camera
    for count in (2, 3):
        session_id = uuid4()
        for i in range(count):
            observe(session_id, i * .5)
        if count == 3:
            member.is_checked_in = False
            db.commit()
        response = client.post(f"/api/cv/webcam/CAM_01/sessions/{session_id}/finish")
        assert response.status_code == 200 and response.json()["verified_members"] == []
