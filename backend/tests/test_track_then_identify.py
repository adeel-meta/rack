from types import SimpleNamespace

import numpy as np
import pytest

from app.config import settings
from app.cv.byte_tracker import ByteTrackMultiCameraTracker
from app.cv.deferred_identity import DeferredIdentityResolver
from app.cv.detector import Detection
from app.cv.track_identity import FaceCandidate, TrackIdentityService
from app.cv.tracker import TrackedObject


def person(track_id=1, camera="CAM_01"):
    return TrackedObject(track_id, 3, "Person", (.1, .1, .8, .9), .95, camera)


def detection(left=.1, score=.9):
    return Detection(3, "Person", score, (left, .1, left + .2, .9), [1., 0., 0.],
                     source="COCO_PERSON", tracking_only=score < .25)


def candidate(timestamp, quality=100):
    return FaceCandidate(timestamp, quality, 80, 120, .95, np.ones((112, 112, 3), np.uint8))


def configured_service(monkeypatch, vectors=None):
    service = TrackIdentityService()
    monkeypatch.setattr(service, "_candidate", lambda frame, t: (candidate(t, t + 100), "COLLECTING_FACE"))
    calls = []
    def embed(item):
        calls.append(item.timestamp)
        return np.array(vectors[len(calls)-1] if vectors else [1., 0., 0.])
    monkeypatch.setattr(service, "_candidate_embedding", embed)
    return service, calls


def test_bytetrack_low_scores_refresh_body_but_do_not_create_tracks():
    tracker = ByteTrackMultiCameraTracker()
    assert tracker.update("CAM_01", [detection(score=.18)], timestamp_sec=0) == []
    first = tracker.update("CAM_01", [detection()], timestamp_sec=.2)
    # New tracks after the first update need confirmation.
    assert first == []
    first = tracker.update("CAM_01", [detection(.105)], timestamp_sec=.4)[0]
    first.member_id, first.verification_state = "MEM-A", "VERIFIED"
    weak = tracker.update("CAM_01", [detection(.11, .18)], timestamp_sec=.6)[0]
    assert weak.local_track_id == first.local_track_id and weak.member_id == "MEM-A"


def test_bytetrack_camera_and_source_expiration_do_not_transfer_identity():
    tracker = ByteTrackMultiCameraTracker(max_age_sec=1)
    track = tracker.update("CAM_01", [detection()], timestamp_sec=0)[0]
    track.member_id, track.verification_state = "MEM-A", "VERIFIED"
    other = tracker.update("CAM_02", [detection()], timestamp_sec=.2)[0]
    assert other.local_track_id != track.local_track_id and other.member_id is None
    tracker.update("CAM_01", [detection()], timestamp_sec=2)
    new = tracker.update("CAM_01", [detection()], timestamp_sec=2.2)[0]
    assert new.track_id != track.track_id and new.member_id is None


def test_bytetrack_recovers_short_occlusion_without_inventing_a_new_identity():
    tracker = ByteTrackMultiCameraTracker()
    track = tracker.update("CAM_01", [detection()], timestamp_sec=0)[0]
    track.member_id, track.verification_state = "MEM-A", "VERIFIED"
    assert tracker.update("CAM_01", [], timestamp_sec=.2) == []
    recovered = tracker.update("CAM_01", [detection()], timestamp_sec=.4)[0]
    assert recovered is track and recovered.member_id == "MEM-A"


@pytest.mark.parametrize("fragment_score", [.9, .18])
def test_bytetrack_keeps_a_person_id_through_a_partial_body_detection(fragment_score):
    tracker = ByteTrackMultiCameraTracker()
    neighbor = detection(left=.4)
    first, other = tracker.update("CAM_04", [detection(), neighbor], timestamp_sec=0, frame_size=(2560, 1440))
    last_full = detection(left=.11)
    tracker.update("CAM_04", [last_full, neighbor], timestamp_sec=.2)
    assert tracker.update("CAM_04", [neighbor], timestamp_sec=.4) == [other]
    for timestamp in (.6, .8):
        left = .15 + timestamp * .05
        fragment = Detection(3, "Person", fragment_score, (left, .16, left + .1, .43), [1., 0., 0.])
        observed = tracker.update("CAM_04", [fragment, neighbor], timestamp_sec=timestamp)
        assert first in observed and other in observed and len(observed) == 2
        assert first.bbox_xyxy == fragment.bbox_xyxy and first.observed_box == last_full.bbox_xyxy
        assert first.partial_observation
    observed = tracker.update("CAM_04", [detection(left=.15), neighbor], timestamp_sec=1.0)
    assert first in observed and other in observed and len(observed) == 2
    assert not first.partial_observation and first.velocity_xy == pytest.approx((.05, 0))


def test_bytetrack_does_not_link_a_fragment_overlapping_two_people():
    tracker = ByteTrackMultiCameraTracker()
    first, other = tracker.update("CAM_04", [detection(), detection(left=.24)], timestamp_sec=0)
    fragment = Detection(3, "Person", .9, (.225, .16, .32, .48), [1., 0., 0.])
    assert tracker.update("CAM_04", [fragment], timestamp_sec=.2) == []
    assert not first.partial_observation and not other.partial_observation


def test_body_prediction_uses_observed_motion_without_alternating_to_zero_velocity():
    tracker = ByteTrackMultiCameraTracker()
    for index in range(4):
        track = tracker.update("CAM_01", [detection(.1 + index*.01)], timestamp_sec=index*.2)[0]
        if index:
            assert track.velocity_xy[0] == pytest.approx(.05)
    predicted = tracker.predict("CAM_01", timestamp_sec=.8)[0]
    assert predicted.bbox_xyxy[0] == pytest.approx(.14)
    # A predicted intermediate frame must not become the next motion reference.
    updated = tracker.update("CAM_01", [detection(.14)], timestamp_sec=.8)[0]
    assert updated.velocity_xy[0] == pytest.approx(.05)


def test_bytetrack_predicts_across_missing_source_samples():
    tracker = ByteTrackMultiCameraTracker()

    def moving_person(step):
        x = .1 + step * .015
        return Detection(3, "Person", .95, (x, .1, x + .045, .4), [1., 0., 0.])

    for step in range(10):
        track = tracker.update("CAM_04", [moving_person(step)], timestamp_sec=step / 5,
                               frame_size=(1920, 1080))[0]
    # Prediction-only playback samples must not advance the last detection time.
    tracker.predict("CAM_04", 2.0)
    tracker.predict("CAM_04", 2.2)
    recovered = tracker.update("CAM_04", [moving_person(13)], timestamp_sec=2.6,
                               frame_size=(1920, 1080))
    assert recovered == [track] and track.hits == 11


def test_bytetrack_lost_track_age_is_independent_of_detection_count():
    tracker = ByteTrackMultiCameraTracker(max_age_sec=1)
    first = tracker.update("CAM_01", [detection()], timestamp_sec=0)[0]
    for index in range(1, 12):
        assert tracker.update("CAM_01", [], timestamp_sec=index * .05) == []
    recovered = tracker.update("CAM_01", [detection()], timestamp_sec=.6)
    assert recovered == [first]


def test_source_gap_reassociation_requires_identity_continuity():
    tracker = ByteTrackMultiCameraTracker()
    first = tracker.update("CAM_04", [detection()], timestamp_sec=0)[0]
    first.member_id, first.verification_state = "MEM-A", "VERIFIED"
    previous_epoch = first.identity_epoch
    different_person = detection()
    different_person.appearance_hist = [0., 1., 0.]
    recovered = tracker.update("CAM_04", [different_person], timestamp_sec=.8)[0]
    assert recovered is first
    assert recovered.identity_epoch > previous_epoch and recovered.member_id is None


def test_bytetrack_does_not_carry_member_identity_across_a_frame_aspect_change():
    tracker = ByteTrackMultiCameraTracker()
    first = tracker.update("CAM_04", [detection()], timestamp_sec=0, frame_size=(1920, 1080))[0]
    first.member_id, first.verification_state = "MEM-A", "VERIFIED"
    assert tracker.update("CAM_04", [detection()], timestamp_sec=.2, frame_size=(1280, 720)) == [first]
    assert tracker.update("CAM_04", [detection()], timestamp_sec=.4, frame_size=(720, 1280)) == []
    assert tracker.drain_retired("CAM_04") == [first]
    updated = tracker.update("CAM_04", [detection()], timestamp_sec=.6, frame_size=(720, 1280))[0]
    assert updated.local_track_id != first.local_track_id and updated.member_id is None


def test_bytetrack_suppresses_nested_person_detections_without_merging_neighbors():
    tracker = ByteTrackMultiCameraTracker()
    whole = detection(left=.1)
    fragment = Detection(3, "Person", .8, (.14, .12, .26, .42), [1., 0., 0.])
    neighbor = detection(left=.31)
    tracks = tracker.update("CAM_04", [fragment, whole, neighbor], timestamp_sec=0)
    assert {t.bbox_xyxy for t in tracks} == {whole.bbox_xyxy, neighbor.bbox_xyxy}


def test_top_three_crops_are_bounded_and_sface_runs_one_batch(monkeypatch):
    service, calls = configured_service(monkeypatch)
    track, frame = person(), np.zeros((200, 200, 3), np.uint8)
    for time in (0, .1, .5, 1):
        service.identify_tracks(frame, [track], {"MEM-A": [1., 0., 0.]}, time)
    assert len(track.face_candidates) == 3 and calls == []
    service.identify_tracks(frame, [track], {"MEM-A": [1., 0., 0.]}, 1.5)
    assert calls == [.5, 1, 1.5]  # The better fourth crop replaces the worst retained crop.
    assert track.member_id == "MEM-A" and track.face_batch_count == 1
    assert track.face_candidates == [] and track.face_sample_count == 3
    for time in (2, 2.5, 3):
        service.identify_tracks(frame, [track], {"MEM-A": [1., 0., 0.]}, time)
    assert len(calls) == 3 and track.member_id == "MEM-A"


def test_partial_track_does_not_supply_face_samples(monkeypatch):
    service, _ = configured_service(monkeypatch)
    track, frame = person(), np.zeros((200, 200, 3), np.uint8)
    templates = {"MEM-A": [1., 0., 0.]}
    service.identify_tracks(frame, [track], templates, 0)
    track.partial_observation = True
    service.identify_tracks(frame, [track], templates, .6)
    assert [item.timestamp for item in track.face_candidates] == [0]
    track.partial_observation = False
    service.identify_tracks(frame, [track], templates, .8)
    assert {item.timestamp for item in track.face_candidates} == {0, .8}


@pytest.mark.parametrize("vectors,templates", [
    ([[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]], {"MEM-A": [1., 0., 0.], "MEM-B": [0., 1., 0.]}),
    ([[.59, .8074, 0.]] * 3, {"MEM-A": [1., 0., 0.]}),
    ([[1., 0., 0.]] * 3, {"MEM-A": [1., 0., 0.], "MEM-B": [.999, .04, 0.]}),
])
def test_every_crop_must_agree_and_exceed_threshold_and_margin(monkeypatch, vectors, templates):
    service, calls = configured_service(monkeypatch, vectors)
    track = person()
    for time in (0, .5, 1, 1.5):
        service.identify_tracks(np.zeros((200, 200, 3), np.uint8), [track], templates, time)
    assert track.member_id is None and track.verification_state == "UNKNOWN"
    assert len(calls) == 3 and track.face_batch_done


def test_duplicate_or_paused_frame_times_cannot_fill_face_collection(monkeypatch):
    service, calls = configured_service(monkeypatch)
    track = person()
    for time in (0, 0, 0, .1, .2, .3):
        service.identify_tracks(np.zeros((200, 200, 3), np.uint8), [track], {"MEM-A": [1., 0., 0.]}, time)
    assert len(track.face_candidates) == 1 and calls == []


def test_reported_scores_keep_a_real_pair_and_the_weakest_qualifying_margin(monkeypatch):
    service, _ = configured_service(monkeypatch, [[1., 0., 0.], [0., .7, np.sqrt(.51)], [1., 0., 0.]])
    track = person()
    templates = {"MEM-A": [[1., 0., 0.], [0., 1., 0.]], "MEM-B": [.8, .6, 0.]}
    for time in (0, .5, 1, 1.5):
        service.identify_tracks(np.zeros((200, 200, 3), np.uint8), [track], templates, time)
    assert track.member_id == "MEM-A"
    assert track.match_score - track.second_best_score == pytest.approx(.2)


def test_enrollment_change_cannot_mix_old_and_new_face_candidates(monkeypatch):
    service, calls = configured_service(monkeypatch)
    track, frame = person(), np.zeros((200, 200, 3), np.uint8)
    service.identify_tracks(frame, [track], {"MEM-A": [1., 0., 0.]}, 0)
    service.identify_tracks(frame, [track], {"MEM-A": [0., 1., 0.]}, .5)
    assert len(track.face_candidates) == 1 and track.face_candidates[0].timestamp == .5
    assert calls == [] and track.member_id is None


def test_small_faces_never_reach_alignment_or_sface(monkeypatch):
    service = TrackIdentityService()
    detector = SimpleNamespace(setInputSize=lambda size: None,
                               detect=lambda frame: (None, np.array([[0, 0, 39, 50, *([10]*10), .99]])))
    service._detector = detector
    service._recognizer = object()
    found, reason = service._candidate(np.zeros((160, 160, 3), np.uint8), 0)
    assert found is None and reason == "FACE_TOO_SMALL"


def event():
    return SimpleNamespace(id="EVT-TEST", camera_id="CAM_01", event_metadata={},
                           offender_member_id=None, restorer_member_id=None,
                           attributed_member_id=None, attributed_member_name="Unattributed",
                           attributed_member_number=None, attribution_status="INCONCLUSIVE",
                           attribution_margin=0, points_delta=0)


def transition(track):
    return SimpleNamespace(action_ambiguous=False, occluded=False, creator_track=track,
                           restorer_track=None, event_trigger="NON_COMPLIANT")


def test_deferred_identity_links_body_event_without_enabling_points():
    resolver, track, evt = DeferredIdentityResolver("run-one"), person(), event()
    resolver.register(evt, transition(track))
    assert evt.event_metadata["local_track_id"] == "CAM_01_T_1"
    assert evt.attributed_member_id is None
    track.member_id, track.verification_state = "MEM-A", "VERIFIED"
    track.match_score, track.second_best_score = .85, .2
    members = {"MEM-A": {"full_name": "QA Member", "member_number": "#QA"}}
    assert resolver.resolve([track], members, 4) == [evt.id]
    assert evt.attributed_member_id == "MEM-A" and evt.offender_member_id == "MEM-A"
    assert evt.event_metadata["identification_status"] == "VERIFIED"
    assert evt.points_delta == 0 and evt.attribution_status == "INCONCLUSIVE"


def test_ambiguous_body_segment_and_camera_cannot_rewrite_earlier_events():
    resolver, track, evt = DeferredIdentityResolver("run-one"), person(), event()
    resolver.register(evt, transition(track))
    track.reset_identity_segment()
    track.member_id, track.verification_state = "MEM-A", "VERIFIED"
    assert resolver.resolve([track], {"MEM-A": {}}, 4) == []
    other_camera = person(camera="CAM_02")
    other_camera.member_id, other_camera.verification_state = "MEM-A", "VERIFIED"
    assert resolver.resolve([other_camera], {"MEM-A": {}}, 5) == []
    resolver.finish()
    assert evt.attributed_member_id is None and evt.event_metadata["identification_status"] == "UNKNOWN"


def test_ambiguous_equipment_action_stays_unattributed():
    resolver, track, evt = DeferredIdentityResolver("run-one"), person(), event()
    action = transition(track)
    action.action_ambiguous = True
    resolver.register(evt, action)
    track.member_id, track.verification_state = "MEM-A", "VERIFIED"
    resolver.resolve([track], {"MEM-A": {}}, 4)
    assert evt.attributed_member_id is None and evt.event_metadata["body_tracks"] == {}


def test_deferred_identity_and_body_link_persist_across_database_sessions():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.db.database import Base
    from app.db.models import ComplianceEvent
    from app.db.seed import seed_initial_data
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        seed_initial_data(db)
        evt = ComplianceEvent(id="EVT-DEFERRED-QA", camera_id="CAM_01", station_id="STA_01",
                              station_name="Rack", event_type="State Transition", outcome_category="INCONCLUSIVE",
                              status_badge="Inconclusive", attribution_status="INCONCLUSIVE", points_delta=0)
        resolver, track = DeferredIdentityResolver("recording-one"), person()
        resolver.register(evt, transition(track))
        db.add(evt)
        db.commit()
        track.member_id, track.verification_state, track.match_score = "MEM-1084", "VERIFIED", .9
        resolver.resolve([track], {"MEM-1084": {"full_name": "Alex", "member_number": "#1084"}}, 8)
        db.commit()
    with Session(engine) as db:
        saved = db.get(ComplianceEvent, "EVT-DEFERRED-QA")
        assert saved.attributed_member_id == "MEM-1084"
        assert saved.event_metadata["local_track_id"] == "CAM_01_T_1"
        assert saved.event_metadata["identity_resolved_at_sec"] == 8
        assert saved.points_delta == 0 and saved.attribution_status == "INCONCLUSIVE"
    engine.dispose()
