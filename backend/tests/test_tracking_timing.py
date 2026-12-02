import pytest

from app.cv.detector import Detection, _duplicate_person_box
from app.cv.tracker import MultiCameraTracker


def person(x):
    return Detection(3, "Person", 0.9, (x, 0.2, x + 0.08, 0.6))


def test_walking_prediction_uses_observations_and_source_seconds():
    tracker = MultiCameraTracker(max_age_sec=3.0)
    first = tracker.update("CAM_01", [person(0.10)], timestamp_sec=0.0)[0]
    tracker.update("CAM_01", [person(0.16)], timestamp_sec=1.0)
    for frame in range(31, 60):
        predicted = tracker.predict("CAM_01", timestamp_sec=frame / 30)[0]
        assert predicted.bbox_xyxy[0] == pytest.approx(0.10 + 0.06 * frame / 30)
    third = tracker.update("CAM_01", [person(0.22)], timestamp_sec=2.0)[0]
    assert third.track_id == first.track_id
    assert third.velocity_xy[0] == pytest.approx(0.06)
    assert tracker.predict("CAM_01", timestamp_sec=3.0)[0].bbox_xyxy[0] == pytest.approx(0.28)


def test_unmatched_tracks_are_hidden_but_recover_the_same_id():
    tracker = MultiCameraTracker(max_age_sec=3.0)
    first = tracker.update("CAM_01", [person(0.1)], timestamp_sec=0.0)[0]
    tracker.update("CAM_01", [], timestamp_sec=1.0)
    assert tracker.visible("CAM_01") == []
    assert len(tracker.active_tracks["CAM_01"]) == 1
    recovered = tracker.update("CAM_01", [person(0.11)], timestamp_sec=2.0)[0]
    assert recovered.track_id == first.track_id
    assert tracker.predict("CAM_01", timestamp_sec=5.01) == []
    assert tracker.active_tracks["CAM_01"] == []


def test_failed_matches_do_not_draw_old_ids_as_extra_people():
    tracker = MultiCameraTracker(max_missed_frames=3)
    for x in (0.05, 0.30, 0.55, 0.80):
        tracker.update("CAM_01", [person(x)])
        assert len(tracker.visible("CAM_01")) == 1


def test_nested_torso_is_duplicate_but_adjacent_person_is_separate():
    whole = (0.229, 0.502, 0.333, 0.782)
    torso = (0.247, 0.506, 0.298, 0.670)
    neighbor = (0.182, 0.542, 0.249, 0.684)
    assert _duplicate_person_box(whole, torso)
    assert not _duplicate_person_box(whole, neighbor)
    assert _duplicate_person_box((.207,.527,.320,.816), (.251,.529,.322,.818))


def test_weak_observation_refreshes_existing_id_without_creating_noise():
    tracker = MultiCameraTracker(max_age_sec=4)
    first = tracker.update("CAM_01", [person(.1)], timestamp_sec=0)[0]
    weak = Detection(3, "Person", .16, (.11,.2,.19,.6), tracking_only=True)
    noise = Detection(3, "Person", .14, (.7,.2,.78,.6), tracking_only=True)
    fresh = tracker.update("CAM_01", [weak, noise], timestamp_sec=1)
    assert [t.track_id for t in fresh] == [first.track_id]
    assert len(tracker.active_tracks["CAM_01"]) == 1


def test_occlusion_recovery_after_motion_stops_uses_last_observation():
    tracker = MultiCameraTracker(max_age_sec=4)
    first = tracker.update("CAM_01", [person(.1)], timestamp_sec=0)[0]
    tracker.update("CAM_01", [person(.2)], timestamp_sec=1)
    tracker.update("CAM_01", [], timestamp_sec=2)
    recovered = tracker.update("CAM_01", [person(.2)], timestamp_sec=3.5)[0]
    assert recovered.track_id == first.track_id


def test_motion_needs_confirmation_before_display_or_rules():
    tracker = MultiCameraTracker()
    motion = person(.2)
    motion.source = "MOTION"
    assert tracker.update("CAM_01", [motion]) == []
    assert len(tracker.update("CAM_01", [motion])) == 1
