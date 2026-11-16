import numpy as np
import pytest

from app.cv.detector import Detection, resolve_frame_regions
from app.cv.tracker import MultiCameraTracker


def test_boxes_follow_pixels_when_a_person_moves_stops_and_reverses():
    tracker = MultiCameraTracker(max_age_sec=4)
    texture = np.random.default_rng(10).integers(40, 255, (100,40,3), dtype=np.uint8)
    def frame(x):
        image = np.zeros((240,320,3), dtype=np.uint8)
        image[60:160,x:x+40] = texture
        return image
    initial = frame(50)
    tracker.advance_frame("CAM_01", initial, 0)
    first = tracker.update("CAM_01", [Detection(3,"Person",.9,(50/320,60/240,90/320,160/240))], timestamp_sec=0)[0]
    tracker.correct_frame("CAM_01", initial)
    positions = [54,58,62,66,66,66,62,58]
    for i,x in enumerate(positions,1):
        image = frame(x)
        tracks = tracker.advance_frame("CAM_01", image, i/25)
        assert len(tracks) == 1
        assert tracks[0].track_id == first.track_id
        assert tracks[0].bbox_xyxy[0]*320 == pytest.approx(x, abs=1.5)
        if i == 4:
            tracker.update("CAM_01", [Detection(3,"Person",.9,(x/320,60/240,(x+40)/320,160/240))], timestamp_sec=i/25)
            tracker.correct_frame("CAM_01", image)


def test_texture_loss_hides_box_instead_of_drifting_across_background():
    tracker = MultiCameraTracker(max_age_sec=4)
    frame = np.zeros((240,320,3), dtype=np.uint8)
    frame[60:160,50:90] = np.random.default_rng(2).integers(40,255,(100,40,3),dtype=np.uint8)
    tracker.advance_frame("CAM_01", frame, 0)
    tracker.update("CAM_01", [Detection(3,"Person",.9,(50/320,60/240,90/320,160/240))], timestamp_sec=0)
    tracker.correct_frame("CAM_01", frame)
    assert tracker.advance_frame("CAM_01", np.zeros_like(frame), .04) == []
    assert len(tracker.active_tracks["CAM_01"]) == 1


def test_small_person_cannot_steal_a_distant_person_id():
    tracker = MultiCameraTracker(max_age_sec=4)
    group = Detection(3,"Person",.6,(.201,.455,.239,.605))
    first = tracker.update("CAM_01", [group], timestamp_sec=3)[0]
    far_left = Detection(3,"Person",.6,(.050,.573,.070,.696))
    other = tracker.update("CAM_01", [far_left], timestamp_sec=4)[0]
    assert other.track_id != first.track_id
    assert tracker.update("CAM_01", [group], timestamp_sec=5)[0].track_id == first.track_id


def test_empty_ignore_zones_explicitly_disable_camera_mirror_mask():
    _, ignore = resolve_frame_regions("CAM_01", {"ignore_zones": []})
    assert ignore == []
