from types import SimpleNamespace

import numpy as np
import pytest

from scripts.analyze_identity_recording import OptimizedPeopleDetector, inside_source_gap


def test_resampled_source_gaps_cannot_supply_face_confirmation_frames():
    gaps = [{"before_sec": 826.366, "after_sec": 827.4}]
    assert inside_source_gap(826.8, gaps, .2)
    assert inside_source_gap(827.4, gaps, .2)
    assert not inside_source_gap(826.0, gaps, .2)
    assert not inside_source_gap(827.8, gaps, .2)
    # The same check uses absolute source time after the second chunk's offset.
    assert inside_source_gap(2413.351 + 2015.5,
                             [{"before_sec": 4428.44, "after_sec": 4429.474}], .2)


def test_optimized_detector_retains_coco_argmax_weak_scores_and_letterbox_geometry():
    predictions = np.zeros((1, 84, 4), dtype=np.float32)
    predictions[0, :4, :] = np.array([[320, 320, 128, 256], [120, 320, 64, 128],
                                      [480, 320, 64, 128], [100, 100, 64, 64]]).T
    predictions[0, 4, :] = [.9, .2, .18, .1]
    predictions[0, 4+56, 1] = .8  # A chair with a weaker person score is not a person.
    detector = OptimizedPeopleDetector.__new__(OptimizedPeopleDetector)
    detector.runtime = "onnx"
    detector.session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="images")],
                                       run=lambda *args: [predictions])
    found = detector.detect(np.zeros((90, 160, 3), dtype=np.uint8))
    assert len(found) == 2
    high = next(p for p in found if not p.tracking_only)
    weak = next(p for p in found if p.tracking_only)
    assert high.bbox_xyxy == pytest.approx((.4, 52/360, .6, 308/360))
    assert high.confidence == .9 and weak.confidence == .18
    assert all(person.class_name == "Person" and len(person.appearance_hist) == 96 for person in found)
    masked = detector.detect(np.zeros((90, 160, 3), dtype=np.uint8),
                             ignore_zones=[[[.4, .1], [.6, .1], [.6, .9], [.4, .9]]])
    assert [person.bbox_xyxy for person in masked] == [weak.bbox_xyxy]
