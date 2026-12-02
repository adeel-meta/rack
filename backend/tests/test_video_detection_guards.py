import time

import numpy as np
import torch

from app.cv.detector import AllRackDetector, CLASS_NAMES, Detection, _unletterbox_box
from app.cv.tracker import MultiCameraTracker, miss_limit_for_stride
from app.cv.video_pipeline import OfflineVideoTestPipeline, OverlappedDetection, frame_stride_for_fps, playback_timing


def test_analysis_stride_follows_requested_sample_rate():
    assert frame_stride_for_fps(28.58, 1.0) == 29
    assert frame_stride_for_fps(28.58, 0.5) == 57
    assert frame_stride_for_fps(28.58, 4.0) == 7
    assert frame_stride_for_fps(28.58, 30.0) == 1


def test_overlapped_detection_keeps_publishing_while_the_model_runs():
    def slow_detect(*_args):
        time.sleep(0.3)
        return []

    overlap = OverlappedDetection(slow_detect)
    try:
        started = time.perf_counter()
        overlap.submit(None, meta={"frame_index": 0})
        published = 0
        while time.perf_counter() - started < 0.2:
            assert overlap.poll() is None
            published += 1
            time.sleep(0.02)
        assert published >= 4
        assert overlap.running()
        assert overlap.finish()[0] == []
    finally:
        overlap.close()


def test_playback_timing_preserves_variable_rate_video_duration():
    duration, scale = playback_timing(798, 28.58, 28.467)
    assert round(duration, 2) == 28.50
    assert scale > 1.0
    assert round((798 / 28.58) * scale, 2) == round(duration, 2)


def test_oversized_equipment_boxes_are_rejected_and_camera_three_has_no_invented_boxes():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector.class_names = CLASS_NAMES
    detector.conf_threshold = 0.43
    detector._yolo_model = object()
    detector._cctv_dumbbell_model = None
    detector._run_raw_torch_yolo = lambda model, frame, conf_thresh: [
        (0, 0.99, (0.0, 0.0, 1.0, 1.0)),
        (2, 0.91, (0.0, 0.0, 0.98, 0.98)),
        (1, 0.88, (0.2, 0.2, 0.3, 0.3)),
    ]

    frame = np.zeros((200, 320, 3), dtype=np.uint8)
    detections = detector.detect_frame(frame_rgb=frame, camera_id="CAM_03")
    assert [d.class_name for d in detections] == ["Dumbbell"]

    detector._run_raw_torch_yolo = lambda model, frame, conf_thresh: []
    assert detector.detect_frame(frame_rgb=frame, camera_id="CAM_03") == []


def test_uncalibrated_video_has_no_rack_overlay():
    frame = np.zeros((200, 320, 3), dtype=np.uint8)
    kwargs = dict(
        frame_bgr=frame,
        camera_id="CAM_01",
        station_name="Rack",
        timestamp_sec=1.0,
        current_state="COMPLIANT",
        tracks=[],
        members_by_id={},
    )
    uncalibrated = OfflineVideoTestPipeline._draw_annotated_frame(
        **kwargs, polygon_zones={}
    )
    assert tuple(uncalibrated[100, 160]) == (0, 0, 0)

    calibrated = OfflineVideoTestPipeline._draw_annotated_frame(
        **kwargs,
        polygon_zones={
            "calibrated": True,
            "rack_home_polygon": [[0.2, 0.3], [0.8, 0.3], [0.8, 0.8], [0.2, 0.8]],
        },
    )
    assert any(calibrated[100, 160])


def test_cam01_roi_is_cropped_and_mirror_reflections_are_dropped():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector.class_names = CLASS_NAMES
    detector.conf_threshold = 0.43
    detector._yolo_model = object()
    detector._cctv_dumbbell_model = None
    seen = {}

    def fake_yolo(model, frame, conf_thresh):
        seen["shape"] = frame.shape
        return [
            (3, 0.95, (0.02, 0.02, 0.12, 0.16)),
            (3, 0.93, (0.40, 0.45, 0.55, 0.80)),
        ]

    detector._run_raw_torch_yolo = fake_yolo
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    detections = detector.detect_frame(frame_rgb=frame, camera_id="CAM_01")

    assert seen["shape"][0] < frame.shape[0]
    assert [d.class_name for d in detections] == ["Person"]
    assert detections[0].bbox_xyxy[0] > 0.25


def test_predict_keeps_the_track_id_and_moves_the_box():
    tracker = MultiCameraTracker(max_missed_frames=miss_limit_for_stride(3))
    first = tracker.update("CAM_01", [Detection(3, "Person", 0.9, (0.10, 0.20, 0.30, 0.70))])[0]
    second = tracker.update("CAM_01", [Detection(3, "Person", 0.9, (0.16, 0.20, 0.36, 0.70))])[0]
    before = second.bbox_xyxy
    coasted = tracker.predict("CAM_01")

    assert second.track_id == first.track_id
    assert coasted[0].track_id == first.track_id
    assert coasted[0].missed_frames == 0
    assert coasted[0].bbox_xyxy[0] > before[0]
    assert tracker.visible("CAM_01")[0].track_id == first.track_id


def test_letterbox_coordinates_restore_wide_frame_geometry():
    box = _unletterbox_box((0.25, 0.359375, 0.5, 0.640625), (180, 320, 3), 2.0, 0, 140)
    assert box == (0.25, 0.25, 0.5, 0.75)


def test_weak_or_oversized_person_boxes_are_not_people():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector.class_names = CLASS_NAMES
    detector.conf_threshold = 0.45
    detector._yolo_model = object()
    detector._cctv_dumbbell_model = None
    detector._run_raw_torch_yolo = lambda model, frame, conf_thresh: [
        (3, 0.20, (0.2, 0.2, 0.4, 0.8)),
        (3, 0.99, (0.0, 0.0, 1.0, 1.0)),
        (3, 0.86, (0.3, 0.2, 0.5, 0.8)),
    ]
    frame = np.zeros((200, 320, 3), dtype=np.uint8)
    found = detector.detect_frame(frame, prev_frame_rgb=frame, camera_id="CAM_03")
    assert len(found) == 1
    assert found[0].bbox_xyxy == (0.3, 0.2, 0.5, 0.8)


def test_person_track_ids_do_not_depend_on_detection_order():
    tracker = MultiCameraTracker()
    left = Detection(3, "Person", 0.9, (0.1, 0.2, 0.3, 0.8))
    right = Detection(3, "Person", 0.9, (0.3, 0.2, 0.5, 0.8))
    first = tracker.update("CAM_01", [left, right])
    next_tracks = tracker.update("CAM_01", [right, left])
    assert next_tracks[0].track_id == first[1].track_id
    assert next_tracks[1].track_id == first[0].track_id


def test_motion_fallback_keeps_two_separate_people():
    detector = AllRackDetector.__new__(AllRackDetector)
    previous = np.zeros((200, 320, 3), dtype=np.uint8)
    current = previous.copy()
    current[60:140, 60:85] = 255
    current[60:140, 110:135] = 255

    persons = detector._detect_motion_persons(current, previous)

    assert len(persons) == 2
    assert all(person.bbox_xyxy[2] - person.bbox_xyxy[0] < 0.12 for person in persons)
    assert detector._detect_motion_persons(current, current) == []


def test_still_person_uses_specialist_without_motion():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector.class_names = CLASS_NAMES
    detector.conf_threshold = 0.45
    detector.person_conf_threshold = 0.25
    detector._yolo_model = None
    detector._person_model = object()
    detector._cctv_dumbbell_model = None
    detector._run_raw_torch_yolo = lambda model, frame, conf_thresh: [
        (0, 0.30, (0.40, 0.40, 0.48, 0.72)),
    ]
    detector._detect_motion_persons = lambda frame, previous: (_ for _ in ()).throw(
        AssertionError("motion should not run")
    )
    frame = np.zeros((200, 320, 3), dtype=np.uint8)

    found = detector.detect_frame(frame, prev_frame_rgb=frame, camera_id="CAM_01")

    assert len(found) == 1
    assert found[0].class_id == 3
    assert found[0].confidence == 0.30


def test_empty_person_specialist_allows_two_person_motion_fallback():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector.class_names = CLASS_NAMES
    detector.conf_threshold = 0.45
    detector.person_conf_threshold = 0.25
    detector._yolo_model = None
    detector._person_model = object()
    detector._cctv_dumbbell_model = None
    detector._run_raw_torch_yolo = lambda model, frame, conf_thresh: []
    previous = np.zeros((200, 320, 3), dtype=np.uint8)
    current = previous.copy()
    current[60:140, 60:85] = 255
    current[60:140, 110:135] = 255

    found = detector.detect_frame(current, prev_frame_rgb=previous, camera_id="CAM_02")

    assert len(found) == 2
    assert all(person.class_name == "Person" for person in found)


def test_specialist_mirror_and_oversized_boxes_are_dropped():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector.class_names = CLASS_NAMES
    detector.conf_threshold = 0.45
    detector.person_conf_threshold = 0.25
    detector._yolo_model = None
    detector._person_model = object()
    detector._cctv_dumbbell_model = None
    detector._run_raw_torch_yolo = lambda model, frame, conf_thresh: [
        (0, 0.95, (0.02, 0.0, 0.12, 0.20)),
        (0, 0.99, (0.0, 0.0, 1.0, 1.0)),
        (0, 0.30, (0.40, 0.45, 0.48, 0.72)),
    ]
    frame = np.zeros((200, 320, 3), dtype=np.uint8)

    found = detector.detect_frame(frame, prev_frame_rgb=frame, camera_id="CAM_01")

    assert len(found) == 1
    assert found[0].confidence == 0.30


def test_overlapping_gym_and_specialist_people_keep_higher_confidence():
    detector = AllRackDetector.__new__(AllRackDetector)
    detector.class_names = CLASS_NAMES
    detector.conf_threshold = 0.45
    detector.person_conf_threshold = 0.25
    detector._yolo_model = object()
    detector._person_model = object()
    detector._cctv_dumbbell_model = None
    detector._run_raw_torch_yolo = lambda model, frame, conf_thresh: [
        (3, 0.60, (0.4, 0.4, 0.5, 0.7))
    ] if model is detector._yolo_model else [(0, 0.80, (0.4, 0.4, 0.5, 0.7))]
    frame = np.zeros((200, 320, 3), dtype=np.uint8)

    found = detector.detect_frame(frame, prev_frame_rgb=frame, camera_id="CAM_01")

    assert len(found) == 1
    assert found[0].confidence == 0.80


def test_coco_person_class_uses_person_nms_for_overlapping_people():
    class FakeModel(torch.nn.Module):
        def forward(self, tensor):
            prediction = torch.zeros((1, 84, 2))
            prediction[0, :4, 0] = torch.tensor([240, 300, 128, 300])
            prediction[0, :4, 1] = torch.tensor([285, 300, 128, 300])
            prediction[0, 4, :] = torch.tensor([.9, .8])
            return prediction
    detector = AllRackDetector.__new__(AllRackDetector)
    detector._yolo_model = None
    detector._person_model = FakeModel()
    found = detector._run_raw_torch_yolo(detector._person_model, np.zeros((640,640,3), dtype=np.uint8))
    assert len(found) == 2
