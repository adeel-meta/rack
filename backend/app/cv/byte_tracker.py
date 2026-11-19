"""Ultralytics ByteTrack adapter. Member identity never crosses camera/run boundaries."""
from types import SimpleNamespace
import uuid

import numpy as np

from app.config import settings
from app.cv.tracker import MultiCameraTracker, TrackedObject, _shift_box, cosine_similarity
from app.cv.zones import bbox_iou

PARTIAL_BODY_MAX_AGE_SEC = 1.0


def _box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _contained_fraction(box, reference):
    area = _box_area(box)
    if area == 0:
        return 0.0
    overlap = (max(box[0], reference[0]), max(box[1], reference[1]),
               min(box[2], reference[2]), min(box[3], reference[3]))
    return _box_area(overlap) / area


def _fragment_similarity(track, detection, reference):
    whole, fragment = track.appearance_hist, detection.appearance_hist
    if len(whole) == len(fragment) == 96:
        # The detector describes the upper and lower halves separately. Compare
        # a cropped torso or legs to the corresponding part of the old box.
        mid_y = (reference[1] + reference[3]) / 2
        if detection.bbox_xyxy[3] <= mid_y or detection.bbox_xyxy[1] >= mid_y:
            visible = [a + b for a, b in zip(fragment[:48], fragment[48:])]
            section = whole[:48] if detection.bbox_xyxy[3] <= mid_y else whole[48:]
            return cosine_similarity(section, visible)
    return cosine_similarity(whole, fragment)


def _person_fragments(people, previous, now):
    """Find recent, unique continuations whose boxes are substantially cropped."""
    references = {}
    for track_id, track in previous.items():
        elapsed = now - track.observed_time
        if track.observed_box is not None and 0 < elapsed <= PARTIAL_BODY_MAX_AGE_SEC:
            vx, vy = track.velocity_xy
            references[track_id] = _shift_box(track.observed_box, (vx * elapsed, vy * elapsed))

    fragments = {}
    eligible = [d for d in people if d.confidence > settings.person_tracking_conf_threshold]
    for detection in eligible:
        box = detection.bbox_xyxy
        near = [(track_id, reference, _contained_fraction(box, reference))
                for track_id, reference in references.items()]
        near = [(track_id, reference, fraction) for track_id, reference, fraction in near if fraction >= .55]
        if len(near) != 1:
            continue
        track_id, reference, fraction = near[0]
        track = previous[track_id]
        reference_area = _box_area(reference)
        if not track.confirmed or fraction < .78 or not .12 * reference_area <= _box_area(box) <= .65 * reference_area:
            continue
        if any(other is not detection and (
            bbox_iou(other.bbox_xyxy, reference) >= .30
            or _contained_fraction(other.bbox_xyxy, reference) >= .55
        ) for other in eligible):
            continue
        if _fragment_similarity(track, detection, reference) >= .80:
            fragments[track_id] = detection
    return fragments


class _Boxes:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float32).reshape(-1, 6)

    @property
    def conf(self):
        return self.data[:, 4]

    @property
    def cls(self):
        return self.data[:, 5]

    @property
    def xywh(self):
        boxes = self.data[:, :4].copy()
        boxes[:, 2:] -= boxes[:, :2]
        boxes[:, :2] += boxes[:, 2:] / 2
        return boxes

    def __getitem__(self, index):
        return _Boxes(self.data[index])

    def __len__(self):
        return len(self.data)


class ByteTrackMultiCameraTracker(MultiCameraTracker):
    def __init__(self, max_age_sec=None, tracking_fps=5.0, *, fuse_score=True,
                 new_track_threshold=None, **kwargs):
        super().__init__(max_age_sec=max_age_sec or settings.person_track_buffer_sec, **kwargs)
        self.run_id = uuid.uuid4().hex
        self.tracking_fps = tracking_fps
        self.fuse_score = fuse_score
        self.new_track_threshold = (settings.person_conf_threshold if new_track_threshold is None
                                    else new_track_threshold)
        self._byte = {}
        self._aspect_ratios = {}
        self._equipment = MultiCameraTracker(max_age_sec=self.max_age_sec)
        self._retired = {}

    def predict(self, camera_id, timestamp_sec=None):
        before = list(self.active_tracks.get(camera_id, []))
        visible = super().predict(camera_id, timestamp_sec)
        remaining = {id(track) for track in self.active_tracks.get(camera_id, [])}
        self._retired.setdefault(camera_id, []).extend(track for track in before
                                                      if track.class_name == "Person" and id(track) not in remaining)
        return visible

    def drain_retired(self, camera_id):
        return self._retired.pop(camera_id, [])

    def _camera_tracker(self, camera_id):
        if camera_id not in self._byte:
            # The detector already prepares optional Ultralytics imports on this runtime.
            from app.cv.detector import _prepare_ultralytics_imports
            _prepare_ultralytics_imports()
            from app.cv.source_byte_tracker import SourceTimeByteTracker
            args = SimpleNamespace(track_high_thresh=settings.person_conf_threshold,
                                   track_low_thresh=settings.person_tracking_conf_threshold,
                                   new_track_thresh=self.new_track_threshold,
                                   track_buffer=0,  # The adapter expires tracks by source time.
                                   match_thresh=0.8, fuse_score=self.fuse_score)
            self._byte[camera_id] = SourceTimeByteTracker(args, self.tracking_fps)
        return self._byte[camera_id]

    def update(self, camera_id, detections, checked_in_roster=None, timestamp_sec=None, *, frame_size=None):
        from app.cv.detector import _duplicate_person_box

        interval = 1 / self.tracking_fps
        now = self._clock.get(camera_id, -interval) + interval if timestamp_sec is None else timestamp_sec
        self.predict(camera_id, now)
        previous = {t.track_id: t for t in self.active_tracks.get(camera_id, []) if t.class_name == "Person"}
        native = self._camera_tracker(camera_id)
        old_aspect = self._aspect_ratios.get(camera_id, 1.0)
        aspect = old_aspect if frame_size is None else frame_size[0] / frame_size[1]
        if abs(aspect - old_aspect) > 1e-6:
            # A different aspect ratio can indicate a crop or a camera rotation.
            # Retire person identities but keep the native ID counter for this run.
            self._retired.setdefault(camera_id, []).extend(previous.values())
            previous.clear()
        self._aspect_ratios[camera_id] = aspect
        for pool in (native.tracked_stracks, native.lost_stracks):
            pool[:] = [t for t in pool if t.track_id in previous]
        candidates = (d for d in detections if d.class_name == "Person" and d.source != "MOTION")
        people = []
        for candidate in sorted(candidates, key=lambda detection: detection.confidence, reverse=True):
            if not any(_duplicate_person_box(candidate.bbox_xyxy, kept.bbox_xyxy) for kept in people):
                people.append(candidate)
        fragments = _person_fragments(people, previous, now)
        fragment_objects = {id(detection) for detection in fragments.values()}
        people = [detection for detection in people if id(detection) not in fragment_objects]
        scale = np.array([aspect, 1, aspect, 1]) * 1000
        boxes = _Boxes([[*(np.array(d.bbox_xyxy) * scale), d.confidence, 3] for d in people])
        found = native.update_at(boxes, now)
        output = []
        matched = set()
        for row in found:
            native_id, index = int(row[4]), int(row[-1])
            detection = people[index]
            track = previous.get(native_id)
            if track is None:
                track = TrackedObject(native_id, 3, "Person", detection.bbox_xyxy,
                                      detection.confidence, camera_id)
            else:
                overlap = bbox_iou(track.observed_box or track.bbox_xyxy, detection.bbox_xyxy)
                appearance = cosine_similarity(track.appearance_hist, detection.appearance_hist)
                competing = [bbox_iou(other.observed_box or other.bbox_xyxy, detection.bbox_xyxy)
                             for other in previous.values() if other.track_id != native_id]
                ambiguous = any(score > .1 and abs(overlap - score) < .08 for score in competing)
                elapsed = now - track.observed_time
                interrupted = track.missed_frames or elapsed > 2 * interval + 1e-6
                if ambiguous or (interrupted and (overlap < .25 or appearance < .80)):
                    track.reset_identity_segment()
                observed = track.observed_box or track.bbox_xyxy
                old = ((observed[0] + observed[2]) / 2, (observed[1] + observed[3]) / 2)
                if elapsed > 0:
                    track.velocity_xy = ((detection.center[0] - old[0]) / elapsed,
                                         (detection.center[1] - old[1]) / elapsed)
                track.hits += 1
            track.bbox_xyxy = detection.bbox_xyxy
            track.observed_box = detection.bbox_xyxy
            track.observed_time = now
            track.appearance_hist = detection.appearance_hist
            track.confidence = detection.confidence
            track.detection_source = detection.source
            track.partial_observation = False
            track.confirmed = True
            track.image_valid = True
            track.missed_frames = track.coast_frames = 0
            output.append(track)
            matched.add(native_id)
        for native_id in native.observe_fragments({key: det.confidence for key, det in fragments.items()}):
            track, detection = previous[native_id], fragments[native_id]
            track.bbox_xyxy = detection.bbox_xyxy
            track.confidence = detection.confidence
            track.detection_source = detection.source
            track.partial_observation = True
            track.image_valid = True
            track.missed_frames = track.coast_frames = 0
            output.append(track)
            matched.add(native_id)
        # Retain invisible, lost tracks for ByteTrack's second-stage recovery.
        native_ids = {t.track_id for t in native.tracked_stracks + native.lost_stracks}
        for item in native.tracked_stracks:
            if item.track_id not in previous and item.track_id not in matched:
                detection = people[int(item.idx)]
                output.append(TrackedObject(item.track_id, 3, "Person", detection.bbox_xyxy,
                                            detection.confidence, camera_id, confirmed=False,
                                            observed_box=detection.bbox_xyxy, observed_time=now,
                                            appearance_hist=detection.appearance_hist))
        for native_id, track in previous.items():
            if native_id not in matched and native_id in native_ids:
                track.missed_frames += 1
                output.append(track)
        equipment = self._equipment.update(camera_id, [d for d in detections if d.class_name != "Person"],
                                           timestamp_sec=now)
        for track in equipment:
            if track.track_id < 1_000_000:
                track.track_id += 1_000_000
        output.extend(self._equipment.active_tracks.get(camera_id, []))
        retained = {id(track) for track in output}
        self._retired.setdefault(camera_id, []).extend(track for track in previous.values()
                                                      if id(track) not in retained)
        self.active_tracks[camera_id] = output
        return self.visible(camera_id)
