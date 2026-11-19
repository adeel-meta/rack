import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.cv.detector import Detection
from app.cv.zones import bbox_iou, euclidean_distance

BYTETRACK_CONFIG = Path(__file__).resolve().parents[2] / "config" / "bytetrack.yaml"


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    camera_id: str
    appearance_hist: List[float] = field(default_factory=lambda: [0.34, 0.33, 0.33])
    member_id: Optional[str] = None
    reid_similarity: float = 0.0
    identity_source: Optional[str] = None
    match_score: float = 0.0
    second_best_score: float = 0.0
    verification_state: str = "UNKNOWN"
    pending_member_id: Optional[str] = None
    consistent_face_observations: int = 0
    enrollment_fingerprint: Optional[str] = None
    last_face_timestamp: Optional[float] = None
    age_frames: int = 1
    missed_frames: int = 0
    coast_frames: int = 0
    velocity_xy: Tuple[float, float] = (0.0, 0.0)
    last_seen_at: float = field(default_factory=time.monotonic)
    observed_box: Optional[Tuple[float, float, float, float]] = None
    observed_time: float = 0.0
    hits: int = 1
    detection_source: str = "MODEL"
    confirmed: bool = True
    image_valid: bool = True
    partial_observation: bool = False
    identity_epoch: int = 0
    face_candidates: list = field(default_factory=list, repr=False)
    face_last_probe: Optional[float] = None
    face_first_candidate: Optional[float] = None
    face_batch_done: bool = False
    face_batch_count: int = 0
    face_sample_count: int = 0
    face_feedback: str = "LOOKING_FOR_FACE"
    face_gallery_signature: Optional[str] = None

    def clear_identity(self):
        self.member_id = None
        self.pending_member_id = None
        self.verification_state = "UNKNOWN"
        self.identity_source = None
        self.match_score = 0.0
        self.second_best_score = 0.0
        self.consistent_face_observations = 0
        self.enrollment_fingerprint = None
        self.face_candidates.clear()
        self.face_first_candidate = None
        self.face_batch_done = False
        self.face_sample_count = 0
        self.face_feedback = "LOOKING_FOR_FACE"

    def reset_identity_segment(self):
        self.identity_epoch += 1
        self.clear_identity()
        self.face_last_probe = None
        self.last_face_timestamp = None

    @property
    def local_track_id(self) -> str:
        return f"{self.camera_id}_{'T' if self.class_name == 'Person' else 'E'}_{self.track_id}"

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 1e-9 or norm_b <= 1e-9:
        return 0.0
    return dot / (norm_a * norm_b)


def track_buffer_frames(default: int = 90) -> int:
    """Occlusion hold in video frames, from config/bytetrack.yaml."""
    if not BYTETRACK_CONFIG.exists():
        return default
    for line in BYTETRACK_CONFIG.read_text(encoding="utf-8").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if stripped.startswith("track_buffer:"):
            try:
                return max(1, int(stripped.split(":", 1)[1].strip()))
            except ValueError:
                return default
    return default


def miss_limit_for_stride(detect_stride: int, buffer_frames: Optional[int] = None) -> int:
    """Convert a video-frame track buffer into missed detection updates."""
    stride = max(1, detect_stride)
    return max(1, round((buffer_frames or track_buffer_frames()) / stride))


def _shift_box(
    box: Tuple[float, float, float, float],
    velocity: Tuple[float, float],
) -> Tuple[float, float, float, float]:
    vx, vy = velocity
    shifted = (box[0] + vx, box[1] + vy, box[2] + vx, box[3] + vy)
    if shifted[2] <= 0.0 or shifted[0] >= 1.0 or shifted[3] <= 0.0 or shifted[1] >= 1.0:
        return box
    return tuple(max(0.0, min(1.0, value)) for value in shifted)  # type: ignore[return-value]


class MultiCameraTracker:
    """
    Multi-object tracker with cross-camera appearance ReID
    for body continuity (SOW Sections 5.1 & 5.6). Member identity is resolved separately.
    """

    def __init__(self, max_missed_frames: int = 30, iou_match_threshold: float = 0.25,
                 max_age_sec: Optional[float] = None):
        self.max_missed_frames = max_missed_frames
        self.iou_match_threshold = iou_match_threshold
        self._next_track_id = 1
        self.active_tracks: Dict[str, List[TrackedObject]] = {}
        self.cross_camera_person_archive: List[TrackedObject] = []
        self.max_age_sec = max_age_sec
        self._clock: Dict[str, float] = {}
        self._motion = {}

    def visible(self, camera_id: str) -> List[TrackedObject]:
        """Draw current tracks; keep unmatched tracks internally for reassociation."""
        return [t for t in self.active_tracks.get(camera_id, [])
                if t.missed_frames == 0 and t.confirmed and t.image_valid]

    def advance_frame(self, camera_id, frame_bgr, timestamp_sec):
        from app.cv.motion import FrameMotionTracker
        if camera_id not in self._motion:
            self._motion[camera_id] = FrameMotionTracker()
        motion = self._motion[camera_id]
        boxes = motion.advance(frame_bgr, self.visible(camera_id))
        for track in self.active_tracks.get(camera_id, []):
            if track.class_name == "Person":
                track.image_valid = track.track_id in boxes
                if track.image_valid:
                    track.bbox_xyxy = boxes[track.track_id]
        return self.predict(camera_id, timestamp_sec)

    def correct_frame(self, camera_id, frame_bgr):
        if camera_id in self._motion:
            self._motion[camera_id].correct(frame_bgr, self.visible(camera_id))

    def predict(self, camera_id: str, timestamp_sec: Optional[float] = None) -> List[TrackedObject]:
        """Project from the last observation using source time, without velocity decay."""
        now = self._clock.get(camera_id, -1.0) + 1 if timestamp_sec is None else timestamp_sec
        self._clock[camera_id] = now
        if self.max_age_sec is not None:
            self.active_tracks[camera_id] = [t for t in self.active_tracks.get(camera_id, [])
                                             if now - t.observed_time <= self.max_age_sec]
        for track in self.active_tracks.get(camera_id, []):
            elapsed = max(0.0, now - track.observed_time)
            if camera_id not in self._motion or track.class_name != "Person":
                track.bbox_xyxy = _shift_box(
                    track.observed_box or track.bbox_xyxy,
                    (track.velocity_xy[0] * elapsed, track.velocity_xy[1] * elapsed),
                )
            track.coast_frames += 1
            track.age_frames += 1
        return self.visible(camera_id)

    def update(
        self,
        camera_id: str,
        detections: List[Detection],
        checked_in_roster: Optional[List[Dict]] = None,
        timestamp_sec: Optional[float] = None,
    ) -> List[TrackedObject]:
        now = self._clock.get(camera_id, -1.0) + 1 if timestamp_sec is None else timestamp_sec
        self.predict(camera_id, now)
        cam_tracks = self.active_tracks.get(camera_id, [])
        matched_track_indices = set()
        updated_tracks: List[TrackedObject] = []

        # Assign the strongest pairs first so detection order cannot steal a nearby ID.
        candidates = []
        for det_idx, det in enumerate(detections):
            det_area = (det.bbox_xyxy[2] - det.bbox_xyxy[0]) * (det.bbox_xyxy[3] - det.bbox_xyxy[1])
            for trk_idx, trk in enumerate(cam_tracks):
                if trk.class_id != det.class_id:
                    continue
                trk_area = (trk.bbox_xyxy[2] - trk.bbox_xyxy[0]) * (trk.bbox_xyxy[3] - trk.bbox_xyxy[1])
                if min(det_area, trk_area) <= 0 or max(det_area, trk_area) / min(det_area, trk_area) > 3.0:
                    continue
                iou = bbox_iou(trk.bbox_xyxy, det.bbox_xyxy)
                dist = euclidean_distance(trk.center, det.center)
                reference_center = trk.center
                app_sim = cosine_similarity(trk.appearance_hist, det.appearance_hist)
                if trk.missed_frames and trk.observed_box:
                    # After an occlusion a person may have stopped: compare the
                    # last observation as well as constant-velocity projection.
                    old = trk.observed_box
                    old_center = ((old[0]+old[2])/2, (old[1]+old[3])/2)
                    if app_sim >= 0.80:
                        iou = max(iou, bbox_iou(old, det.bbox_xyxy))
                        dist = min(dist, euclidean_distance(old_center, det.center))
                        if euclidean_distance(old_center, det.center) == dist:
                            reference_center = old_center
                if iou < self.iou_match_threshold and dist >= 0.22:
                    continue
                if det.class_name == "Person" and iou < .10:
                    width = max(.005, (trk.bbox_xyxy[2]-trk.bbox_xyxy[0]+det.bbox_xyxy[2]-det.bbox_xyxy[0])/2)
                    height = max(.01, (trk.bbox_xyxy[3]-trk.bbox_xyxy[1]+det.bbox_xyxy[3]-det.bbox_xyxy[1])/2)
                    relative = math.hypot((det.center[0]-reference_center[0])/width,
                                          (det.center[1]-reference_center[1])/height)
                    if relative > 1.5:
                        continue
                if (det.tracking_only or det.source == "MOTION") and (iou < 0.20 or app_sim < 0.70):
                    continue
                if trk.missed_frames and iou < 0.10 and app_sim < 0.80:
                    continue
                score = 0.55 * iou + 0.25 * max(0.0, 1.0 - dist / 0.22) + 0.20 * app_sim
                candidates.append((not det.tracking_only, score, det_idx, trk_idx))
        matches = {}
        for _, _, det_idx, trk_idx in sorted(candidates, reverse=True):
            if det_idx not in matches and trk_idx not in matched_track_indices:
                matches[det_idx] = trk_idx
                matched_track_indices.add(trk_idx)

        for det_idx, det in enumerate(detections):
            best_idx = matches.get(det_idx, -1)

            if best_idx >= 0:
                trk = cam_tracks[best_idx]
                if trk.class_name == "Person":
                    pair_score = next(score for _, score, di, ti in candidates
                                      if di == det_idx and ti == best_idx)
                    ambiguous = any(abs(score - pair_score) < 0.08
                                    for _, score, di, ti in candidates
                                    if (di == det_idx and ti != best_idx) or
                                       (ti == best_idx and di != det_idx))
                    uncertain_recovery = trk.missed_frames > 0 and (
                        bbox_iou(trk.bbox_xyxy, det.bbox_xyxy) < 0.25 or
                        cosine_similarity(trk.appearance_hist, det.appearance_hist) < 0.80)
                    if ambiguous or uncertain_recovery:
                        trk.reset_identity_segment()
                steps = now - trk.observed_time
                observed = trk.observed_box or trk.bbox_xyxy
                old_center = ((observed[0] + observed[2]) / 2, (observed[1] + observed[3]) / 2)
                if steps > 1e-6:
                    trk.velocity_xy = (
                        (det.center[0] - old_center[0]) / steps,
                        (det.center[1] - old_center[1]) / steps,
                    )
                trk.bbox_xyxy = det.bbox_xyxy
                trk.image_valid = True
                trk.hits += 1
                trk.confirmed = trk.confirmed or trk.hits >= 2 or (not det.tracking_only and det.source != "MOTION")
                trk.detection_source = det.source
                trk.observed_box = det.bbox_xyxy
                trk.observed_time = now
                trk.confidence = det.confidence
                trk.appearance_hist = det.appearance_hist
                trk.age_frames += 1
                trk.missed_frames = 0
                trk.coast_frames = 0
                trk.last_seen_at = time.monotonic()
                updated_tracks.append(trk)
            else:
                if det.tracking_only:
                    continue  # Weak evidence can refresh an ID, never invent one.
                # Check cross-camera handoff archive (e.g., CAM_01 <-> CAM_02)
                reid_track: Optional[TrackedObject] = None
                if det.class_name == "Person":
                    for archived in reversed(self.cross_camera_person_archive):
                        if (archived.camera_id == camera_id or
                                time.monotonic() - archived.last_seen_at > 30 or
                                (archived.missed_frames == 0 and
                                 archived in self.active_tracks.get(archived.camera_id, []))):
                            continue
                        sim = cosine_similarity(archived.appearance_hist, det.appearance_hist)
                        if sim >= 0.92:
                            reid_track = archived
                            break

                new_tid = reid_track.track_id if reid_track else self._next_track_id
                if not reid_track:
                    self._next_track_id += 1

                new_obj = TrackedObject(
                    track_id=new_tid,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    bbox_xyxy=det.bbox_xyxy,
                    confidence=det.confidence,
                    camera_id=camera_id,
                    observed_box=det.bbox_xyxy,
                    observed_time=now,
                    detection_source=det.source,
                    confirmed=det.source != "MOTION",
                    appearance_hist=det.appearance_hist,
                    # Appearance may continue a body ID, never a member identity.
                )
                updated_tracks.append(new_obj)
                if new_obj.class_name == "Person":
                    self.cross_camera_person_archive.append(new_obj)
                    if len(self.cross_camera_person_archive) > 50:
                        self.cross_camera_person_archive.pop(0)

        # Retain recently occluded tracks up to max_missed_frames
        for idx, trk in enumerate(cam_tracks):
            if idx not in matched_track_indices:
                trk.missed_frames += 1
                if trk.confirmed and (self.max_age_sec is not None or trk.missed_frames <= self.max_missed_frames):
                    updated_tracks.append(trk)

        self.active_tracks[camera_id] = updated_tracks
        return self.visible(camera_id)
