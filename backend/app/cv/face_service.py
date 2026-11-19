"""Local face enrollment and track identity; body tracking stays in tracker.py."""

import hashlib
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from app.config import settings
from app.cv.tracker import TrackedObject

Templates = Dict[str, Union[List[float], List[List[float]]]]


def sample_vectors(value):
    """Accept legacy single vectors alongside new multi-pose enrollments."""
    values = np.asarray(value, dtype=np.float32)
    return values.reshape(1, -1) if values.ndim == 1 else values


def template_fingerprint(value):
    return hashlib.sha256(sample_vectors(value).tobytes()).hexdigest()


class FaceModelsUnavailable(RuntimeError):
    """Face recognition cannot run because its ONNX models or OpenCV APIs are unavailable."""


class FaceIdentityService:
    def __init__(self, min_cosine: Optional[float] = None, min_margin: Optional[float] = None,
                 observations_required: int = 3):
        self.min_cosine = settings.face_min_cosine if min_cosine is None else min_cosine
        self.min_margin = settings.face_min_margin if min_margin is None else min_margin
        self.observations_required = observations_required
        self._detector = None
        self._recognizer = None
        self._model_lock = threading.RLock()

    def _load_models(self):
        if self._detector is not None and self._recognizer is not None:
            return
        import cv2

        detector_path = Path(settings.face_detector_path)
        recognizer_path = Path(settings.face_recognizer_path)
        if not detector_path.is_file() or not recognizer_path.is_file():
            raise FaceModelsUnavailable("YuNet and SFace ONNX files are required in backend/models")
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise FaceModelsUnavailable("OpenCV build lacks FaceDetectorYN or FaceRecognizerSF")
        try:
            detector = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320))
            recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        except cv2.error as exc:
            raise FaceModelsUnavailable(f"YuNet/SFace model could not be loaded: {exc}") from exc
        self._detector = detector
        self._recognizer = recognizer

    def ensure_available(self) -> None:
        with self._model_lock:
            self._load_models()

    def extract_embedding(self, crop_bgr: np.ndarray, enrollment: bool = False) -> Optional[List[float]]:
        """Return one usable aligned face, never the largest face of an entire frame."""
        with self._model_lock:
            return self._extract_embedding(crop_bgr, enrollment)

    def _extract_embedding(self, crop_bgr: np.ndarray, enrollment: bool) -> Optional[List[float]]:
        self._load_models()
        height, width = crop_bgr.shape[:2]
        if height < 80 or width < 80:
            return None
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(crop_bgr)
        if faces is None or len(faces) != 1:
            return None
        face = faces[0]
        if face[14] < 0.90 or min(face[2], face[3]) < (80 if enrollment else 40):
            return None
        aligned = self._recognizer.alignCrop(crop_bgr, face)
        if enrollment:
            import cv2
            # A provisional quality guard, configurable for pilot camera validation.
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            if cv2.Laplacian(gray, cv2.CV_64F).var() < settings.face_enrollment_min_sharpness:
                return None
            if float(gray.mean()) < 35 or float(gray.mean()) > 220:
                return None
        feature = self._recognizer.feature(aligned).reshape(-1)
        if feature.size != 128 or not np.all(np.isfinite(feature)):
            return None
        norm = float(np.linalg.norm(feature))
        return (feature / norm).tolist() if norm > 0 else None

    def identify_tracks(self, frame_bgr: np.ndarray, tracks: List[TrackedObject],
                        templates: Templates, timestamp_sec: Optional[float] = None) -> None:
        height, width = frame_bgr.shape[:2]
        for track in tracks:
            if track.class_name != "Person":
                continue
            x1, y1, x2, y2 = track.bbox_xyxy
            left, top = max(0, int(x1 * width)), max(0, int(y1 * height))
            right, bottom = min(width, int(x2 * width)), min(height, int(y2 * height))
            if right <= left or bottom <= top:
                continue
            embedding = self.extract_embedding(frame_bgr[top:bottom, left:right])
            if embedding is not None:
                self.observe_embedding(track, embedding, templates, timestamp_sec)

    @staticmethod
    def invalidate_unenrolled(tracks: List[TrackedObject], templates: Templates) -> None:
        for track in tracks:
            member_id = track.member_id or track.pending_member_id
            if member_id and (member_id not in templates or
                              (track.enrollment_fingerprint is not None and
                               track.enrollment_fingerprint != template_fingerprint(templates[member_id]))):
                track.clear_identity()

    def observe_embedding(self, track: TrackedObject, embedding: List[float],
                          templates: Templates, timestamp_sec: Optional[float] = None) -> None:
        """Injectable matching path; scores are cosine identity scores, not detector scores."""
        self.invalidate_unenrolled([track], templates)
        if timestamp_sec is not None:
            if track.last_face_timestamp is not None and timestamp_sec <= track.last_face_timestamp:
                return
            track.last_face_timestamp = timestamp_sec
        query = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        norm = float(np.linalg.norm(query))
        if not templates or not np.all(np.isfinite(query)) or norm == 0:
            return
        scores: List[Tuple[str, float]] = []
        for member_id, vectors in templates.items():
            member_scores = []
            for vector in sample_vectors(vectors):
                if vector.shape != query[0].shape or not np.all(np.isfinite(vector)):
                    continue
                ref_norm = float(np.linalg.norm(vector))
                if ref_norm:
                    member_scores.append(float(np.dot(query[0], vector) / (norm * ref_norm)))
            if member_scores:
                scores.append((member_id, max(member_scores)))
        if not scores:
            return
        scores.sort(key=lambda item: item[1], reverse=True)
        best_id, best_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else 0.0
        if best_score < self.min_cosine or best_score - second_score < self.min_margin:
            # A weak frame is not evidence that a previously verified track changed identity.
            if track.verification_state == "VERIFIED":
                return
            track.clear_identity()
            track.match_score = best_score
            track.second_best_score = second_score
            return
        track.match_score = best_score
        track.second_best_score = second_score
        track.identity_source = "SFACE"
        if track.verification_state == "VERIFIED" and track.member_id != best_id:
            track.clear_identity()
            return
        track.enrollment_fingerprint = template_fingerprint(templates[best_id])
        if track.pending_member_id != best_id:
            track.pending_member_id = best_id
            track.consistent_face_observations = 0
        track.consistent_face_observations += 1
        if track.consistent_face_observations >= self.observations_required:
            track.member_id = best_id
            track.verification_state = "VERIFIED"
        elif track.verification_state != "VERIFIED":
            track.verification_state = "PENDING"


def enrolled_roster(db):
    """Return only active, checked-in members with current SFace templates."""
    from sqlalchemy.orm import selectinload
    from app.db.models import FaceTemplate, Member

    rows = (db.query(Member, FaceTemplate)
            .join(FaceTemplate, FaceTemplate.member_id == Member.id)
            .filter(Member.is_checked_in.is_(True), Member.account_state == "Active",
                    FaceTemplate.status == "ENROLLED", FaceTemplate.model_id == settings.face_model_id)
            .options(selectinload(FaceTemplate.samples))
            .populate_existing()
            .all())
    roster = [{"id": member.id, "short_name": member.short_name,
               "full_name": member.full_name, "member_number": member.member_number}
              for member, _ in rows]
    templates = {member.id: [sample.embedding for sample in template.samples] or template.embedding
                 for member, template in rows}
    return roster, templates
