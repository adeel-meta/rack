"""Track first; retain three quality-ranked crops and resolve one SFace batch."""
from dataclasses import dataclass, field
import hashlib

import cv2
import numpy as np

from app.config import settings
from app.cv.face_service import FaceIdentityService, sample_vectors, template_fingerprint


@dataclass
class FaceCandidate:
    timestamp: float
    quality: float
    size_px: float
    sharpness: float
    frontal_score: float
    aligned: np.ndarray = field(repr=False)


class TrackIdentityService(FaceIdentityService):
    @staticmethod
    def _gallery_signature(templates):
        return hashlib.sha256(repr(sorted((key, template_fingerprint(value))
                                         for key, value in templates.items())).encode()).hexdigest()

    def finalize_tracks(self, tracks, templates):
        """A short close-up can end before the collection window; use its three distinct frames."""
        signature = self._gallery_signature(templates)
        for track in tracks:
            if track.class_name != "Person":
                continue
            if track.face_gallery_signature != signature:
                track.clear_identity()
            elif not track.face_batch_done and len(track.face_candidates) == 3:
                self._resolve_batch(track, templates)
            elif track.verification_state == "PENDING":
                track.verification_state = "UNKNOWN"
                track.face_feedback = "INSUFFICIENT_FACE_SAMPLES"
            track.face_candidates.clear()

    def _candidate(self, body_bgr, timestamp):
        """YuNet/quality only. SFace is deliberately absent from candidate collection."""
        with self._model_lock:
            self._load_models()
            height, width = body_bgr.shape[:2]
            if min(height, width) < 40:
                return None, "FACE_TOO_SMALL"
            self._detector.setInputSize((width, height))
            _, faces = self._detector.detect(body_bgr)
            if faces is None:
                return None, "LOOKING_FOR_FACE"
            if len(faces) != 1:
                return None, "MULTIPLE_FACES"
            face = faces[0]
            size = float(min(face[2], face[3]))
            if face[14] < .90 or size < 40:
                return None, "FACE_TOO_SMALL" if size < 40 else "LOOKING_FOR_FACE"
            points = face[4:14].reshape(5, 2)
            eyes = points[:2]
            eye_distance = max(float(np.linalg.norm(eyes[1] - eyes[0])), 1.0)
            yaw = abs(float(points[2, 0] - eyes[:, 0].mean())) / eye_distance
            roll = abs(float(eyes[1, 1] - eyes[0, 1])) / eye_distance
            if yaw > .4 or roll > .35:
                return None, "FACE_NOT_FRONTAL"
            aligned = self._recognizer.alignCrop(body_bgr, face)
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness < settings.face_min_sharpness or not 35 <= float(gray.mean()) <= 220:
                return None, "FACE_BLURRY"
            frontal = max(.0, 1.0 - yaw - roll)
            quality = min(size, 256) * frontal * min(sharpness / 160, 2.0)
            return FaceCandidate(timestamp, quality, size, sharpness, frontal, aligned.copy()), "COLLECTING_FACE"

    def _candidate_embedding(self, candidate):
        with self._model_lock:
            self._load_models()
            feature = self._recognizer.feature(candidate.aligned).reshape(-1)
            norm = float(np.linalg.norm(feature))
            if feature.size != 128 or not np.all(np.isfinite(feature)) or norm <= 0:
                return None
            return feature / norm

    def _resolve_batch(self, track, templates):
        candidates = sorted(track.face_candidates, key=lambda item: item.timestamp)
        matches = []
        for candidate in candidates:
            embedding = self._candidate_embedding(candidate)
            scores = []
            if embedding is not None:
                for member_id, samples in templates.items():
                    values = []
                    for vector in sample_vectors(samples):
                        norm = float(np.linalg.norm(vector))
                        if vector.shape == embedding.shape and np.all(np.isfinite(vector)) and norm > 0:
                            values.append(float(np.dot(embedding, vector) / norm))
                    if values:
                        scores.append((member_id, max(values)))
            scores.sort(key=lambda item: item[1], reverse=True)
            if scores:
                best_id, best = scores[0]
                second = scores[1][1] if len(scores) > 1 else 0.0
                track.match_score, track.second_best_score = best, second
                if best >= self.min_cosine and best - second >= self.min_margin:
                    matches.append((best_id, best, second))
        track.face_batch_done = True
        track.face_batch_count += 1
        track.face_candidates.clear()  # No raw face pixels survive the one recognition batch.
        track.last_face_timestamp = candidates[-1].timestamp
        track.consistent_face_observations = len(matches)
        if len(matches) == 3 and len({match[0] for match in matches}) == 1:
            member_id = matches[0][0]
            track.member_id = member_id
            track.pending_member_id = member_id
            # Keep an actual observed best/runner-up pair, with the weakest margin.
            _, track.match_score, track.second_best_score = min(matches, key=lambda item: item[1] - item[2])
            track.enrollment_fingerprint = template_fingerprint(templates[member_id])
            track.identity_source = "SFACE"
            track.verification_state = "VERIFIED"
            track.face_feedback = "VERIFIED"
        else:
            track.member_id = track.pending_member_id = None
            track.identity_source = None
            track.verification_state = "UNKNOWN"
            track.face_feedback = "NO_CONFIDENT_MATCH"

    def identify_tracks(self, frame_bgr, tracks, templates, timestamp_sec=None):
        if timestamp_sec is None:
            return  # Real frame times are mandatory for separate-frame confirmation.
        signature = self._gallery_signature(templates)
        height, width = frame_bgr.shape[:2]
        for track in tracks:
            if track.class_name != "Person":
                continue
            if track.face_gallery_signature != signature:
                track.clear_identity()
                track.face_last_probe = None
                track.face_gallery_signature = signature
            if track.partial_observation or track.face_batch_done or track.verification_state == "VERIFIED":
                continue
            if track.face_last_probe is not None and timestamp_sec - track.face_last_probe < settings.face_probe_interval_sec:
                continue
            track.face_last_probe = timestamp_sec
            x1, y1, x2, y2 = track.bbox_xyxy
            left, top = max(0, int(x1 * width)), max(0, int(y1 * height))
            right, bottom = min(width, int(x2 * width)), min(height, int(y2 * height))
            if right <= left or bottom <= top:
                continue
            candidate, reason = self._candidate(frame_bgr[top:bottom, left:right], timestamp_sec)
            track.face_feedback = reason
            if candidate is not None:
                if track.face_first_candidate is None:
                    track.face_first_candidate = timestamp_sec
                track.face_candidates.append(candidate)
                track.face_candidates.sort(key=lambda item: item.quality, reverse=True)
                del track.face_candidates[3:]
                track.face_sample_count = len(track.face_candidates)
                track.verification_state = "PENDING"
            if (len(track.face_candidates) == 3 and track.face_first_candidate is not None and
                    timestamp_sec - track.face_first_candidate >= settings.face_collection_sec):
                self._resolve_batch(track, templates)
