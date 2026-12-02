"""Source-time prediction for the pinned Ultralytics ByteTrack adapter."""
import numpy as np
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.byte_tracker import BYTETracker


class SourceTimeByteTracker(BYTETracker):
    def __init__(self, args, tracking_fps):
        super().__init__(args)
        self.tracking_fps = tracking_fps
        self.last_source_sec = None
        self.prediction_steps = 1.0

    def update_at(self, results, source_sec):
        if self.last_source_sec is not None:
            self.prediction_steps = max(0.0, (source_sec - self.last_source_sec) * self.tracking_fps)
        tracks = self.update(results)
        self.last_source_sec = source_sec
        return tracks

    def multi_predict(self, tracks):
        steps = self.prediction_steps
        if not tracks or steps == 0:
            return
        if abs(steps - 1) < 1e-6:
            super().multi_predict(tracks)
            return

        # Velocity stays in units per nominal inference step. Change the
        # transition to the actual source interval and scale its process noise.
        means = np.array([track.mean for track in tracks])
        covariances = np.array([track.covariance for track in tracks])
        for mean, track in zip(means, tracks):
            if track.state != TrackState.Tracked:
                mean[7] = 0
        _, noise = self.kalman_filter.multi_predict(means, np.zeros_like(covariances))
        transition = np.eye(8)
        transition[:4, 4:] = np.eye(4) * steps
        predicted_means = means @ transition.T
        predicted_covariances = transition @ covariances @ transition.T + noise * steps
        for track, mean, covariance in zip(tracks, predicted_means, predicted_covariances):
            track.mean, track.covariance = mean, covariance

    def _remove_stale_lost(self, removed):
        # The app prunes both tracked and lost pools by last observed source
        # time before association. A frame-count limit would race that timeout.
        return

    def observe_fragments(self, scores):
        """Keep a confirmed track alive without learning the fragment's shape."""
        if not scores:
            return []
        restored = []
        still_lost = []
        for track in self.lost_stracks:
            if track.track_id not in scores:
                still_lost.append(track)
                continue
            track.state = TrackState.Tracked
            track.frame_id = self.frame_id
            track.score = scores[track.track_id]
            self.tracked_stracks.append(track)
            restored.append(track.track_id)
        self.lost_stracks = still_lost
        return restored
