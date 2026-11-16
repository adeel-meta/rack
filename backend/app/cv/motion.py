"""Image-supported box motion between detector samples (OpenCV sparse LK)."""
import cv2
import numpy as np


class FrameMotionTracker:
    def __init__(self, width=960):
        self.width = width
        self.previous = None
        self.points = {}

    def gray(self, frame):
        height, width = frame.shape[:2]
        size = (min(self.width, width), max(1, round(height * min(self.width, width) / width)))
        return cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY)

    def seed(self, gray, tracks):
        self.points = {}
        height, width = gray.shape
        for track in tracks:
            if track.class_name != "Person":
                continue
            x1, y1, x2, y2 = track.bbox_xyxy
            mask = np.zeros_like(gray)
            # Avoid floors and neighboring actors near the box edges.
            dx, dy = (x2-x1)*.15, (y2-y1)*.10
            mask[max(0,int((y1+dy)*height)):min(height,int((y2-dy)*height)),
                 max(0,int((x1+dx)*width)):min(width,int((x2-dx)*width))] = 255
            points = cv2.goodFeaturesToTrack(gray, maxCorners=24, qualityLevel=.01,
                                             minDistance=3, mask=mask, blockSize=3)
            if points is not None and len(points) >= 4:
                self.points[track.track_id] = points
        self.previous = gray

    def advance(self, frame, tracks):
        gray = self.gray(frame)
        if self.previous is None or self.previous.shape != gray.shape:
            self.seed(gray, tracks)
            return {}
        selected = [t for t in tracks if t.track_id in self.points and t.class_name == "Person"]
        result, next_points = {}, {}
        if selected:
            points = np.concatenate([self.points[t.track_id] for t in selected])
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .01)
            forward, status, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, points, None,
                                                       winSize=(15,15), maxLevel=3, criteria=criteria)
            if forward is not None:
                backward, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous, forward, None,
                                                              winSize=(15,15), maxLevel=3, criteria=criteria)
                if backward is not None:
                    valid = ((status.ravel() == 1) & (reverse.ravel() == 1)
                             & (np.linalg.norm(points.reshape(-1,2)-backward.reshape(-1,2), axis=1) < 1.0))
                    height, width = gray.shape
                    offset = 0
                    for track in selected:
                        count = len(self.points[track.track_id])
                        old = points[offset:offset+count].reshape(-1,2)
                        new = forward[offset:offset+count].reshape(-1,2)
                        good = valid[offset:offset+count]
                        offset += count
                        delta = new[good]-old[good]
                        if len(delta) < max(4, round(count*.4)):
                            continue
                        median = np.median(delta, axis=0)
                        consistent = np.linalg.norm(delta-median, axis=1) < 2.5
                        if np.count_nonzero(consistent) < 4:
                            continue
                        delta = np.median(delta[consistent], axis=0)
                        box = track.bbox_xyxy
                        if (abs(delta[0]) > max(3, (box[2]-box[0])*width*.4)
                                or abs(delta[1]) > max(3, (box[3]-box[1])*height*.4)):
                            continue
                        shifted = (box[0]+delta[0]/width, box[1]+delta[1]/height,
                                   box[2]+delta[0]/width, box[3]+delta[1]/height)
                        if shifted[2] <= 0 or shifted[0] >= 1 or shifted[3] <= 0 or shifted[1] >= 1:
                            continue
                        result[track.track_id] = tuple(float(np.clip(v,0,1)) for v in shifted)
                        next_points[track.track_id] = new[good][consistent].astype(np.float32).reshape(-1,1,2)
        self.previous = gray
        self.points = next_points
        return result

    def correct(self, frame, tracks):
        self.seed(self.gray(frame), tracks)
