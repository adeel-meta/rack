"""Read-only CAM sequence check; no database writes or proposed-label accuracy claims.

Optional annotations JSON: [{"timestamp_sec": 0, "people": [{"id": "A",
"bbox": [x1,y1,x2,y2]}]}]. Review these independently; IDs enable switch metrics.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from app.config import settings
from app.cv.detector import AllRackDetector
from app.cv.tracker import MultiCameraTracker
from app.cv.zones import bbox_iou


def evaluate(rows, annotations):
    tp = fp = missed = switches = fragments = evaluated = 0
    last_ids, had_gap = {}, set()
    truth = {round(r["timestamp_sec"], 2): r["people"] for r in annotations}
    for row in rows:
        if round(row["timestamp_sec"], 2) not in truth:
            continue
        evaluated += 1
        people = truth[round(row["timestamp_sec"], 2)]
        tracks = row["tracks"]
        pairs = sorted([(bbox_iou(g["bbox"], t["bbox"]), i, j)
                        for i, g in enumerate(people) for j, t in enumerate(tracks)], reverse=True)
        used_g, used_t = set(), set()
        for iou, i, j in pairs:
            if iou < .5 or i in used_g or j in used_t:
                continue
            used_g.add(i); used_t.add(j)
            key, tid = str(people[i]["id"]), tracks[j]["id"]
            switches += int(key in last_ids and last_ids[key] != tid)
            fragments += int(key in had_gap)
            had_gap.discard(key)
            last_ids[key] = tid
        for i, g in enumerate(people):
            if i not in used_g and str(g["id"]) in last_ids:
                had_gap.add(str(g["id"]))
        tp += len(used_g); fp += len(tracks)-len(used_t); missed += len(people)-len(used_g)
    return dict(evaluated_frames=evaluated, true_positives=tp, false_positives=fp,
                missed_people=missed, id_switches=switches, track_fragmentations=fragments,
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+missed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--camera", default="CAM_01")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--sample-fps", type=float, default=1)
    p.add_argument("--annotations")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.seconds <= 0 or not .5 <= args.sample_fps <= 30:
        p.error("seconds must be positive and sample-fps between 0.5 and 30")
    detector = AllRackDetector()
    buffer_sec = getattr(settings, "person_track_buffer_sec", 3.0)
    tracker = MultiCameraTracker(max_age_sec=buffer_sec)
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError("Cannot open video")
    capture.set(cv2.CAP_PROP_POS_MSEC, args.start*1000)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    stride = max(1, round(fps/args.sample_fps))
    previous, rows, latency, index = None, [], [], 0
    started = time.perf_counter()
    try:
        while index < round(args.seconds*fps):
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = round(capture.get(cv2.CAP_PROP_POS_MSEC)/1000 or args.start + index/fps, 2)
            tracker.advance_frame(args.camera, frame, timestamp)
            if index % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                before = time.perf_counter()
                detections = detector.detect_frame(rgb, prev_frame_rgb=previous, camera_id=args.camera)
                latency.append(time.perf_counter()-before)
                previous = rgb
                tracks = tracker.update(args.camera, detections, timestamp_sec=timestamp)
                tracker.correct_frame(args.camera, frame)
                rows.append(dict(timestamp_sec=timestamp,
                                 person_candidates=sum(d.class_name=="Person" for d in detections),
                                 tracking_only=sum(getattr(d, "tracking_only", False) for d in detections),
                                 tracks=[dict(id=t.track_id, bbox=t.bbox_xyxy, confidence=t.confidence)
                                         for t in tracks if t.class_name=="Person"]))
            else:
                tracker.visible(args.camera)
            index += 1
    finally:
        capture.release()
    elapsed = time.perf_counter()-started
    report = dict(video=args.video, camera=args.camera, start=args.start, source_fps=fps,
                  track_buffer_sec=buffer_sec,
                  frames_decoded=index, samples=len(rows), wall_seconds=elapsed,
                  processing_fps=index/max(elapsed,1e-9),
                  detection_latency_ms=dict(mean=1000*float(np.mean(latency)), p95=1000*float(np.percentile(latency,95))) if latency else None,
                  unique_track_ids=len({t["id"] for r in rows for t in r["tracks"]}),
                  ground_truth_metrics=evaluate(rows, json.loads(Path(args.annotations).read_text())) if args.annotations else None,
                  accuracy_note="Accuracy and identity switches require independently reviewed boxes with person IDs.", rows=rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}))


if __name__ == "__main__":
    main()
