#!/usr/bin/env python3
"""ALL Rack CAM 04 integration check.
Runs 4 models at 1 fps over the 2-min CAM 04 clip:
  person  -> yolov8n.pt (COCO class 0)
  dumbbell -> weights/dumbbell-v3.pt (YOLO26m)
  weight_plate -> weights/plates-v1.pt (YOLO26m)
  barbell -> weights/barbell-v1.pt (YOLO26m)
Saves annotated sample frames + per-frame detection counts (CSV + JSON summary)
under ~/workspace/all-rack/outputs/cam04-integration/
"""
import argparse, csv, json, os, sys
from pathlib import Path

import cv2

BASE = Path.home() / "workspace" / "all-rack"
OUT = BASE / "outputs" / "cam04-integration"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

MODELS = {
    "person":       (BASE / "yolov8n.pt",            "person"),   # COCO class 0 only
    "dumbbell":     (BASE / "weights" / "dumbbell-v3.onnx",  None),
    "weight_plate": (BASE / "weights" / "plates-v1.onnx",    None),
    "barbell":      (BASE / "weights" / "barbell-v1.onnx",   None),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)

    models = {}
    for name, (path, _) in MODELS.items():
        if not path.exists():
            print(f"MISSING WEIGHTS: {name} -> {path}", file=sys.stderr)
            sys.exit(2)
        print(f"loading {name}: {path}")
        models[name] = YOLO(str(path))

    cap = cv2.VideoCapture(str(CLIP))
    if not cap.isOpened():
        print(f"cannot open clip {CLIP}", file=sys.stderr)
        sys.exit(2)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"clip: {CLIP.name} fps={src_fps:.2f} frames={total} "
          f"duration={total/src_fps:.1f}s")
    step = max(1, int(round(src_fps / args.fps)))

    rows = []
    frame_idx = 0
    sampled = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue
        t = frame_idx / src_fps
        counts = {}
        boxes = {}  # name -> list of (x1,y1,x2,y2,conf,cls_name)
        for name, model in models.items():
            res = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                                verbose=False)[0]
            dets = []
            for b in res.boxes:
                cls = int(b.cls.item())
                cname = res.names[cls]
                if name == "person" and cname != "person":
                    continue
                dets.append((float(b.xyxy[0][0]), float(b.xyxy[0][1]),
                             float(b.xyxy[0][2]), float(b.xyxy[0][3]),
                             float(b.conf.item()), cname))
            boxes[name] = dets
            counts[name] = len(dets)
            if name == "dumbbell":
                # v3 model also emits an 'other' class; keep it out of the
                # MVP dumbbell count but record it for the report.
                counts["other"] = sum(1 for d in dets if d[5] == "other")
                dets = [d for d in dets if d[5] == "dumbbell"]
                boxes[name] = dets
                counts[name] = len(dets)
        rows.append({"t": round(t, 2), **counts,
                     "total": sum(counts.values())})
        # annotate every 10th sampled frame
        if sampled % 10 == 0:
            ann = frame.copy()
            colors = {"person": (0, 255, 0), "dumbbell": (255, 165, 0),
                      "weight_plate": (255, 0, 255), "barbell": (0, 255, 255)}
            for name, dets in boxes.items():
                for (x1, y1, x2, y2, conf, cname) in dets:
                    c = colors.get(name, (255, 255, 255))
                    cv2.rectangle(ann, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
                    cv2.putText(ann, f"{name}:{conf:.2f}", (int(x1), max(15, int(y1) - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
            cv2.putText(ann, f"t={t:.1f}s", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(str(OUT / "frames" / f"frame_t{int(t):03d}s.jpg"), ann)
        sampled += 1
        frame_idx += 1
        if args.max_frames and sampled >= args.max_frames:
            break
        if sampled % 20 == 0:
            print(f"  ... {sampled} sampled frames, t={t:.0f}s", flush=True)
    cap.release()

    with open(OUT / "per_frame_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "person", "dumbbell",
                                          "weight_plate", "barbell", "other", "total"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "clip": str(CLIP), "src_fps": src_fps, "total_frames": total,
        "sampled_frames": sampled, "sample_fps": args.fps,
        "conf": args.conf, "imgsz": args.imgsz,
        "frames_with_detections": {},
        "total_detections": {},
        "mean_per_frame": {},
        "max_per_frame": {},
    }
    for name in MODELS:
        n = sum(1 for r in rows if r[name] > 0)
        summary["frames_with_detections"][name] = n
        summary["total_detections"][name] = sum(r[name] for r in rows)
        summary["mean_per_frame"][name] = round(
            sum(r[name] for r in rows) / max(1, len(rows)), 3)
        summary["max_per_frame"][name] = max((r[name] for r in rows), default=0)
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT / 'per_frame_counts.csv'} and summary.json")


if __name__ == "__main__":
    main()
