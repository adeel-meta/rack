#!/usr/bin/env python3
"""ALL Rack CAM 04 integration check — retrained v1 model.

Runs 2 models at 1 fps over the 2-min CAM 04 clip:
  person  -> yolov8n.pt (COCO class 0)
  cctv    -> weights/cam04cctv-v1.onnx (3 classes: dumbbell, weight_plate,
             barbell — trained on CVAT hand-annotated CAM 04 frames)
Saves annotated sample frames + per-frame detection counts (CSV + JSON summary)
under ~/workspace/all-rack/outputs/cam04-integration-v1/
"""
import argparse, csv, json, os, sys
from pathlib import Path

import cv2

BASE = Path.home() / "workspace" / "all-rack"
OUT = BASE / "outputs" / "cam04-integration-v1"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

PERSON_MODEL = BASE / "yolov8n.pt"
CCTV_MODEL = BASE / "weights" / "cam04cctv-v1.onnx"
CLASSES = ["dumbbell", "weight_plate", "barbell"]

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

    for path in (PERSON_MODEL, CCTV_MODEL):
        if not path.exists():
            print(f"MISSING WEIGHTS: {path}", file=sys.stderr)
            sys.exit(2)
    print(f"loading person: {PERSON_MODEL}")
    person_model = YOLO(str(PERSON_MODEL))
    print(f"loading cctv v1: {CCTV_MODEL}")
    cctv_model = YOLO(str(CCTV_MODEL))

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
        counts = {"person": 0, "dumbbell": 0, "weight_plate": 0, "barbell": 0}
        boxes = {k: [] for k in counts}
        # person
        res = person_model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                                   verbose=False)[0]
        for b in res.boxes:
            if res.names[int(b.cls.item())] != "person":
                continue
            boxes["person"].append((float(b.xyxy[0][0]), float(b.xyxy[0][1]),
                                    float(b.xyxy[0][2]), float(b.xyxy[0][3]),
                                    float(b.conf.item()), "person"))
        counts["person"] = len(boxes["person"])
        # cctv v1 (3 classes)
        res = cctv_model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                                 verbose=False)[0]
        for b in res.boxes:
            cname = res.names[int(b.cls.item())]
            if cname not in CLASSES:
                continue
            boxes[cname].append((float(b.xyxy[0][0]), float(b.xyxy[0][1]),
                                 float(b.xyxy[0][2]), float(b.xyxy[0][3]),
                                 float(b.conf.item()), cname))
            counts[cname] += 1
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
                                          "weight_plate", "barbell", "total"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "clip": str(CLIP), "src_fps": src_fps, "total_frames": total,
        "sampled_frames": sampled, "sample_fps": args.fps,
        "conf": args.conf, "imgsz": args.imgsz,
        "model": "cam04cctv-v1.onnx (YOLO26m, CVAT hand labels, val mAP50 0.982)",
        "frames_with_detections": {},
        "total_detections": {},
        "mean_per_frame": {},
        "max_per_frame": {},
    }
    for name in ("person", "dumbbell", "weight_plate", "barbell"):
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
