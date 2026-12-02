#!/usr/bin/env python3
"""Plates/barbell diagnostic: why did both models fire 0/121 on the CAM 04 clip?

Runs plates-v1.onnx + barbell-v1.onnx at a very low conf (0.01) so the raw
top confidences are visible, on:
  - full frame
  - centre crop (EZ-bar rack with round plates, x 0.30-0.55, y 0.40-0.85)
  - right crop (dumbbell rack, foreshortened, x 0.75-0.92, y 0.10-1.00)
Sampled every 10 s across the 2-min CAM 04 clip. Reports counts at conf
0.10 / 0.25 plus the max confidence seen per model+condition, so we can tell
"just below threshold" apart from "model does not see it at all".
"""
import json
from pathlib import Path

import cv2

BASE = Path.home() / "workspace" / "all-rack"
OUT = BASE / "outputs" / "plates-diagnostic"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

MODELS = {
    "weight_plate": BASE / "weights" / "plates-v1.onnx",
    "barbell": BASE / "weights" / "barbell-v1.onnx",
}

# crops as fractions (x0, y0, x1, y1)
CROPS = {
    "full": (0.0, 0.0, 1.0, 1.0),
    "centre_rack": (0.30, 0.40, 0.55, 0.85),
    "right_rack": (0.75, 0.10, 0.92, 1.00),
}


def main():
    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    models = {name: YOLO(str(p)) for name, p in MODELS.items()}

    cap = cv2.VideoCapture(str(CLIP))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
    step = max(1, int(round(src_fps * 10)))  # every 10 s
    results = {}  # (model, crop) -> list of (t, conf, x1, y1, x2, y2)
    for key in [(m, c) for m in MODELS for c in CROPS]:
        results[key] = []

    fidx = 0
    sampled = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % step != 0:
            fidx += 1
            continue
        t = fidx / src_fps
        h, w = frame.shape[:2]
        for crop_name, (fx0, fy0, fx1, fy1) in CROPS.items():
            x0, y0, x1, y1 = int(fx0 * w), int(fy0 * h), int(fx1 * w), int(fy1 * h)
            crop = frame[y0:y1, x0:x1]
            for mname, model in models.items():
                res = model.predict(crop, conf=0.01, imgsz=1280, verbose=False)[0]
                for b in res.boxes:
                    conf = float(b.conf.item())
                    bx1, by1, bx2, by2 = [float(v) for v in b.xyxy[0]]
                    # map back to full-frame coords for the annotated save
                    results[(mname, crop_name)].append(
                        (round(t, 1), round(conf, 3),
                         round(x0 + bx1), round(y0 + by1),
                         round(x0 + bx2), round(y0 + by2))
                    )
        sampled += 1
        fidx += 1
    cap.release()

    summary = {"sampled_frames": sampled, "conditions": {}}
    for (mname, crop_name), dets in results.items():
        n10 = sum(1 for d in dets if d[1] >= 0.10)
        n25 = sum(1 for d in dets if d[1] >= 0.25)
        top = sorted(dets, key=lambda d: d[1], reverse=True)[:5]
        summary["conditions"][f"{mname}@{crop_name}"] = {
            "detections_at_0.10": n10,
            "detections_at_0.25": n25,
            "max_conf": max((d[1] for d in dets), default=0.0),
            "top5": [{"t": d[0], "conf": d[1],
                      "box": [d[2], d[3], d[4], d[5]]} for d in top],
        }
    with open(OUT / "diagnostic.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT / 'diagnostic.json'}")


if __name__ == "__main__":
    main()
