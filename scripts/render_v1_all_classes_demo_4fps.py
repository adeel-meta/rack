#!/usr/bin/env python3
"""Render the retrained v1 model demo video (Friday office demo).

Shows ALL FOUR classes on the 2-min CAM 04 clip using the retrained
cam04cctv-v1 model (CVAT hand labels, val mAP50 0.982):
  person (yolov8n COCO) + dumbbell + weight_plate + barbell (cam04cctv-v1.onnx)

Style follows the V3 dumbbell demo (render_dumbbell_demo_v2.py):
native 2560x1440 frames, rack ROI zones, big header, 1280x720 / 10 fps.

One change vs V3: dumbbells are now ~32/frame (the rack lights up), so
individual dumbbell labels would be unreadable — dumbbell boxes are drawn
without labels; the header carries the count. Plates/barbells/persons keep
labels (few per frame).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path.home() / "workspace" / "all-rack"
OUT = BASE / "outputs" / "cam04-v1-demo" / "allrack-cam04-v1-all-classes-demo-4fps.mp4"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

SEGMENT_S = 60.0
PROCESS_EVERY = 7           # ~4.3 fps at 30 fps source
FPS_OUT = 8
REPEAT = 2
W_OUT, H_OUT = 1280, 720

# Rack ROIs in NATIVE 2560x1440 coords (same as V3, verified).
RACK_MAIN = np.array([(1870, 380), (2100, 370), (1950, 1440), (1570, 1440)],
                     dtype=np.int32)
RACK_CENTER = np.array([(850, 1110), (880, 670), (1280, 660), (1310, 1110)],
                       dtype=np.int32)
RACK_COLOR = (255, 0, 255)   # magenta in BGR
DB_COLOR = (0, 165, 255)     # orange in BGR
PLATE_COLOR = (255, 255, 0)   # cyan in BGR (distinct from magenta rack zone)
BAR_COLOR = (0, 255, 255)    # yellow in BGR
P_COLOR = (0, 255, 0)        # green

OUT.parent.mkdir(parents=True, exist_ok=True)
print("loading person model...", flush=True)
person = YOLO(str(BASE / "yolov8n.pt"))
print("loading cam04cctv-v1 model...", flush=True)
cctv = YOLO(str(BASE / "weights" / "cam04cctv-v1.onnx"))

cap = cv2.VideoCapture(str(CLIP))
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"),
                         FPS_OUT, (W_OUT, H_OUT))
fidx = 0
n_proc = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = fidx / src_fps
    if t >= SEGMENT_S:
        break
    if fidx % PROCESS_EVERY != 0:
        fidx += 1
        continue
    res_p = person.predict(frame, classes=[0], conf=0.25, imgsz=960,
                           verbose=False)[0]
    res_c = cctv.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
    ann = frame.copy()
    # --- rack ROI zones (translucent fill + thick outline + label) ---
    overlay = ann.copy()
    cv2.fillPoly(overlay, [RACK_MAIN, RACK_CENTER], RACK_COLOR)
    ann = cv2.addWeighted(overlay, 0.12, ann, 0.88, 0)
    cv2.polylines(ann, [RACK_MAIN, RACK_CENTER], True, RACK_COLOR, 6)
    cv2.putText(ann, "RACK", (1900, 340), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                RACK_COLOR, 4)
    cv2.putText(ann, "RACK", (900, 640), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                RACK_COLOR, 4)
    # --- persons ---
    n_person = 0
    if res_p.boxes is not None:
        for xyxy in res_p.boxes.xyxy.tolist():
            x0, y0, x1, y1 = [int(v) for v in xyxy]
            cv2.rectangle(ann, (x0, y0), (x1, y1), P_COLOR, 6)
            cv2.putText(ann, "Person", (x0, max(60, y0 - 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, P_COLOR, 3)
            n_person += 1
    # --- cctv v1 classes ---
    counts = {"dumbbell": 0, "weight_plate": 0, "barbell": 0}
    colors = {"dumbbell": DB_COLOR, "weight_plate": PLATE_COLOR,
              "barbell": BAR_COLOR}
    labels = {"dumbbell": None, "weight_plate": "Plate", "barbell": "Barbell"}
    if res_c.boxes is not None:
        for b in res_c.boxes:
            cname = res_c.names[int(b.cls.item())]
            if cname not in counts:
                continue
            x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
            conf = float(b.conf.item())
            thick = 4 if cname == "dumbbell" else 5
            cv2.rectangle(ann, (x0, y0), (x1, y1), colors[cname], thick)
            lab = labels[cname]
            if lab is not None:
                cv2.putText(ann, f"{lab} {conf:.2f}", (x0, max(60, y0 - 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, colors[cname], 3)
            counts[cname] += 1
    # --- header (black bar + big white text) ---
    cv2.rectangle(ann, (0, 0), (2560, 110), (0, 0, 0), -1)
    cv2.putText(ann,
                f"t={t:.1f}s  Dumbbells: {counts['dumbbell']}  "
                f"Plates: {counts['weight_plate']}  "
                f"Barbells: {counts['barbell']}  Persons: {n_person}",
                (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
    out_frame = cv2.resize(ann, (W_OUT, H_OUT))
    for _ in range(REPEAT):
        writer.write(out_frame)
    n_proc += 1
    if n_proc % 10 == 0:
        print(f"  ... {n_proc} processed frames, t={t:.0f}s, "
              f"db={counts['dumbbell']} plate={counts['weight_plate']} "
              f"bar={counts['barbell']} person={n_person}", flush=True)
    fidx += 1
cap.release()
writer.release()
print(f"RENDER OK — {n_proc} processed frames -> {OUT} "
      f"({OUT.stat().st_size / 1e6:.1f} MB)")
