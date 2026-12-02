#!/usr/bin/env python3
"""Render a dumbbell-detection demo video for the Friday office demo.

Runs person (yolov8n, COCO class 0) + dumbbell (Roboflow v3 ONNX) on the
first 60s of the CAM 04 2-min clip at ~2 fps, draws boxes + live counts,
writes mp4v at 10 fps (each processed frame repeated 5x for smooth playback).
Re-encode to H.264 with ffmpeg after (mp4v does not play on phones).
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

BASE = Path.home() / "workspace" / "all-rack"
OUT = BASE / "outputs" / "dumbbell-demo" / "allrack-cam04-dumbbell-demo.mp4"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

SEGMENT_S = 60.0
PROCESS_EVERY = 14          # ~2 fps at 28 fps source
FPS_OUT = 10
REPEAT = 5                  # each processed frame shown 5x at 10 fps
W_OUT, H_OUT = 1280, 720

OUT.parent.mkdir(parents=True, exist_ok=True)
print("loading person model...", flush=True)
person = YOLO(str(BASE / "yolov8n.pt"))
print("loading dumbbell model...", flush=True)
dumbbell = YOLO(str(BASE / "weights" / "dumbbell-v3.onnx"))

cap = cv2.VideoCapture(str(CLIP))
src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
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
    # person
    res_p = person.predict(frame, classes=[0], conf=0.25, imgsz=960,
                           verbose=False)[0]
    # dumbbell (v3 also emits 'other'; keep only 'dumbbell')
    res_d = dumbbell.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
    ann = frame.copy()
    n_person = 0
    if res_p.boxes is not None:
        for xyxy in res_p.boxes.xyxy.tolist():
            x0, y0, x1, y1 = [int(v) for v in xyxy]
            cv2.rectangle(ann, (x0, y0), (x1, y1), (0, 255, 0), 3)
            cv2.putText(ann, "Person", (x0, max(25, y0 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            n_person += 1
    n_db = 0
    if res_d.boxes is not None:
        for b in res_d.boxes:
            if res_d.names[int(b.cls.item())] != "dumbbell":
                continue
            x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
            conf = float(b.conf.item())
            cv2.rectangle(ann, (x0, y0), (x1, y1), (255, 165, 0), 3)
            cv2.putText(ann, f"Dumbbell {conf:.2f}", (x0, max(25, y0 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 165, 0), 2)
            n_db += 1
    cv2.putText(ann, f"t={t:.1f}s  Dumbbells: {n_db}  Persons: {n_person}",
                (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    out_frame = cv2.resize(ann, (W_OUT, H_OUT))
    for _ in range(REPEAT):
        writer.write(out_frame)
    n_proc += 1
    if n_proc % 10 == 0:
        print(f"  ... {n_proc} processed frames, t={t:.0f}s, dumbbells={n_db}",
              flush=True)
    fidx += 1
cap.release()
writer.release()
print(f"RENDER OK — {n_proc} processed frames -> {OUT} "
      f"({OUT.stat().st_size / 1e6:.1f} MB)")
