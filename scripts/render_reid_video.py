#!/usr/bin/env python3
"""Render the ReID tracking output as an annotated video.

Re-runs BoT-SORT + YOLO26 ReID tracking on the CAM 04 2-min clip and
writes every processed frame (every 6th frame, ~4.7 fps) with person
boxes + track IDs to an mp4 at 10 fps. This is the watchable output of
the ReID pipeline — the pipeline itself only saves sparse frames + JSON.
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

BASE = Path.home() / "workspace" / "all-rack"
OUT = BASE / "outputs" / "reid" / "allrack-cam04-reid-tracking.mp4"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"
TRACKER = BASE / "identity" / "botsort_reid.yaml"

PROCESS_EVERY = 6
FPS_OUT = 10
W_OUT, H_OUT = 1280, 720

yolo = YOLO(str(BASE / "yolov8n.pt"))
cap = cv2.VideoCapture(str(CLIP))
src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"),
                         FPS_OUT, (W_OUT, H_OUT))
fidx = 0
n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if fidx % PROCESS_EVERY != 0:
        fidx += 1
        continue
    t = fidx / src_fps
    res = yolo.track(frame, persist=True, tracker=str(TRACKER),
                     classes=[0], conf=0.25, imgsz=960, verbose=False)
    boxes = res[0].boxes
    if boxes is not None and boxes.id is not None:
        for xyxy, tid in zip(boxes.xyxy.tolist(), boxes.id.tolist()):
            x0, y0, x1, y1 = [int(v) for v in xyxy]
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 3)
            cv2.putText(frame, f"ID {int(tid)}", (x0, max(25, y0 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame, f"t={t:.1f}s  BoT-SORT + ReID", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    writer.write(cv2.resize(frame, (W_OUT, H_OUT)))
    n += 1
    fidx += 1
cap.release()
writer.release()
print(f"RENDER OK — {n} frames -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
