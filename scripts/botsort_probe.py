#!/usr/bin/env python3
"""BoT-SORT + OSNet ReID probe — first 15 s of the CAM 04 clip.

Checks whether the ReID model downloads/loads and whether appearance
matching keeps IDs stable. Prints the track IDs seen.
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

BASE = Path.home() / "workspace" / "all-rack"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

yolo = YOLO(str(BASE / "yolov8n.pt"))
cap = cv2.VideoCapture(str(CLIP))
src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
step = 6
fidx = 0
seen = {}
while True:
    ok, frame = cap.read()
    if not ok or fidx / src_fps > 15:
        break
    if fidx % step != 0:
        fidx += 1
        continue
    res = yolo.track(frame, persist=True,
                     tracker=str(BASE / "identity" / "botsort_reid.yaml"),
                     classes=[0], conf=0.25, imgsz=960, verbose=False)
    boxes = res[0].boxes
    if boxes is not None and boxes.id is not None:
        for tid in boxes.id.tolist():
            seen[int(tid)] = seen.get(int(tid), 0) + 1
    fidx += 1
cap.release()
print("PROBE OK — track IDs in first 15 s:", sorted(seen.items()))
print("unique IDs:", len(seen))
