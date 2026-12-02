#!/usr/bin/env python3
"""Probe dumbbell-v3 at imgsz=960 (the render's setting) for conf 0.25/0.10."""
import cv2
from ultralytics import YOLO
from pathlib import Path

BASE = Path.home() / "workspace" / "all-rack"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"
RACK_MAIN = (1000, 180, 1280, 720)
RACK_CENTER = (420, 320, 670, 530)

def in_rack(cx, cy):
    for (x0, y0, x1, y1) in (RACK_MAIN, RACK_CENTER):
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            return True
    return False

model = YOLO(str(BASE / "weights" / "dumbbell-v3.onnx"))
cap = cv2.VideoCapture(str(CLIP))
src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
times = [5, 15, 30, 45, 60, 90]
frames = {}
for t in times:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * src_fps))
    ok, f = cap.read()
    if ok:
        frames[t] = cv2.resize(f, (1280, 720))
cap.release()

for conf in (0.25, 0.10):
    print(f"\n=== conf={conf} imgsz=960 ===", flush=True)
    for t, f in sorted(frames.items()):
        res = model.predict(f, conf=conf, imgsz=960, verbose=False)[0]
        tot, onrack, confs = 0, 0, []
        if res.boxes is not None:
            for b in res.boxes:
                if res.names[int(b.cls.item())] != "dumbbell":
                    continue
                x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                tot += 1
                confs.append(round(float(b.conf.item()), 2))
                if in_rack(cx, cy):
                    onrack += 1
        print(f"  t={t:>3}s  total={tot:>2}  on-rack={onrack:>2}  confs={confs}", flush=True)
print("\nPROBE DONE")
