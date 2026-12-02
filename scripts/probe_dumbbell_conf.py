#!/usr/bin/env python3
"""Probe dumbbell-v3 ONNX at several conf thresholds on sample CAM 04 frames.

Counts total 'dumbbell' boxes and boxes whose centre falls in the rack
regions (main right-wall rack + centre A-frame rack), to see whether
lowering conf lights up the rack dumbbells.
"""
import cv2
from ultralytics import YOLO
from pathlib import Path

BASE = Path.home() / "workspace" / "all-rack"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

# rack regions (x0,y0,x1,y1) in the 1280x720 frame, measured from renders
RACK_MAIN = (1000, 180, 1280, 720)    # right-wall rack, two tiers
RACK_CENTER = (420, 320, 670, 530)    # centre yellow A-frame rack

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
print(f"loaded {len(frames)} frames, src_fps={src_fps:.1f}", flush=True)

for conf in (0.25, 0.10, 0.05):
    print(f"\n=== conf={conf} imgsz=1280 ===", flush=True)
    for t, f in sorted(frames.items()):
        res = model.predict(f, conf=conf, imgsz=1280, verbose=False)[0]
        tot = 0
        onrack = 0
        confs = []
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
