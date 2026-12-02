#!/usr/bin/env python3
"""Render v2 of the dumbbell-detection demo video (Friday office demo).

Fixes vs v1 (user: rack dumbbells not visible):
- Rack is stationary, so draw it as a FIXED ROI zone (SOW design: racks are
  fixed ROI polygons, never a YOLO class): main right-wall rack + centre
  A-frame rack, magenta outline + translucent fill + RACK label.
- Dumbbell boxes were thin + rendered BLUE (v1 used (255,165,0) which is
  blue in cv2 BGR). Now proper ORANGE (0,165,255) BGR, thickness 6, big
  labels. Note: v1 drew on the 2560x1440 native frame then downscaled 2x,
  so its thickness-3 lines became ~1.5px in the 720p output (invisible on
  a phone). All sizes here are doubled to survive the downscale.
- Same inference as v1 (sequential read, native frame, person yolov8n
  conf 0.25 imgsz 960, dumbbell v3 ONNX conf 0.25 imgsz 960): the conf
  probe proved lowering conf to 0.05 does NOT light up the rack (on-rack
  boxes stay 0-6, mostly low-conf noise), so 0.25 stays.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path.home() / "workspace" / "all-rack"
OUT = BASE / "outputs" / "dumbbell-demo" / "allrack-cam04-dumbbell-demo-v3.mp4"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

SEGMENT_S = 60.0
PROCESS_EVERY = 14          # ~2 fps at 30 fps source
FPS_OUT = 10
REPEAT = 5
W_OUT, H_OUT = 1280, 720

# Rack ROIs in NATIVE 2560x1440 coords. v2's main-rack polygon sat on the
# orange mural wall (user's screenshot correction, verified on a crop of
# the clean frame + visual grounding): the dumbbell rows are FURTHER LEFT
# and run diagonally — upper rows x~1870-2100, lower chrome rows x~1570-1950.
RACK_MAIN = np.array([(1870, 380), (2100, 370), (1950, 1440), (1570, 1440)],
                     dtype=np.int32)
RACK_CENTER = np.array([(850, 1110), (880, 670), (1280, 660), (1310, 1110)],
                       dtype=np.int32)
RACK_COLOR = (255, 0, 255)   # magenta in BGR
DB_COLOR = (0, 165, 255)     # orange in BGR (v1's (255,165,0) was blue)
P_COLOR = (0, 255, 0)        # green

OUT.parent.mkdir(parents=True, exist_ok=True)
print("loading person model...", flush=True)
person = YOLO(str(BASE / "yolov8n.pt"))
print("loading dumbbell model...", flush=True)
dumbbell = YOLO(str(BASE / "weights" / "dumbbell-v3.onnx"))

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
    res_d = dumbbell.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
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
    # --- dumbbells (class 'dumbbell' only) ---
    n_db = 0
    if res_d.boxes is not None:
        for b in res_d.boxes:
            if res_d.names[int(b.cls.item())] != "dumbbell":
                continue
            x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
            conf = float(b.conf.item())
            cv2.rectangle(ann, (x0, y0), (x1, y1), DB_COLOR, 6)
            cv2.putText(ann, f"Dumbbell {conf:.2f}", (x0, max(60, y0 - 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, DB_COLOR, 3)
            n_db += 1
    # --- header (black bar + big white text) ---
    cv2.rectangle(ann, (0, 0), (2560, 110), (0, 0, 0), -1)
    cv2.putText(ann, f"t={t:.1f}s  Dumbbells: {n_db}  Persons: {n_person}",
                (40, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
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
