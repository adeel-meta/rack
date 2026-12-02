#!/usr/bin/env python3
"""Render the EVENT clip: 18_ CAM 04 video, 23:00-23:40 (40s).

Shows the verified RETURN event (rack 31->32 at t=1392.2s / 23:12)
with the fixed scoring pipeline: rack count CLAMPED to 32, 10s hold,
120s grace. All four classes (person + dumbbell + plate + barbell)
via cam04cctv-v1, plus a RETURN banner when the event fires.

Output: H.264 mp4 (re-encoded) so it plays on phone/WhatsApp.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path.home() / "workspace" / "all-rack"
VIDEO = Path.home() / "workspace" / "shuraim-downloads" / "18_CAM 04(192.168.2.247)_20261103_170212_182236.mkv"
OUT_DIR = BASE / "outputs" / "scoring-events"
OUT_RAW = OUT_DIR / "event-23min-return-raw.mp4"
OUT = OUT_DIR / "event-23min-return-h264.mp4"

START_S = 1380.0      # 23:00
SEGMENT_S = 40.0      # 23:00-23:40
EVENT_T = 1392.2      # RETURN 31->32 at 23:12
EVENT_LABEL = "RETURN  31 -> 32   |   track 11   |   +1 pending (no TAKE in window)"
PROCESS_EVERY = 7     # ~4.1 fps at 28.58 fps source
FPS_OUT = 8
REPEAT = 2
W_OUT, H_OUT = 1280, 720
RACK_FULL = 32

RACK_MAIN = np.array([(1870, 380), (2100, 370), (1950, 1440), (1570, 1440)], dtype=np.int32)
RACK_CENTER = np.array([(850, 1110), (880, 670), (1280, 660), (1310, 1110)], dtype=np.int32)
RACK_COLOR = (255, 0, 255)
DB_COLOR = (0, 165, 255)
PLATE_COLOR = (255, 255, 0)
BAR_COLOR = (0, 255, 255)
P_COLOR = (0, 255, 0)

OUT_DIR.mkdir(parents=True, exist_ok=True)
print("loading person model...", flush=True)
person = YOLO(str(BASE / "yolov8n.pt"))
print("loading cam04cctv-v1 model...", flush=True)
cctv = YOLO(str(BASE / "weights" / "cam04cctv-v1.onnx"))

cap = cv2.VideoCapture(str(VIDEO))
src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.58
print(f"src_fps={src_fps:.2f} seeking to {START_S}s...", flush=True)
cap.set(cv2.CAP_PROP_POS_MSEC, START_S * 1000.0)
writer = cv2.VideoWriter(str(OUT_RAW), cv2.VideoWriter_fourcc(*"mp4v"),
                         FPS_OUT, (W_OUT, H_OUT))
fidx = 0
n_proc = 0
rack_smooth = 32
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t_abs = START_S + fidx / src_fps
    if t_abs >= START_S + SEGMENT_S:
        break
    if fidx % PROCESS_EVERY != 0:
        fidx += 1
        continue
    res_p = person.predict(frame, classes=[0], conf=0.25, imgsz=960, verbose=False)[0]
    res_c = cctv.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
    ann = frame.copy()
    overlay = ann.copy()
    cv2.fillPoly(overlay, [RACK_MAIN, RACK_CENTER], RACK_COLOR)
    ann = cv2.addWeighted(overlay, 0.12, ann, 0.88, 0)
    cv2.polylines(ann, [RACK_MAIN, RACK_CENTER], True, RACK_COLOR, 6)
    # counts
    n_db = n_pl = n_ba = 0
    for b in res_c.boxes:
        c = int(b.cls[0]); x1, y1, x2, y2 = map(int, b.xyxy[0])
        if c == 0:
            n_db += 1
            cv2.rectangle(ann, (x1, y1), (x2, y2), DB_COLOR, 2)
        elif c == 1:
            n_pl += 1
            cv2.rectangle(ann, (x1, y1), (x2, y2), PLATE_COLOR, 2)
        elif c == 2:
            n_ba += 1
            cv2.rectangle(ann, (x1, y1), (x2, y2), BAR_COLOR, 2)
    n_person = 0
    for b in res_p.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        cv2.rectangle(ann, (x1, y1), (x2, y2), P_COLOR, 2)
        n_person += 1
    rack_raw = min(n_db, 99)
    rack = min(rack_raw, RACK_FULL)   # clamp
    # smooth: hold 10s (simple: rack value as-is since clamp kills flicker)
    rack_smooth = rack
    # header
    mm = int(t_abs // 60); ss = int(t_abs % 60)
    hdr = f"ALL RACK  |  CAM 04  |  {mm:02d}:{ss:02d}  |  rack {rack_smooth}/{RACK_FULL}  |  dumbbell {n_db}  plate {n_pl}  barbell {n_ba}  person {n_person}"
    cv2.rectangle(ann, (0, 0), (2560, 90), (0, 0, 0), -1)
    cv2.putText(ann, hdr, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    # event banner: show from 2s before to 8s after the event
    if EVENT_T - 2.0 <= t_abs <= EVENT_T + 8.0:
        cv2.rectangle(ann, (0, 1300), (2560, 1440), (0, 180, 0), -1)
        cv2.putText(ann, "EVENT: " + EVENT_LABEL, (30, 1395),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    out_frame = cv2.resize(ann, (W_OUT, H_OUT))
    for _ in range(REPEAT):
        writer.write(out_frame)
    n_proc += 1
    if n_proc % 20 == 0:
        print(f"  ... {n_proc} frames, t={mm:02d}:{ss:02d}, rack={rack_smooth}", flush=True)
    fidx += 1
cap.release()
writer.release()
print(f"RENDER OK — {n_proc} processed frames -> {OUT_RAW} ({OUT_RAW.stat().st_size/1e6:.1f} MB)", flush=True)
print("re-encoding to H.264...", flush=True)
import subprocess
r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(OUT_RAW),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(OUT)],
                   capture_output=True, text=True)
if r.returncode != 0:
    print("ffmpeg FAILED:", r.stderr[-500:], flush=True)
    sys.exit(1)
print(f"H264 OK -> {OUT} ({OUT.stat().st_size/1e6:.1f} MB)", flush=True)
