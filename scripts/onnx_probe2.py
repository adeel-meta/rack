#!/usr/bin/env python3
"""Refined ONNX probe: per-column stats of the (1, 300, 6) outputs.

Columns are expected to be (x1, y1, x2, y2, conf, class). Prints the conf
column (col 4) distribution and the top rows by conf for each model, on the
same t=30s CAM 04 frame. Also respects each model's fixed input size
(barbell expects 512x512, others 640x640).
"""
import numpy as np
import cv2
import onnxruntime as ort
from pathlib import Path

BASE = Path.home() / "workspace" / "all-rack"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

FILES = {
    "dumbbell-v3 (control)": BASE / "weights" / "dumbbell-v3.onnx",
    "plates-v1": BASE / "weights" / "plates-v1.onnx",
    "barbell-v1": BASE / "weights" / "barbell-v1.onnx",
}

cap = cv2.VideoCapture(str(CLIP))
cap.set(cv2.CAP_PROP_POS_FRAMES, 840)  # ~t=30s
ok, frame = cap.read()
cap.release()
assert ok, "could not read frame"

for name, path in FILES.items():
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    _, _, ih, iw = [int(d) if isinstance(d, int) else 640 for d in in_meta.shape]
    img = cv2.resize(frame, (iw, ih))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(img, (2, 0, 1))[None, ...]
    out = sess.run(None, {in_meta.name: inp})[0][0]  # (300, 6)
    print(f"=== {name} (input {iw}x{ih}) ===")
    for c in range(6):
        col = out[:, c]
        print(f"  col{c}: min={col.min():.3f} max={col.max():.3f} mean={col.mean():.3f}")
    conf = out[:, 4]
    print(f"  conf>0.5: {(conf > 0.5).sum()}  conf>0.25: {(conf > 0.25).sum()}  "
          f"conf>0.10: {(conf > 0.10).sum()}  conf>0.01: {(conf > 0.01).sum()}")
    top = out[np.argsort(-conf)[:5]]
    print("  top-5 rows (x1,y1,x2,y2,conf,class):")
    for r in top:
        print(f"    {np.round(r, 2)}")
