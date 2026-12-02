#!/usr/bin/env python3
"""Probe the raw ONNX outputs of the three Roboflow weights.

Runs one real CAM 04 frame through each ONNX file with onnxruntime directly
(bypassing ultralytics) and prints the raw output tensor stats. Tells us
whether the plates/barbell files are dead (all-zero output) or whether
ultralytics is mis-decoding a live output.
"""
import numpy as np
import cv2
import onnxruntime as ort
from pathlib import Path

BASE = Path.home() / "workspace" / "all-rack"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"

FILES = {
    "dumbbell-v3 (control, works)": BASE / "weights" / "dumbbell-v3.onnx",
    "plates-v1": BASE / "weights" / "plates-v1.onnx",
    "barbell-v1": BASE / "weights" / "barbell-v1.onnx",
}

cap = cv2.VideoCapture(str(CLIP))
cap.set(cv2.CAP_PROP_POS_FRAMES, 840)  # ~t=30s
ok, frame = cap.read()
cap.release()
assert ok, "could not read frame"
# YOLO-style preprocess: resize to 640, BGR->RGB, /255, CHW, batch
img = cv2.resize(frame, (640, 640))
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
inp = np.transpose(img, (2, 0, 1))[None, ...]

for name, path in FILES.items():
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    outs = sess.get_outputs()
    print(f"=== {name} ===")
    print(f"  input: {in_meta.name} {in_meta.shape} {in_meta.type}")
    for o in outs:
        print(f"  output: {o.name} {o.shape} {o.type}")
    res = sess.run(None, {in_meta.name: inp})
    for o, arr in zip(outs, res):
        a = np.asarray(arr, dtype=np.float32)
        print(f"  {o.name}: shape={a.shape} max={a.max():.4f} "
              f"mean={a.mean():.6f} min={a.min():.4f} "
              f"nonzero={int((a != 0).sum())}/{a.size}")
        flat = a.reshape(-1)
        print(f"    top-5 values: {np.sort(flat)[-5:][::-1].round(4)}")
