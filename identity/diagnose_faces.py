"""Diagnose why identity_pipeline found 0 faces in test.webm.
Samples frames across the clip, runs YuNet, and reports EVERY detection
before the quality gates (width / conf / frontal), so we can tell apart:
  (a) no faces visible at all (backs to camera / out of frame),
  (b) faces present but too small (<40px) or not frontal,
  (c) YuNet itself finding nothing.
Usage: ALLRACK_CLIP=/home/waisf/Videos/Screencasts/test.webm .venv/bin/python diagnose_faces.py
"""
import os
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent
CLIP = Path(os.environ.get("ALLRACK_CLIP", "/home/waisf/Videos/Screencasts/test.webm"))
YUNET = BASE / "models" / "face_detection_yunet_2023mar.onnx"
TIMES = [5, 28, 40, 60, 90, 120, 150, 180, 210]

def face_is_frontal(f):
    # Same rule as identity_pipeline.py: both eyes inside the box,
    # well separated, roughly level.
    x, y, w, h = [float(v) for v in f[:4]]
    lx, ly, rx, ry = [float(v) for v in f[4:8]]
    if not (x <= lx <= x + w and x <= rx <= x + w):
        return False
    if abs(lx - rx) < w * 0.25:
        return False
    if abs(ly - ry) > h * 0.25:
        return False
    return True

def main():
    yunet = cv2.FaceDetectorYN_create(str(YUNET), "", (320, 320), 0.5, 0.3, 5000)
    cap = cv2.VideoCapture(str(CLIP))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"clip: {CLIP}  fps={fps:.1f}  {W}x{H}")
    yunet.setInputSize((W, H))
    for t in TIMES:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            print(f"t={t}s: could not read frame")
            continue
        _, faces = yunet.detect(frame)
        n = 0 if faces is None else len(faces)
        print(f"t={t}s: YuNet raw detections = {n}")
        if faces is not None:
            for f in faces:
                fx, fy, fw, fh = [float(v) for v in f[:4]]
                conf = float(f[14])
                frontal = face_is_frontal(f)
                gate = "PASS" if (fw >= 40 and conf >= 0.6 and frontal) else "REJECT"
                print(f"   face w={fw:.0f} h={fh:.0f} conf={conf:.2f} "
                      f"frontal={frontal} -> {gate}")
    cap.release()

if __name__ == "__main__":
    main()
