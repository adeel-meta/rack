#!/usr/bin/env python3
"""Enroll gym members from portrait photos into the SFace face gallery.

Reads identity/member_photos/*.jpg, detects the (single) face with YuNet,
computes an SFace embedding, and writes identity/member_gallery.json:
  { "members": [ { "id", "name", "photo", "face_w", "face_h", "conf",
                    "quality": "full"|"small", "embedding": [128 floats] } ] }
Enrollment uses a lower face-width floor (25px) than the live-video gate
(40px): these are known portraits, not video noise. Small faces are flagged
quality="small" so matching can treat them with care. Also saves the aligned
face crop (<stem>_face.jpg) next to the photo for a visual check.
"""
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent.parent
PHOTOS = BASE / "identity" / "member_photos"
YUNET = BASE / "models" / "face_detection_yunet_2023mar.onnx"
SFACE = BASE / "models" / "face_recognition_sface_2021dec.onnx"
OUT = BASE / "identity" / "member_gallery.json"

# filename stem -> (member id, display name). Ids 11-17 match the hosted
# console; R Cariel is new -> 18.
MEMBERS = {
    "D Rakowsku": (11, "D. Rakowsku"),
    "E Goncalves": (12, "E. Goncalves"),
    "B Marcellus": (13, "B. Marcellus"),
    "K Montoya": (14, "K. Montoya"),
    "C Quintero": (15, "C. Quintero"),
    "C Miremont": (16, "C. Miremont"),
    "F Manunta": (17, "F. Manunta"),
    "R Cariel": (18, "R. Cariel"),
}
ENROLL_MIN_W = 25


def frontal(f):
    x, y, w, h = [float(v) for v in f[:4]]
    le = (float(f[4]), float(f[5]))
    re_ = (float(f[6]), float(f[7]))
    nose = (float(f[8]), float(f[9]))
    if not (x <= le[0] <= x + w and x <= re_[0] <= x + w):
        return False
    if abs(le[1] - re_[1]) > 0.35 * h:
        return False
    if abs(le[0] - re_[0]) < 0.25 * w:
        return False
    if not (x <= nose[0] <= x + w):
        return False
    return True


def main():
    det = cv2.FaceDetectorYN_create(str(YUNET), "", (320, 320), 0.5, 0.3, 5000)
    sface = cv2.FaceRecognizerSF_create(str(SFACE), "")
    out = []
    for photo in sorted(PHOTOS.glob("*.jpg")):
        stem = photo.stem
        if stem.endswith("_face"):
            continue
        if stem not in MEMBERS:
            print(f"SKIP {photo.name}: no member mapping")
            continue
        mid, name = MEMBERS[stem]
        img = cv2.imread(str(photo))
        if img is None:
            print(f"FAIL {name}: unreadable")
            continue
        H, W = img.shape[:2]
        det.setInputSize((W, H))
        _, faces = det.detect(img)
        if faces is None or len(faces) == 0:
            print(f"FAIL {name}: no face")
            continue
        f = max(faces, key=lambda z: float(z[2]) * float(z[3]))
        x, y, w, h = [float(v) for v in f[:4]]
        conf = float(f[14])
        if w < ENROLL_MIN_W or conf < 0.6 or not frontal(f):
            print(f"FAIL {name}: face {int(w)}x{int(h)} conf={conf:.2f} "
                  f"frontal={frontal(f)} (below enroll gate)")
            continue
        aligned = sface.alignCrop(img, f)
        emb = sface.feature(aligned).flatten().astype(np.float32)
        cv2.imwrite(str(PHOTOS / f"{stem}_face.jpg"), aligned,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        out.append({
            "id": mid, "name": name, "photo": photo.name,
            "face_w": int(w), "face_h": int(h), "conf": round(conf, 2),
            "quality": "full" if w >= 40 else "small",
            "embedding": [round(float(v), 6) for v in emb],
        })
        q = "full" if w >= 40 else "small"
        print("OK " + name + ": face " + str(int(w)) + "x" + str(int(h)) +
              " conf=" + str(round(conf, 2)) + " quality=" + q)
    OUT.write_text(json.dumps({"members": out}, indent=2))
    print(f"wrote {OUT} ({len(out)} members)")


if __name__ == "__main__":
    main()
