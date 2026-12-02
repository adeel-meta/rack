#!/usr/bin/env python3
"""Enroll members' APPEARANCE (body/clothes) embeddings for ALL Rack.

The rack camera is too far for faces (9-41px in test.webm), so face
recognition cannot identify members there. Appearance ReID uses the
person's whole body / clothing instead, which works at distance.

Reads the member photos in identity/member_photos/ (the same 8 photos
used for face enrollment), finds the person in each photo with YOLO,
and extracts an appearance embedding with the yolo26n-reid model
(the same model reid_pipeline.py uses for track merging, threshold 0.6).

Writes identity/appearance_gallery.json:
  [{id, name, photo, person_box, person_detected, emb: [floats]}]

Caveat: appearance is OUTFIT-dependent. It matches when the member wears
the same (or very similar) clothes as the enrollment photo. If they
change clothes, appearance will not match — face (when close enough)
is the stable-across-days signal. That is why the pipeline keeps BOTH:
face OR appearance can lock the member name, whichever matches first.

Usage (on the PC, from the project root):
  .venv/bin/python identity/enroll_appearance.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.utils.reid import ReID

BASE = Path(__file__).resolve().parent.parent
IDENTITY_DIR = BASE / "identity"
PHOTOS = IDENTITY_DIR / "member_photos"
REID_MODEL = BASE / "models" / "yolo26n-reid.onnx"
YOLO_MODEL = BASE / "yolov8n.pt"
OUT = IDENTITY_DIR / "appearance_gallery.json"

# filename stem -> (member id, display name) — same ids as the console DB.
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


def main():
    yolo = YOLO(str(YOLO_MODEL))
    reid = ReID(str(REID_MODEL))
    gallery = []
    for stem, (mid, name) in sorted(MEMBERS.items(), key=lambda kv: kv[1][0]):
        photo = None
        for ext in (".jpg", ".jpeg", ".png"):
            p = PHOTOS / (stem + ext)
            if p.is_file():
                photo = p
                break
        if photo is None:
            print(f"{name}: NO PHOTO in {PHOTOS}")
            continue
        img = cv2.imread(str(photo))
        if img is None:
            print(f"{name}: could not read {photo}")
            continue
        H, W = img.shape[:2]
        # Find the person box; fall back to the whole image (headshot).
        res = yolo.predict(img, classes=[0], conf=0.25, imgsz=640,
                           verbose=False)[0]
        box = None
        if res.boxes is not None and len(res.boxes) > 0:
            areas = []
            for b in res.boxes:
                x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
                areas.append(((x1 - x0) * (y1 - y0), (x0, y0, x1, y1)))
            areas.sort(reverse=True)
            box = areas[0][1]
        if box is None:
            box = (0.0, 0.0, float(W), float(H))
            detected = False
        else:
            detected = True
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = x1 - x0, y1 - y0
        dets = np.array([[cx, cy, w, h]], dtype=np.float32)
        embs = reid(img, dets)
        if embs is None or len(embs) == 0 or embs[0] is None:
            print(f"{name}: ReID returned no embedding (box {box})")
            continue
        emb = np.asarray(embs[0], dtype=np.float32).flatten()
        n = float(np.linalg.norm(emb))
        if n < 1e-9:
            print(f"{name}: zero-norm embedding, skipping")
            continue
        emb = emb / n
        gallery.append({
            "id": mid,
            "name": name,
            "photo": photo.name,
            "person_detected": detected,
            "person_box": [round(float(v), 1) for v in box],
            "box_w": round(float(w), 1),
            "box_h": round(float(h), 1),
            "emb_dim": int(emb.shape[0]),
            "emb": [round(float(v), 6) for v in emb],
        })
        print(f"{name}: enrolled (person_detected={detected}, "
              f"box {w:.0f}x{h:.0f}, emb_dim={emb.shape[0]})")
    OUT.write_text(json.dumps(gallery, indent=1))
    print(f"wrote {OUT} with {len(gallery)} members")


if __name__ == "__main__":
    main()
