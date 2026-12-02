#!/usr/bin/env python3
"""Person tracking + face auto-zoom prototype on the CAM 04 2-min clip.

Fixes the '66 faces' problem: raw face detections re-count the same 4-5
people in every frame (13 frames x ~5 people = 66). This script:
  1. Tracks persons with ByteTrack -> one persistent ID per person.
  2. Detects faces (YuNet), attaches each to the person track it sits in.
  3. For each track keeps the BEST face and saves it as an auto-zoomed crop
     (face region cropped from the full-res frame + upscaled to 224x224).
  4. Masks the wall-mural painted face (fixed region, top centre).
  5. Flags tracks whose mean position sits in the left-wall mirror strip
     (mirror reflections get tracked as persons).
Output: JSON summary + one zoomed face crop per unique person + annotated frames.
"""
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent.parent  # project root (all-rack)
OUT = BASE / "outputs" / "track-face"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"
MODEL = BASE / "models" / "face_detection_yunet_2023mar.onnx"

# Mural painted face (fixed background, top centre) - ignore faces here.
# Normalised coords (x0, y0, x1, y1) measured on the t=29s frame.
MURAL_ROI = (0.38, 0.0, 0.45, 0.12)
# Left-wall mirror strip (normalised): tracks centred here are likely reflections.
# A saved calibration replaces this with the mirror polygon's bounding box.
MIRROR_STRIP = (0.0, 0.0, 0.16, 0.45)
try:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from calibration_config import CAL_PATH, load_calibration
    if CAL_PATH.is_file():
        _poly = load_calibration()["mirror"]
        _xs = [p[0] / 2560 for p in _poly]
        _ys = [p[1] / 1440 for p in _poly]
        MIRROR_STRIP = (min(_xs), min(_ys), max(_xs), max(_ys))
except Exception:
    pass

PROCESS_EVERY = 12       # ~2.3 fps of the 28 fps clip
FACE_EVERY = 5           # face detect every 5th processed frame (~0.5 fps)
FACE_MIN_W = 20          # ignore faces narrower than this (noise)
FACE_PAD = 0.25          # padding around the face crop for the zoom
ZOOM_SIZE = 224


def in_roi(cx, cy, roi):
    x0, y0, x1, y1 = roi
    return x0 <= cx <= x1 and y0 <= cy <= y1


def zoom_crop(frame, x, y, w, h):
    H, W = frame.shape[:2]
    pad = int(max(w, h) * FACE_PAD)
    x0 = max(0, int(x - pad))
    y0 = max(0, int(y - pad))
    x1 = min(W, int(x + w + pad))
    y1 = min(H, int(y + h + pad))
    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (ZOOM_SIZE, ZOOM_SIZE),
                      interpolation=cv2.INTER_CUBIC)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(BASE / "yolov8n.pt"))
    det = cv2.FaceDetectorYN_create(str(MODEL), "", (320, 320), 0.5, 0.3, 5000)
    cap = cv2.VideoCapture(str(CLIP))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
    tracks = {}   # id -> stats
    fidx = 0
    pidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % PROCESS_EVERY != 0:
            fidx += 1
            continue
        pidx += 1
        t = fidx / src_fps
        H, W = frame.shape[:2]
        res = yolo.track(frame, persist=True, tracker="bytetrack.yaml",
                         classes=[0], conf=0.25, imgsz=960, verbose=False)
        boxes = res[0].boxes
        persons = []
        if boxes is not None and boxes.id is not None:
            for xyxy, tid in zip(boxes.xyxy.tolist(), boxes.id.tolist()):
                x0, y0, x1, y1 = [int(v) for v in xyxy]
                tid = int(tid)
                persons.append({"id": tid, "box": (x0, y0, x1, y1)})
                tr = tracks.setdefault(tid, {"frames": 0, "cx_sum": 0.0,
                                             "cy_sum": 0.0, "best_face_w": 0,
                                             "best_face_conf": 0.0,
                                             "best_t": None})
                tr["frames"] += 1
                tr["cx_sum"] += (x0 + x1) / 2 / W
                tr["cy_sum"] += (y0 + y1) / 2 / H
        if pidx % FACE_EVERY == 0:
            det.setInputSize((W, H))
            _, faces = det.detect(frame)
            if faces is not None:
                for f in faces:
                    fx, fy, fw, fh = [float(v) for v in f[:4]]
                    conf = float(f[14])
                    if fw < FACE_MIN_W:
                        continue
                    cx, cy = (fx + fw / 2) / W, (fy + fh / 2) / H
                    if in_roi(cx, cy, MURAL_ROI):
                        continue
                    for p in persons:
                        x0, y0, x1, y1 = p["box"]
                        if x0 <= fx + fw / 2 <= x1 and y0 <= fy + fh / 2 <= y1:
                            tr = tracks[p["id"]]
                            if fw > tr["best_face_w"]:
                                tr["best_face_w"] = int(fw)
                                tr["best_face_conf"] = round(conf, 2)
                                tr["best_t"] = round(t, 1)
                                zoom = zoom_crop(frame, fx, fy, fw, fh)
                                cv2.imwrite(
                                    str(OUT / f"person_{p['id']:02d}_face.jpg"),
                                    zoom, [cv2.IMWRITE_JPEG_QUALITY, 92])
                            break
        if pidx % 60 == 0:   # annotated frame every ~26 s of video
            ann = frame.copy()
            for p in persons:
                x0, y0, x1, y1 = p["box"]
                cv2.rectangle(ann, (x0, y0), (x1, y1), (255, 0, 0), 2)
                cv2.putText(ann, f"ID {p['id']}", (x0, max(15, y0 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            cv2.imwrite(str(OUT / f"track_t{int(t):03d}s.jpg"), ann,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        fidx += 1
    cap.release()
    out_tracks = {}
    for tid, tr in sorted(tracks.items()):
        mean_cx = tr["cx_sum"] / max(1, tr["frames"])
        mean_cy = tr["cy_sum"] / max(1, tr["frames"])
        out_tracks[str(tid)] = {
            "frames": tr["frames"],
            "mean_pos": [round(mean_cx, 2), round(mean_cy, 2)],
            "mirror_suspect": in_roi(mean_cx, mean_cy, MIRROR_STRIP),
            "best_face_w": tr["best_face_w"],
            "best_face_conf": tr["best_face_conf"],
            "best_t": tr["best_t"],
        }
    summary = {
        "processed_frames": pidx,
        "unique_person_ids": len(tracks),
        "tracks": out_tracks,
    }
    with open(OUT / "track_face.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
