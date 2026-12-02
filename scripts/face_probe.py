#!/usr/bin/env python3
"""Face-detection feasibility probe on the CAM 04 2-min clip.

Uses OpenCV YuNet. Samples a frame every 10 s, reports per-frame face count,
box sizes (px on the 2560x1440 frame) and scores. Saves annotated frames.
Answers: are faces on this CCTV big/clear enough for face recognition?
"""
import json
from pathlib import Path

import cv2

BASE = Path.home() / "workspace" / "all-rack"
OUT = BASE / "outputs" / "face-probe"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"
MODEL = BASE / "models" / "face_detection_yunet_2023mar.onnx"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    det = cv2.FaceDetectorYN_create(str(MODEL), "", (320, 320), 0.5, 0.3, 5000)
    cap = cv2.VideoCapture(str(CLIP))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
    step = max(1, int(round(src_fps * 10)))
    fidx = 0
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % step != 0:
            fidx += 1
            continue
        t = fidx / src_fps
        h, w = frame.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(frame)
        dets = []
        if faces is not None:
            for f in faces:
                x, y, fw, fh = [float(v) for v in f[:4]]
                conf = float(f[14])
                dets.append({"x": round(x), "y": round(y), "w": round(fw),
                             "h": round(fh), "conf": round(conf, 2)})
        rows.append({"t": round(t, 1), "n_faces": len(dets), "faces": dets})
        ann = frame.copy()
        for d in dets:
            cv2.rectangle(ann, (d["x"], d["y"]),
                          (d["x"] + d["w"], d["y"] + d["h"]), (0, 255, 0), 2)
            cv2.putText(ann, f"face {d['conf']}", (d["x"], max(15, d["y"] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imwrite(str(OUT / f"face_t{int(t):03d}s.jpg"), ann,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        fidx += 1
    cap.release()
    summary = {
        "sampled_frames": len(rows),
        "frames_with_face": sum(1 for r in rows if r["n_faces"] > 0),
        "total_faces": sum(r["n_faces"] for r in rows),
        "faces_per_frame": [r["n_faces"] for r in rows],
        "all_widths": sorted(f["w"] for r in rows for f in r["faces"]),
        "rows": rows,
    }
    with open(OUT / "face_probe.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
