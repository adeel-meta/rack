#!/usr/bin/env python3
"""Exp1/Exp2 on real client/test footage for ALL Rack.

Exp1: yolov8n (COCO) person detection.
Exp2: yolov8n-oiv7 (OpenImages) dumbbell detection.

Usage:
    python run_video_baseline.py --video /path/to/clip.mp4 --label cam1 --fps 2
"""
import argparse
import json
import os
import sys

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="outputs/video_baseline")
    args = ap.parse_args()

    from ultralytics import YOLO

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    step = max(1, int(round(src_fps / args.fps)))

    out_dir = os.path.join(args.out, args.label)
    os.makedirs(out_dir, exist_ok=True)

    model_person = YOLO("yolov8n.pt")
    model_db = YOLO("yolov8n-oiv7.pt")
    db_idx = next((i for i, n in model_db.names.items()
                   if n.lower() == "dumbbell"), None)
    if db_idx is None:
        sys.exit("dumbbell class not found in oiv7 names")

    stats = {"label": args.label, "video": args.video, "frames": []}
    n_person_frames = n_db_frames = 0
    n_frames = saved = 0
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % step == 0:
            t = fidx / src_fps
            rp = model_person.predict(frame, conf=args.conf, verbose=False)[0]
            persons = [b for b in rp.boxes if int(b.cls[0]) == 0]
            rd = model_db.predict(frame, conf=args.conf, verbose=False)[0]
            dbs = [b for b in rd.boxes if int(b.cls[0]) == db_idx]

            pconf = [float(b.conf[0]) for b in persons]
            dconf = [float(b.conf[0]) for b in dbs]
            if persons:
                n_person_frames += 1
            if dbs:
                n_db_frames += 1

            ann = frame.copy()
            for b in persons:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(ann, f"person {float(b.conf[0]):.2f}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            for b in dbs:
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(ann, f"dumbbell {float(b.conf[0]):.2f}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
            cv2.imwrite(os.path.join(out_dir, f"{args.label}_f{fidx:05d}_t{t:05.1f}s.jpg"),
                        ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1
            stats["frames"].append({
                "frame": fidx, "t": round(t, 2),
                "persons": len(persons),
                "person_conf_mean": round(sum(pconf) / len(pconf), 3) if pconf else None,
                "dumbbells": len(dbs),
                "dumbbell_conf_mean": round(sum(dconf) / len(dconf), 3) if dconf else None,
            })
            n_frames += 1
        fidx += 1
    cap.release()

    tot_db = sum(f["dumbbells"] for f in stats["frames"])
    tot_p = sum(f["persons"] for f in stats["frames"])
    stats["summary"] = {
        "n_frames": n_frames,
        "frames_with_person": n_person_frames,
        "person_frame_rate": round(n_person_frames / n_frames, 3) if n_frames else 0,
        "avg_persons_per_frame": round(tot_p / n_frames, 2) if n_frames else 0,
        "frames_with_dumbbell": n_db_frames,
        "dumbbell_frame_rate": round(n_db_frames / n_frames, 3) if n_frames else 0,
        "avg_dumbbells_per_frame": round(tot_db / n_frames, 2) if n_frames else 0,
    }
    with open(os.path.join(out_dir, "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats["summary"], indent=2))
    print(f"annotated frames -> {out_dir}")


if __name__ == "__main__":
    main()
