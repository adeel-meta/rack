#!/usr/bin/env python3
"""Frame extraction for ALL Rack Exp1/Exp2 benchmarks.

Run this the moment the 3 raw client clips arrive. Produces:
  frames/<camera>/uniform/   - 1 fps extraction (full coverage)
  frames/<camera>/diverse/   - stratified N-frame sample for labeling (Exp4)

Usage:
    python extract_frames.py --video /path/to/cam1_raw.mp4 --camera cam1 --fps 1
    python extract_frames.py --video /path/to/cam1_raw.mp4 --camera cam1 --mode diverse --n 300

Requires: opencv-python (pip install opencv-python)
"""

import argparse
import os
import sys

import cv2


def get_video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, total, w, h


def extract_uniform(video_path, out_dir, fps_target=1):
    fps, total, w, h = get_video_info(video_path)
    step = max(1, int(round(fps / fps_target)))
    cap = cv2.VideoCapture(video_path)
    os.makedirs(out_dir, exist_ok=True)
    saved, idx = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t = idx / fps
            cv2.imwrite(os.path.join(out_dir, f"f{idx:06d}_t{t:07.1f}s.jpg"),
                        frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
        idx += 1
    cap.release()
    print(f"[uniform] {saved} frames from {total} ({w}x{h} @ {fps:.1f}fps) -> {out_dir}")
    return saved


def extract_diverse(video_path, out_dir, n=300):
    fps, total, w, h = get_video_info(video_path)
    n = min(n, total)
    indices = [int(i * total / n) for i in range(n)]
    cap = cv2.VideoCapture(video_path)
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for rank, fidx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        t = fidx / fps
        cv2.imwrite(os.path.join(out_dir, f"d{rank:04d}_f{fidx:06d}_t{t:07.1f}s.jpg"),
                    frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved += 1
    cap.release()
    print(f"[diverse] {saved}/{n} frames from {total} ({w}x{h} @ {fps:.1f}fps) -> {out_dir}")
    return saved


def main():
    ap = argparse.ArgumentParser(description="Extract frames for ALL Rack benchmarks")
    ap.add_argument("--video", required=True, help="Path to raw client clip")
    ap.add_argument("--camera", required=True, choices=["cam1", "cam2", "cam3"],
                    help="cam1=dumbbell rack, cam2=secondary rack, cam3=leg press+guided squat")
    ap.add_argument("--mode", default="both", choices=["uniform", "diverse", "both"])
    ap.add_argument("--fps", type=float, default=1.0, help="Uniform extraction fps")
    ap.add_argument("--n", type=int, default=300, help="Diverse sample size")
    ap.add_argument("--out", default="frames", help="Output root dir")
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        sys.exit(f"Video not found: {args.video}")

    base = os.path.join(args.out, args.camera)
    if args.mode in ("uniform", "both"):
        extract_uniform(args.video, os.path.join(base, "uniform"), args.fps)
    if args.mode in ("diverse", "both"):
        extract_diverse(args.video, os.path.join(base, "diverse"), args.n)
    print("Done.")


if __name__ == "__main__":
    main()
