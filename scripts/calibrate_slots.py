"""Calibrate per-slot rail positions for ALL Rack (CAM 04).

Takes a frame where the main dumbbell rack is FULL, detects the dumbbells
on the main rack, projects their centres onto the rail axis, sorts them,
and writes the 32 slot boundaries (midpoints between adjacent centres)
to slots.json.

The rail axis and the rack/mirror polygons are calibrated in native
2560x1440 CAM 04 coords; they are scaled to the video's actual
resolution (test.webm is 1680x1050), exactly like analyze_segment.py.

Usage:
    .venv/bin/python scripts/calibrate_slots.py "test-clips/test.webm" \
        --t-seconds 10 --out slots-test-webm.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_config import load_calibration  # noqa: E402

BASE = Path(__file__).resolve().parent.parent

# Native 2560x1440. Saved calibration overrides these; otherwise the
# historical hardcoded rail and rack are used.
_CAL = load_calibration()
RAIL_START = np.array(_CAL["railNear"], dtype=np.float64)
RAIL_END = np.array(_CAL["railFar"], dtype=np.float64)
RACK_MAIN = np.array(_CAL["rack"], dtype=np.int32)


def _scale_poly(poly, sx, sy):
    return (poly.astype(np.float64) * [sx, sy]).astype(np.int32)


def project_to_rail(cx, cy, start, end):
    """Project a point onto the rail axis -> scalar t in [0,1]."""
    p = np.array([cx, cy], dtype=np.float64)
    d = end - start
    denom = float(np.dot(d, d))
    if denom == 0:
        return 0.0
    return float(np.dot(p - start, d) / denom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--t-seconds", type=float, default=10.0,
                    help="timestamp (s) of the full-rack frame to calibrate from")
    ap.add_argument("--out", default="slots.json")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    vpath = Path(args.video)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        print(f"cannot open {vpath}", file=sys.stderr)
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    vh = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    sx, sy = vw / 2560.0, vh / 1440.0
    rail_start = RAIL_START * [sx, sy]
    rail_end = RAIL_END * [sx, sy]
    rack_main = _scale_poly(RACK_MAIN, sx, sy)
    print(f"video {int(vw)}x{int(vh)} fps={fps:.2f} "
          f"rail {rail_start} -> {rail_end}", flush=True)

    fidx = int(args.t_seconds * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print(f"cannot read frame at {args.t_seconds}s", file=sys.stderr)
        sys.exit(1)

    print("loading cam04cctv-v1...", flush=True)
    cctv = YOLO(str(BASE / "weights" / "cam04cctv-v1.onnx"))
    r1 = cctv.predict(frame, conf=args.conf, imgsz=960, verbose=False)[0]
    centres = []
    for b in r1.boxes:
        if r1.names[int(b.cls.item())] != "dumbbell":
            continue
        x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if cv2.pointPolygonTest(rack_main, (cx, cy), False) >= 0:
            centres.append((cx, cy))
    print(f"main-rack dumbbells on frame t={args.t_seconds}s: {len(centres)}",
          flush=True)
    if len(centres) < 10:
        print("too few dumbbells for calibration — pick another timestamp",
              file=sys.stderr)
        sys.exit(1)

    ts = sorted(project_to_rail(cx, cy, rail_start, rail_end)
                for (cx, cy) in centres)
    # Slot boundaries: midpoints between adjacent centres, clamped to [0,1].
    bounds = [0.0]
    for a, b in zip(ts, ts[1:]):
        bounds.append((a + b) / 2.0)
    bounds.append(1.0)
    slots = []
    for i in range(len(ts)):
        slots.append({"slot": i, "centre_t": round(ts[i], 4),
                      "lo": round(bounds[i], 4), "hi": round(bounds[i + 1], 4)})
    out = {
        "video": str(vpath),
        "t_seconds": args.t_seconds,
        "frame_size": [int(vw), int(vh)],
        "rail_start": [float(rail_start[0]), float(rail_start[1])],
        "rail_end": [float(rail_end[0]), float(rail_end[1])],
        "n_slots": len(slots),
        "slots": slots,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"calibrated {len(slots)} slots -> {args.out}", flush=True)
    print(f"t range: {ts[0]:.3f} .. {ts[-1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
