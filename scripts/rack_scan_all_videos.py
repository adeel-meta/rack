#!/usr/bin/env python3
"""Quick rack-count scan across the 5x ~2GB CAM 04 videos.

Samples 1 frame every 30s, runs cam04cctv-v1 dumbbell detection, counts
dumbbells inside the rack ROI polygons. Goal: find WHICH video(s) have
rack-count changes (take/return activity) so the full scoring analysis
runs on the right one — not the quiet 2-min clip.

Output: per-video rack-count timeline (t, rack, total) to stdout + JSON.
"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path.home() / "workspace" / "all-rack"
VIDEOS = sorted(glob.glob(str(Path.home() / "workspace" / "shuraim-downloads" / "*.mkv")))
VIDEOS = [v for v in VIDEOS if "CAM 04" in v]

RACK_MAIN = np.array([(1870, 380), (2100, 370), (1950, 1440), (1570, 1440)],
                     dtype=np.int32)
RACK_CENTER = np.array([(850, 1110), (880, 670), (1280, 660), (1310, 1110)],
                       dtype=np.int32)


def in_rack(cx, cy):
    for poly in (RACK_MAIN, RACK_CENTER):
        if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
            return True
    return False


def main():
    print("loading cam04cctv-v1 model...", flush=True)
    cctv = YOLO(str(BASE / "weights" / "cam04cctv-v1.onnx"))
    out = {}
    for vpath in VIDEOS:
        name = Path(vpath).name
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            print(f"cannot open {name}", file=sys.stderr)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = total / fps
        step = int(round(fps * 30))  # 1 frame every 30s
        print(f"\n=== {name} ===", flush=True)
        print(f"duration {dur/60:.1f} min, {total} frames, sampling every 30s", flush=True)
        timeline = []
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fidx % step != 0:
                fidx += 1
                continue
            t = fidx / fps
            res = cctv.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
            rack_n = 0
            tot = 0
            for b in res.boxes:
                if res.names[int(b.cls.item())] != "dumbbell":
                    continue
                tot += 1
                x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
                if in_rack((x0 + x1) / 2, (y0 + y1) / 2):
                    rack_n += 1
            timeline.append({"t": round(t, 1), "rack": rack_n, "total": tot})
            fidx += 1
        cap.release()
        racks = [d["rack"] for d in timeline]
        print(f"  samples: {len(timeline)}, rack min={min(racks)} max={max(racks)} "
              f"start={racks[0]} end={racks[-1]}", flush=True)
        # report every change
        prev = None
        for d in timeline:
            if prev is not None and d["rack"] != prev:
                print(f"  CHANGE t={d['t']:.0f}s ({d['t']/60:.1f} min): rack {prev} -> {d['rack']}",
                      flush=True)
            prev = d["rack"]
        out[name] = timeline
    with open(BASE / "outputs" / "scoring-events" / "rack_scan_all_videos.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote outputs/scoring-events/rack_scan_all_videos.json", flush=True)


if __name__ == "__main__":
    main()
