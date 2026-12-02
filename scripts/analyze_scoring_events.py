#!/usr/bin/env python3
"""ALL Rack — scoring event analysis on the full 2-min CAM 04 clip.

Answers: do scoring events (+1 return / -1 missing) actually fire?

Pipeline:
  person  -> yolov8n + BoT-SORT (botsort_reid.yaml, ReID embeddings)
  dumbbell-> weights/cam04cctv-v1.onnx (retrained, 3 classes; dumbbell only)
  rack    -> fixed ROI polygons (RACK_MAIN + RACK_CENTER, native 2560x1440)

Event detector (slot state machine, simplified):
  * rack_count(t) = dumbbells whose centre falls inside a rack polygon.
  * Smooth with a rolling median (window 5 sampled frames) to kill
    detection flicker.
  * A sustained drop (>=1, holds >=3 frames) = TAKE.
  * A sustained rise (>=1, holds >=3 frames) = RETURN.
  * Attribute to the person track nearest the rack at the event time
    (or carrying a dumbbell). None nearby -> INCONCLUSIVE (unattributed).
  * RETURN within grace (300s) of its TAKE -> +1. A TAKE with no RETURN
    by clip end is PENDING (would become MISSING -1 if grace expires
    unreturned). No demo/fake events — only what the video shows.

Outputs (outputs/scoring-events/):
  per_frame.csv   t, rack_count_raw, rack_count_smooth, persons, carrying
  events.json     detected events + per-identity scores + summary
"""
import csv
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path.home() / "workspace" / "all-rack"
IDENTITY_DIR = BASE / "identity"
OUT = BASE / "outputs" / "scoring-events"
CLIP = BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4"
TRACKER = IDENTITY_DIR / "botsort_reid.yaml"
CCTV = BASE / "weights" / "cam04cctv-v1.onnx"

PROCESS_EVERY = 6        # ~4.7 fps at 28 fps source
CONF = 0.25
IMGSZ = 960
SMOOTH_WIN = 5           # rolling median window (sampled frames)
HOLD_FRAMES = 3          # a level change must hold this many frames
GRACE_SECONDS = 300      # user rule 2026-11-30 (was 120 placeholder); the live value comes from scoring.py

# Rack ROIs in NATIVE 2560x1440 coords (same as the V3 render, verified).
RACK_MAIN = np.array([(1870, 380), (2100, 370), (1950, 1440), (1570, 1440)],
                     dtype=np.int32)
RACK_CENTER = np.array([(850, 1110), (880, 670), (1280, 660), (1310, 1110)],
                       dtype=np.int32)


def in_rack(cx, cy):
    """True if point (cx, cy) is inside either rack polygon."""
    for poly in (RACK_MAIN, RACK_CENTER):
        if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
            return True
    return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("loading person tracker (yolov8n + BoT-SORT/ReID)...", flush=True)
    yolo = YOLO(str(BASE / "yolov8n.pt"))
    print("loading cam04cctv-v1 model...", flush=True)
    cctv = YOLO(str(CCTV))

    cap = cv2.VideoCapture(str(CLIP))
    if not cap.isOpened():
        print(f"cannot open clip {CLIP}", file=sys.stderr)
        sys.exit(2)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"clip: {CLIP.name} fps={src_fps:.2f} frames={total} "
          f"duration={total / src_fps:.1f}s", flush=True)

    rows = []            # per sampled frame
    fidx = 0
    sampled = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % PROCESS_EVERY != 0:
            fidx += 1
            continue
        t = fidx / src_fps
        H, W = frame.shape[:2]

        # --- persons (tracked) ---
        res_p = yolo.track(frame, persist=True, tracker=str(TRACKER),
                           classes=[0], conf=CONF, imgsz=IMGSZ, verbose=False)
        persons = []     # (tid, x0, y0, x1, y1, cx, cy)
        boxes = res_p[0].boxes
        if boxes is not None and boxes.id is not None:
            for xyxy, tid in zip(boxes.xyxy.tolist(), boxes.id.tolist()):
                x0, y0, x1, y1 = [float(v) for v in xyxy]
                persons.append((int(tid), x0, y0, x1, y1,
                                (x0 + x1) / 2, (y0 + y1) / 2))

        # --- dumbbells (v1 model) ---
        res_c = cctv.predict(frame, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
        db_centers = []  # (cx, cy) of dumbbells
        for b in res_c.boxes:
            if res_c.names[int(b.cls.item())] != "dumbbell":
                continue
            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
            db_centers.append(((x0 + x1) / 2, (y0 + y1) / 2))

        rack_n = sum(1 for (cx, cy) in db_centers if in_rack(cx, cy))
        # carrying: a dumbbell centre inside a person box
        carrying = []
        for (tid, x0, y0, x1, y1, _cx, _cy) in persons:
            if any(x0 <= cx <= x1 and y0 <= cy <= y1 for (cx, cy) in db_centers):
                carrying.append(tid)
        rows.append({"t": round(t, 2), "rack": rack_n,
                     "persons": len(persons), "carrying": carrying,
                     "person_boxes": persons, "db": len(db_centers)})
        sampled += 1
        if sampled % 50 == 0:
            print(f"  ... {sampled} sampled frames, t={t:.0f}s, rack={rack_n}",
                  flush=True)
        fidx += 1
    cap.release()
    print(f"processed {sampled} sampled frames", flush=True)

    # --- smooth the rack count (rolling median) ---
    raw = [r["rack"] for r in rows]
    smooth = []
    for i in range(len(raw)):
        lo = max(0, i - SMOOTH_WIN // 2)
        hi = min(len(raw), i + SMOOTH_WIN // 2 + 1)
        smooth.append(int(np.median(raw[lo:hi])))
    for r, s in zip(rows, smooth):
        r["rack_smooth"] = s

    # --- event detection: sustained level changes ---
    events = []
    i = 1
    while i < len(rows):
        prev, cur = smooth[i - 1], smooth[i]
        if cur == prev:
            i += 1
            continue
        # the new level must hold for HOLD_FRAMES sampled frames
        hold = 0
        for j in range(i, min(len(rows), i + HOLD_FRAMES)):
            if smooth[j] == cur:
                hold += 1
            else:
                break
        if hold < HOLD_FRAMES:
            i += 1
            continue
        delta = cur - prev
        kind = "RETURN" if delta > 0 else "TAKE"
        t_ev = rows[i]["t"]
        # attribute: nearest person to the rack at the event frame
        # (prefer a carrying person, else the closest person box centre
        # to the rack centre ~ (1700, 900) native)
        frame = rows[i]
        rack_cx, rack_cy = 1700.0, 900.0
        best_tid, best_d = None, None
        for (tid, x0, y0, x1, y1, cx, cy) in frame["person_boxes"]:
            d = ((cx - rack_cx) ** 2 + (cy - rack_cy) ** 2) ** 0.5
            if best_d is None or d < best_d:
                best_d, best_tid = d, tid
        # carrying person wins attribution if present
        if frame["carrying"]:
            best_tid = frame["carrying"][0]
        events.append({
            "kind": kind, "t": t_ev, "delta": delta,
            "rack_before": prev, "rack_after": cur,
            "identity_track": best_tid,
            "attributed": best_tid is not None,
            "carrying_tracks": frame["carrying"],
        })
        i += HOLD_FRAMES
    print(f"detected {len(events)} sustained rack events", flush=True)

    # --- scoring: pair TAKE -> RETURN within grace; unresolved TAKE = PENDING ---
    sys.path.insert(0, str(IDENTITY_DIR))
    from scoring import IdentityScore, GRACE_SECONDS as GRACE

    scores = {}          # track id -> IdentityScore
    open_takes = []      # TAKE events awaiting a RETURN
    applied = []         # applied scoring events (audit)
    inconclusive = []
    for ev in events:
        if ev["kind"] == "TAKE":
            open_takes.append(ev)
            continue
        # RETURN: match the oldest open TAKE (any slot — single-rack clip)
        if open_takes:
            take = open_takes.pop(0)
            dt = ev["t"] - take["t"]
            if dt <= GRACE:
                tid = ev["identity_track"] or take["identity_track"]
                if tid is None:
                    inconclusive.append({**ev, "reason": "unattributed return",
                                         "take_t": take["t"]})
                    continue
                sc = scores.setdefault(tid, IdentityScore(f"T{tid}"))
                ok = sc.apply({"kind": "RETURN", "slot": "RACK",
                               "take_id": f"T{take['t']:.1f}",
                               "identity": f"T{tid}", "attributed": True})
                applied.append({"kind": "RETURN", "t": ev["t"],
                                "take_t": take["t"], "dt": round(dt, 1),
                                "identity_track": tid, "score_changed": ok})
            else:
                # grace expired before this return — the take is MISSING
                tid = take["identity_track"]
                if tid is not None:
                    sc = scores.setdefault(tid, IdentityScore(f"T{tid}"))
                    ok = sc.apply({"kind": "MISSING", "slot": "RACK",
                                   "take_id": f"T{take['t']:.1f}",
                                   "identity": f"T{tid}", "attributed": True})
                    applied.append({"kind": "MISSING", "t": take["t"] + GRACE,
                                    "take_t": take["t"], "dt": None,
                                    "identity_track": tid, "score_changed": ok})
                else:
                    inconclusive.append({**take, "reason": "unattributed take"})
        else:
            inconclusive.append({**ev, "reason": "return with no open take"})
    # takes still open at clip end: PENDING (would be MISSING after grace)
    pending = [{"kind": "TAKE", "t": e["t"], "rack_before": e["rack_before"],
                "rack_after": e["rack_after"],
                "identity_track": e["identity_track"],
                "attributed": e["attributed"]} for e in open_takes]

    # --- outputs ---
    with open(OUT / "per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", "rack", "rack_smooth",
                                          "persons", "carrying", "dumbbells"])
        w.writeheader()
        for r in rows:
            w.writerow({"t": r["t"], "rack": r["rack"],
                        "rack_smooth": r["rack_smooth"],
                        "persons": r["persons"],
                        "carrying": ",".join(str(x) for x in r["carrying"]) or "-",
                        "dumbbells": r["db"]})

    summary = {
        "clip": str(CLIP), "src_fps": src_fps,
        "sampled_frames": sampled, "sample_fps": round(src_fps / PROCESS_EVERY, 2),
        "conf": CONF, "imgsz": IMGSZ,
        "model": "cam04cctv-v1.onnx (dumbbell) + yolov8n BoT-SORT/ReID (person)",
        "rack_count": {"min": min(raw), "max": max(raw),
                       "start": raw[0], "end": raw[-1]},
        "events_detected": len(events),
        "events": events,
        "applied_scoring_events": applied,
        "inconclusive": inconclusive,
        "pending_takes": pending,
        "scores": {k: v.to_dict() for k, v in scores.items()},
    }
    with open(OUT / "events.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT / 'per_frame.csv'} and events.json")


if __name__ == "__main__":
    main()
