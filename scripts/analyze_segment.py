#!/usr/bin/env python3
"""Scoring-event analysis on a SEGMENT of a CAM 04 video (hybrid models).

Uses:
  - cam04cctv-v1 (ONNX) for RACK dumbbell count (rack-perfect).
  - dumbbell-v3 (ONNX) for CARRYING detection (v1 misses in-hand dumbbells;
    v3 sees them, verified at t=30s: v3 conf 0.55 vs v1 0 boxes).
  - yolov8n + BoT-SORT/ReID for person tracking.

Segment given by --start-min / --end-min (video time). Sample rate via
--process-every (frames between processed samples; 12 ~ 2.3 fps).

Same event logic as analyze_scoring_events.py: rolling-median rack count,
sustained level change (>=hold_seconds) = TAKE (drop) / RETURN (rise).

CARRYING CONFIRMATION (2026-11-27, user-approved after a frame-by-frame
footage review): a rack-count change is only a real event if a person
started/stopped carrying a dumbbell around the same time. The rack is
viewed obliquely, densely packed and partly occluded, so the count
fluctuates 31/32 from detection noise even when nobody takes/returns
anything (verified: the TAKE at 25:36 and the RETURN at 23:12 had no
visible take/return action and carrying=[] for the attributed track).
So a TAKE needs a carrying START in the window around the level change
and a RETURN needs a carrying STOP; otherwise the change is logged as
TAKE_UNCONFIRMED / RETURN_UNCONFIRMED (rack-count noise) and is NOT
scored. Attribution = the track whose carrying changed, NOT the nearest
person. Scoring via identity/scoring.py (user rule 2026-11-30: grace 300 s
(5 min); MISSING -1 to the taker when grace expires with no return;
RETURN +1 to whoever re-racks the dumbbell — no time limit, even if it
is someone else or after MISSING; open takes at segment end = PENDING;
unattributed = INCONCLUSIVE).

UNIFIED EQUIPMENT (2026-11-30, user: type/weight do not matter — a
dumbbell or a barbell counts the same): the rack level is dumbbells +
barbells on the rack (cctv barbell boxes in the rack region, clamped by
--barbell-full, default 99 = uncalibrated, effectively off until the
centre-rack barbell baseline is measured from a full-rack frame); a
track is carrying when a dumbbell centre is inside its box (v3) OR a
barbell centre is inside its box and OFF the rack (cctv). The same
hold, carry window, FIFO pairing and scoring apply to both.

COUNTED SET (2026-12-01, ported from the Live Lab fix of 2026-11-30):
the rack level runs on a counted set, not the raw detection count —
(1) HELD items are excluded: an in-rack box with >=60% of its area
inside a person's box is a dumbbell held in front of the rack, not one
sitting on it; (2) DOUBLE boxes are deduped: same-class pairs with
IoU > 0.30 count once (a double detection on a neighbour used to fill
the gap left by a take). Without these the count saturates at/above
the clamp and no take ever registers — the exact failure the user saw
in the Lab (count 35-36, clamped 35, 1 change -> 0 after clamp).
Same honest limit as the Lab: a person merely standing at the rack can
still dip the counted series; such a change lands UNCONFIRMED without
a carrying START, it is never scored.
"""
import argparse
import csv
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_config import load_calibration  # noqa: E402
from identity.scoring import GRACE_SECONDS, IdentityScore  # noqa: E402
_CAL = load_calibration()

BASE = Path(__file__).resolve().parent.parent
RACK_MAIN = np.array(_CAL["rack"], dtype=np.int32)
RACK_CENTER = np.array([(850, 1110), (880, 670), (1280, 660), (1310, 1110)],
                       dtype=np.int32)
RACK_CENTER_PT = (1700, 900)
# Mirror wall on the left wall (native 2560x1440 coords; measured 2026-11-29
# by visual grounding on a CAM 04 frame; agrees with the existing
# MIRROR_STRIP (0.0, 0.0, 0.16, 0.45) normalised in scripts/track_and_face.py,
# which flags the same strip): the mirror reflects the opposite
# side of the gym and YOLO tracks the reflections as extra persons, which
# inflated the per-frame person count (mean 6.5, max 12 in the quiet
# 20-26 min window of the 29 Nov re-run). Reflections appear INSIDE the
# mirror surface (upper area); real people walking in front of it have
# their centres below the mirror's bottom edge, so excluding centres
# inside this polygon removes reflections without removing real people.
MIRROR = np.array(_CAL["mirror"], dtype=np.int32)
HOLD_FRAMES = 3  # overridden by --hold-seconds (time-based)
MEDIAN_WINDOW = 5
RACK_FULL = 32  # dumbbell rack baseline; counts above this are false positives
BARBELL_FULL = 99  # centre-rack barbell baseline, UNCALIBRATED (default =
# effectively no clamp until measured from a full-rack frame — see
# --barbell-full; like RACK_FULL 32 was for dumbbells)


def in_rack(cx, cy):
    for poly in (RACK_MAIN, RACK_CENTER):
        if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
            return True
    return False


def in_mirror(cx, cy):
    return cv2.pointPolygonTest(MIRROR, (float(cx), float(cy)), False) >= 0


def _iou(a, b):
    """IoU of two boxes (x0, y0, x1, y1)."""
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _frac_inside(item, person):
    """Fraction of the item box's area that lies inside the person box."""
    x0 = max(item[0], person[0])
    y0 = max(item[1], person[1])
    x1 = min(item[2], person[2])
    y1 = min(item[3], person[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = max(0.0, item[2] - item[0]) * max(0.0, item[3] - item[1])
    return inter / area if area > 0 else 0.0


def counted_rack_level(rack_boxes, tracks):
    """Counted rack set: in-rack boxes minus held items minus double boxes.

    rack_boxes: list of (x0, y0, x1, y1, cls) with cls in
    ("dumbbell", "barbell"). tracks: list of {"box": (x0, y0, x1, y1)}.
    Returns (dumbbell_n, barbell_n, n_held, n_double).
    Pure function — no model calls, unit-testable on synthetic boxes.
    """
    person_boxes = [tr["box"] for tr in tracks]
    kept = []  # (x0, y0, x1, y1, cls) surviving both exclusions
    n_held = 0
    n_double = 0
    for box in rack_boxes:
        # (1) HELD: >=60% of the item box inside a person's box — the
        # equipment is in someone's hand in front of the rack, not on it.
        if any(_frac_inside(box, pb) >= 0.60 for pb in person_boxes):
            n_held += 1
            continue
        # (2) DOUBLE: same-class box overlapping a kept box (IoU > 0.30)
        # is a second detection of the same item, not a second item.
        if any(k[4] == box[4] and _iou(box, k) > 0.30 for k in kept):
            n_double += 1
            continue
        kept.append(box)
    dumbbell_n = sum(1 for k in kept if k[4] == "dumbbell")
    barbell_n = sum(1 for k in kept if k[4] == "barbell")
    return dumbbell_n, barbell_n, n_held, n_double


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="video file path")
    ap.add_argument("--start-min", type=float, required=True)
    ap.add_argument("--end-min", type=float, required=True)
    ap.add_argument("--process-every", type=int, default=12,
                    help="frames between processed samples (12 ~ 2.3 fps)")
    ap.add_argument("--hold-seconds", type=float, default=10,
                    help="level must hold this long to count as an event "
                         "(filters flicker; default 10s)")
    ap.add_argument("--rack-full", type=int, default=RACK_FULL,
                    help="rack count when full; counts above are clamped "
                         "to this (false positives)")
    ap.add_argument("--barbell-full", type=int, default=BARBELL_FULL,
                    help="barbell count when the centre rack is full; "
                         "counts above are clamped to this. Default 99 = "
                         "effectively unclamped: the barbell baseline is "
                         "uncalibrated, measure it from a full-rack frame "
                         "and set it (like rack-full 32 for dumbbells)")
    ap.add_argument("--grace-seconds", type=float, default=GRACE_SECONDS,
                    help="grace period: a take not returned within this many "
                         "seconds becomes MISSING (-1) for the taker; a later "
                         "return still scores +1 to whoever re-racks it "
                         "(no time limit); default 300s")
    ap.add_argument("--carry-window", type=float, default=5,
                    help="seconds before a rack level change in which a "
                         "carrying start (TAKE) or stop (RETURN) must occur "
                         "to confirm the event; default 5s")
    ap.add_argument("--carry-hold-seconds", type=float, default=3,
                    help="a carrying start/stop only counts when the new "
                         "state holds this long — the raw v3 carrying signal "
                         "flickers frame-to-frame, so a 1-frame flip is not "
                         "a real pick-up/put-down; default 3s")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--render-dir", default=None,
                    help="if set, save each sampled frame as an annotated "
                         "JPEG (person/track boxes, rack dumbbell+barbell "
                         "boxes, carrying badges, rack level + event banner) "
                         "for stitching into an H.264 output video")
    args = ap.parse_args()

    grace_seconds = float(args.grace_seconds)

    sample_fps = None  # set after fps is known
    hold_frames = HOLD_FRAMES

    vpath = Path(args.video)
    out_dir = Path(args.out_dir) if args.out_dir else (
        BASE / "outputs" / "scoring-events" / f"seg_{vpath.stem[:12]}_"
        f"{args.start_min:.0f}-{args.end_min:.0f}min")
    out_dir.mkdir(parents=True, exist_ok=True)
    render_dir = Path(args.render_dir) if args.render_dir else None
    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)
        print(f"render: annotated frames -> {render_dir}", flush=True)

    print("loading person tracker (yolov8n + BoT-SORT/ReID)...", flush=True)
    yolo = YOLO("yolov8n.pt")
    print("loading cam04cctv-v1 (rack dumbbell+barbell) + dumbbell-v3 (carrying)...", flush=True)
    cctv = YOLO(str(BASE / "weights" / "cam04cctv-v1.onnx"))
    v3 = YOLO(str(BASE / "weights" / "dumbbell-v3.onnx"))

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        print(f"cannot open {vpath}", file=sys.stderr)
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 28.02
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Resolution scaling: rack/mirror polygons are calibrated in native
    # 2560x1440 CAM 04 coords. A video at another resolution (e.g. this
    # test.webm at 1680x1050) must scale them, or in_rack() tests the
    # wrong region and the count collapses (6 instead of 35). Scale x
    # and y independently (the video was stretched, not cropped).
    vw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    vh = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    if vw and vh and (int(vw), int(vh)) != (2560, 1440):
        global RACK_MAIN, RACK_CENTER, MIRROR, RACK_CENTER_PT
        sx, sy = vw / 2560.0, vh / 1440.0
        def _scale(poly):
            return (poly.astype(np.float64) * [sx, sy]).astype(np.int32)
        RACK_MAIN = _scale(RACK_MAIN)
        RACK_CENTER = _scale(RACK_CENTER)
        MIRROR = _scale(MIRROR)
        RACK_CENTER_PT = (RACK_CENTER_PT[0] * sx, RACK_CENTER_PT[1] * sy)
        print(f"rescaled polygons to {int(vw)}x{int(vh)} "
              f"(sx={sx:.3f}, sy={sy:.3f})", flush=True)
    print(f"clip: {vpath.name} fps={fps:.2f} frames={total} "
          f"duration={total/fps/60:.1f} min", flush=True)
    sample_fps = fps / args.process_every
    hold_frames = max(1, int(round(args.hold_seconds * sample_fps)))
    carry_hold_frames = max(1, int(round(args.carry_hold_seconds * sample_fps)))
    print(f"segment: {args.start_min:.1f}–{args.end_min:.1f} min "
          f"(process_every={args.process_every}, ~{sample_fps:.2f} fps, "
          f"hold={args.hold_seconds}s = {hold_frames} samples, "
          f"rack_full={args.rack_full}, barbell_full={args.barbell_full}, grace={grace_seconds}s, "
          f"carry_hold={args.carry_hold_seconds}s = {carry_hold_frames} samples)",
          flush=True)

    start_f = int(args.start_min * 60 * fps)
    end_f = int(args.end_min * 60 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    # Incremental per_frame.csv: rows are appended as processed, so a VM
    # restart mid-run still leaves the (clamped, smoothed) rack timeline
    # on disk instead of losing everything.
    per_frame_path = out_dir / "per_frame.csv"
    pf = open(per_frame_path, "w", newline="")
    pf_writer = csv.DictWriter(
        pf, fieldnames=["t", "rack", "rack_smooth", "persons", "carrying"])
    pf_writer.writeheader()
    pf.flush()

    rack_hist = deque(maxlen=MEDIAN_WINDOW)
    level = None
    hold = 0
    hold_reset = 0  # consecutive samples back at old level (forgiving hold)
    carry_miss = {}      # tid -> consecutive samples missing from carrying
    change_start_t = None   # t when the current level change first appeared
    debounced_carrying = {}  # tid -> bool, stable carrying state
    carry_streak = {}        # tid -> (start_t, count) raw-carrying streak
    nocarry_streak = {}      # tid -> (start_t, count) raw-not-carrying streak
    carry_starts = []       # (t, tid) debounced carrying starts
    carry_stops = []        # (t, tid) debounced carrying stops
    ledgers = {}          # track_id -> IdentityScore
    pending_takes = []    # take events awaiting a return
    take_seq = 0
    events = []
    applied = []
    inconclusive = []
    rows = []
    sampled = 0
    held_total = 0    # in-rack boxes excluded as held, whole run
    double_total = 0  # in-rack boxes excluded as double detections, whole run
    fidx = start_f

    def ledger_for(tid):
        if tid not in ledgers:
            ledgers[tid] = IdentityScore(tid)
        return ledgers[tid]

    def apply_score(kind, tid, take_id, t, slot="rack"):
        """Apply a RETURN (+1) or MISSING (-1) to a track's ledger."""
        if tid is None:
            inconclusive.append({"t": round(t, 1), "type": kind,
                                 "take_id": take_id, "reason": "unattributed"})
            return None
        led = ledger_for(tid)
        ev = {"kind": kind, "attributed": True, "slot": slot,
              "take_id": take_id, "t": round(t, 1)}
        changed = led.apply(ev)
        if changed:
            rec = {"track_id": tid, "kind": kind,
                   "delta": 1 if kind == "RETURN" else -1,
                   "take_id": take_id, "t": round(t, 1)}
            applied.append(rec)
            return rec
        return None

    def expire_grace(now_t):
        """Takes past GRACE_SECONDS with no return become MISSING (-1).

        User rule 2026-11-30: the -1 goes to the taker at grace expiry,
        but the take stays open — a later return still scores +1 (no time
        limit) to whoever re-racks it, so expired takes are kept (flagged)
        instead of dropped.
        """
        for tk in pending_takes:
            if not tk.get("expired") and now_t - tk["t"] > grace_seconds:
                apply_score("MISSING", tk["track_id"], tk["take_id"], now_t)
                tk["expired"] = True

    while fidx < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if (fidx - start_f) % args.process_every != 0:
            fidx += 1
            continue
        t = fidx / fps
        # person tracking
        res = yolo.track(frame, persist=True, conf=0.4, imgsz=960,
                         tracker=str(BASE / "identity" / "botsort_reid.yaml"),
                         verbose=False)[0]
        tracks = []
        for b in res.boxes:
            if res.names[int(b.cls.item())] != "person":
                continue
            tid = b.id.item() if b.id is not None else None
            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if in_mirror(cx, cy):
                continue  # mirror reflection, not a real person
            tracks.append({"id": tid, "box": (x0, y0, x1, y1),
                           "cx": cx, "cy": cy})
        # rack level, UNIFIED equipment (2026-11-30, user: type/weight do
        # not matter): dumbbells + barbells on the rack, counted together.
        # Dumbbells clamp to RACK_FULL: the rack cannot hold more than the
        # baseline; counts above it are false positives (a dumbbell held
        # over the rack / a double detection), not returns. Barbells clamp
        # to --barbell-full (default 99 = uncalibrated, effectively off).
        r1 = cctv.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
        rack_boxes = []  # (x0,y0,x1,y1,cls) on the rack, for the render
        for b in r1.boxes:
            cls = r1.names[int(b.cls.item())]
            if cls not in ("dumbbell", "barbell"):
                continue
            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
            if in_rack((x0 + x1) / 2, (y0 + y1) / 2):
                rack_boxes.append((x0, y0, x1, y1, cls))
        # COUNTED SET (2026-12-01, ported from the Live Lab): held items
        # and double boxes are excluded before clamping, or the level
        # saturates at rack_full and no take ever registers. The clamp
        # still applies to the counted set, not the raw detections.
        rack_db, rack_bb, n_held, n_double = counted_rack_level(
            rack_boxes, tracks)
        held_total += n_held
        double_total += n_double
        rack_n = min(rack_db, args.rack_full) + min(rack_bb, args.barbell_full)
        # carrying dumbbells (v3) — dumbbell centre inside a person box
        r3 = v3.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
        carrying = set()
        carry_boxes = []  # (x0,y0,x1,y1) carried equipment, for the render
        for b in r3.boxes:
            if r3.names[int(b.cls.item())] != "dumbbell":
                continue
            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            for tr in tracks:
                bx0, by0, bx1, by1 = tr["box"]
                if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                    carrying.add(tr["id"])
                    carry_boxes.append((x0, y0, x1, y1))
        # carrying barbells (cctv, no new model): a barbell box whose
        # centre is inside a person's box AND off the rack — a barbell
        # still on the rack behind a standing person is not carrying.
        # Same set as dumbbells: downstream (debounce, carry window,
        # FIFO, scoring) treats any equipment identically.
        for b in r1.boxes:
            if r1.names[int(b.cls.item())] != "barbell":
                continue
            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if in_rack(cx, cy):
                continue  # still on the rack, not carried
            for tr in tracks:
                bx0, by0, bx1, by1 = tr["box"]
                if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                    carrying.add(tr["id"])
                    carry_boxes.append((x0, y0, x1, y1))
        # DEBOUNCED carrying transitions (for event confirmation): the raw
        # v3 carrying signal flickers frame-to-frame (a track goes in/out
        # of "carrying" on consecutive samples), so a raw start/stop is
        # not a real pick-up/put-down. A transition only counts when the
        # new state holds for carry_hold_seconds; the recorded time is
        # when the streak began (the real pick-up/put-down moment).
        cur = {c for c in carrying if c is not None}
        for tid in cur:
            if debounced_carrying.get(tid, False):
                nocarry_streak.pop(tid, None)
            else:
                st = carry_streak.get(tid)
                if st is None:
                    carry_streak[tid] = (t, 1)
                else:
                    carry_streak[tid] = (st[0], st[1] + 1)
                if carry_streak[tid][1] >= carry_hold_frames:
                    debounced_carrying[tid] = True
                    carry_starts.append((carry_streak[tid][0], tid))
                    del carry_streak[tid]
        # Tolerant streaks: the raw v3 carrying signal flickers (a track
        # drops out of "carrying" for a single sample even mid-carry), so
        # a 1-sample gap must not kill the streak — only 2 consecutive
        # misses reset it. Without this, a real pick-up rarely sustains
        # 3s of consecutive carrying and the TAKE is rejected as noise.
        for tid in list(carry_streak.keys()):
            if tid not in cur:
                m = carry_miss.get(tid, 0) + 1
                if m >= 2:
                    del carry_streak[tid]
                    carry_miss.pop(tid, None)
                else:
                    carry_miss[tid] = m
            else:
                carry_miss.pop(tid, None)
        for tid in list(debounced_carrying.keys()):
            if debounced_carrying[tid] and tid not in cur:
                st = nocarry_streak.get(tid)
                if st is None:
                    nocarry_streak[tid] = (t, 1)
                else:
                    nocarry_streak[tid] = (st[0], st[1] + 1)
                if nocarry_streak[tid][1] >= carry_hold_frames:
                    debounced_carrying[tid] = False
                    carry_stops.append((nocarry_streak[tid][0], tid))
                    del nocarry_streak[tid]
        # prune transition history older than 2 minutes (window is ~17s)
        while carry_starts and carry_starts[0][0] < t - 120:
            carry_starts.pop(0)
        while carry_stops and carry_stops[0][0] < t - 120:
            carry_stops.pop(0)
        # smoothed rack level
        rack_hist.append(rack_n)
        smooth = int(np.median(list(rack_hist)))
        if level is None:
            level = smooth
        if smooth != level:
            hold_reset = 0
            if hold == 0:
                change_start_t = t
            hold += 1
            if hold >= hold_frames:
                old, level = level, smooth
                hold = 0
                kind = "TAKE" if level < old else "RETURN"
                # CARRYING CONFIRMATION: a rack-count change is only a real
                # event if a person started (TAKE) / stopped (RETURN)
                # carrying a dumbbell around the time the level started
                # changing. Otherwise it is rack-count noise and is
                # rejected, not scored. Attribution = the track whose
                # carrying changed, never the nearest bystander.
                t0 = change_start_t if change_start_t is not None else t
                win_lo = t0 - args.carry_window
                win_hi = t + 2.0
                if kind == "TAKE":
                    cands = [(tt, tid) for (tt, tid) in carry_starts
                             if win_lo <= tt <= win_hi]
                else:
                    cands = [(tt, tid) for (tt, tid) in carry_stops
                             if win_lo <= tt <= win_hi]
                attrib = None
                if cands:
                    def _key(c):
                        tt, tid = c
                        d = 1e9
                        for tr in tracks:
                            if tr["id"] == tid:
                                d = ((tr["cx"] - RACK_CENTER_PT[0]) ** 2 +
                                     (tr["cy"] - RACK_CENTER_PT[1]) ** 2) ** 0.5
                                break
                        return (abs(tt - t0), d)
                    cands.sort(key=_key)
                    attrib = cands[0][1]
                if attrib is None:
                    # rack moved but nobody started/stopped carrying:
                    # noise, not an event. Log it and do not score.
                    inconclusive.append(
                        {"t": round(t, 1), "type": kind + "_UNCONFIRMED",
                         "from": old, "to": level,
                         "reason": "no carrying change — rack-count noise"})
                else:
                    ev = {"t": round(t, 1), "type": kind, "from": old,
                          "to": level, "track_id": attrib,
                          "carrying": sorted([c for c in carrying if c is not None])}
                    events.append(ev)
                    if kind == "TAKE":
                        take_seq += 1
                        ev["take_id"] = take_seq
                        pending_takes.append(ev)
                    else:  # RETURN
                        if pending_takes:
                            tk = pending_takes.pop(0)
                            # User rule 2026-11-30: +1 to whoever re-racks
                            # the dumbbell (attrib) — not the taker, and
                            # with no time limit: a late return scores +1
                            # even after MISSING fired at grace expiry.
                            rec = apply_score("RETURN", attrib,
                                              tk["take_id"], t)
                            if rec is not None:
                                rec["take_t"] = tk["t"]
                                rec["return_t"] = round(t, 1)
                                if tk.get("expired"):
                                    rec["late"] = True
                        else:
                            inconclusive.append({"t": round(t, 1), "type": "RETURN_NO_TAKE",
                                                 "track_id": attrib})
        else:
            # Forgiving reset: a single flicker back to the old level
            # (detection noise) must not cancel a real take. Only reset
            # the hold after 2 consecutive samples back at the old level.
            hold_reset += 1
            if hold_reset >= 2:
                hold = 0
                change_start_t = None
                hold_reset = 0
        # grace expiry check on every sampled frame
        expire_grace(t)
        # --- annotated render frame (for the output video) ---
        if render_dir is not None:
            vis = frame.copy()
            # rack equipment boxes: cyan = dumbbell, magenta = barbell
            for (rx0, ry0, rx1, ry1, rcls) in rack_boxes:
                col = (255, 255, 0) if rcls == "dumbbell" else (255, 0, 255)
                cv2.rectangle(vis, (int(rx0), int(ry0)), (int(rx1), int(ry1)),
                              col, 2)
            # carried equipment boxes (yellow)
            for (cx0, cy0, cx1, cy1) in carry_boxes:
                cv2.rectangle(vis, (int(cx0), int(cy0)), (int(cx1), int(cy1)),
                              (0, 255, 255), 2)
            # person boxes: green; orange + CARRYING badge when carrying
            for tr in tracks:
                bx0, by0, bx1, by1 = tr["box"]
                is_carry = tr["id"] in carrying
                col = (0, 165, 255) if is_carry else (0, 200, 0)
                cv2.rectangle(vis, (int(bx0), int(by0)), (int(bx1), int(by1)),
                              col, 2)
                lbl = f"ID {tr['id']}" + (" CARRYING" if is_carry else "")
                cv2.putText(vis, lbl, (int(bx0), max(20, int(by0) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            # header bar: time, rack level, persons, carrying
            mm, ss = divmod(int(t), 60)
            hdr = (f"t={mm:02d}:{ss:02d}  Rack {smooth}  "
                   f"Persons {len(tracks)}  Carrying {len(carrying)}  "
                   f"grace {int(grace_seconds)}s")
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(vis, hdr, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            # event banner: latest confirmed event, shown ~3s
            if events and (t - events[-1]["t"]) < 3.0:
                ev = events[-1]
                ban = f"{ev['type']}  {ev['from']} -> {ev['to']}  track {ev['track_id']}"
                cv2.rectangle(vis, (0, 34), (vis.shape[1], 68), (0, 0, 200), -1)
                cv2.putText(vis, ban, (10, 58), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2)
            cv2.imwrite(str(render_dir / f"f{sampled:05d}.jpg"), vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append({"t": round(t, 1), "rack": rack_n, "rack_smooth": smooth,
                     "persons": len(tracks),
                     "carrying": ";".join(str(c) for c in sorted(carrying)) if carrying else "-"})
        pf_writer.writerow(rows[-1])
        pf.flush()
        sampled += 1
        if sampled % 50 == 0:
            print(f"  ... {sampled} sampled frames, t={t/60:.1f} min, rack={smooth}",
                  flush=True)
        fidx += 1
    cap.release()
    # open takes at segment end — only takes still inside grace; expired
    # takes already scored MISSING (-1) and are not pending anymore.
    pending = []
    for tk in pending_takes:
        if tk.get("expired"):
            continue
        pending.append({"t": tk["t"], "track_id": tk["track_id"],
                        "take_id": tk["take_id"],
                        "status": "PENDING (segment ended before return/grace)"})
    scores = {str(tid): led.score for tid, led in ledgers.items() if led.score != 0}
    summary = {
        "clip": str(vpath),
        "segment_min": [args.start_min, args.end_min],
        "src_fps": fps,
        "sampled_frames": sampled,
        "sample_fps": round(fps / args.process_every, 2),
        "conf": 0.25,
        "person_conf": 0.4,
        "mirror_exclusion": True,
        "imgsz": 960,
        "model": "cam04cctv-v1 (rack dumbbell+barbell, barbell carrying) + dumbbell-v3 (dumbbell carrying) + yolov8n BoT-SORT/ReID (person)",
        "flicker_filter": {"hold_seconds": args.hold_seconds,
                           "hold_frames": hold_frames,
                           "rack_full_clamp": args.rack_full,
                           "barbell_full_clamp": args.barbell_full,
                           "grace_seconds": grace_seconds,
                           "carry_confirmation": True,
                           "carry_window_seconds": args.carry_window,
                           "carry_hold_seconds": args.carry_hold_seconds,
                           "counted_set": {"held_frac_inside_person": 0.60,
                                           "double_iou": 0.30,
                                           "held_excluded": held_total,
                                           "double_excluded": double_total}},
        "rack_count": {"min": min(r["rack"] for r in rows) if rows else None,
                       "max": max(r["rack"] for r in rows) if rows else None,
                       "start": rows[0]["rack"] if rows else None,
                       "end": rows[-1]["rack"] if rows else None},
        "events_detected": len(events),
        "events": events,
        "applied_scoring_events": applied,
        "inconclusive": inconclusive,
        "pending_takes": pending,
        "scores": scores,
    }
    with open(out_dir / "events.json", "w") as f:
        json.dump(summary, f, indent=2)
    pf.close()
    print(f"processed {sampled} sampled frames", flush=True)
    print(f"counted set: {held_total} held + {double_total} double-box "
          f"exclusions over the run (funnel: if the level still pins "
          f"above rack_full, the remaining cause + the detector's "
          f"full-rack reading decide the new capacity)", flush=True)
    print(f"detected {len(events)} confirmed rack events "
          f"({sum(1 for i in inconclusive if i['type'].endswith('_UNCONFIRMED'))} "
          f"rack changes rejected as noise — no carrying change)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out_dir}/per_frame.csv and events.json", flush=True)


if __name__ == "__main__":
    main()
