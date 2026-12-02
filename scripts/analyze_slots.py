"""Per-slot occupancy analysis for ALL Rack (CAM 04) — the fix for the
total-count "swap" failure.

Problem (proven on test.webm 2026-11-30): the TOTAL rack count stays
pinned (36/36 for the whole video) because when a dumbbell is taken the
model detects a different one in its place. Total counting can never
see the take. Per-slot occupancy fixes it: each of the 32 calibrated
rail slots is checked individually, so one slot going empty IS a take
no matter what the model detects elsewhere.

Method (per-slot-occupancy-design.md): dumbbell centres on the main
rack are projected onto the 1-D rail axis (t in [0,1]); a slot is
OCCUPIED when a centre falls inside its calibrated [lo, hi) interval.
A slot must stay empty/filled for --hold-seconds (10s) before the
transition counts (flicker filter). Attribution reuses the carrying
logic: a slot going empty needs a carrying START within +-carry-window
(5s); a slot refilling needs a carrying STOP. Scoring is the user rule
(grace 300s; -1 MISSING at grace expiry; +1 RETURN to whoever
re-racks, no time limit).

Usage:
    .venv/bin/python scripts/analyze_slots.py "test-clips/test.webm" \
        --slots outputs/test-webm-g300/slots-test-webm.json \
        --start-min 0 --end-min 3.77 --process-every 30 \
        --hold-seconds 10 --grace-seconds 300 \
        --out-dir outputs/test-webm-slots \
        --render-dir outputs/test-webm-slots/frames
"""
import argparse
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

BASE = Path(__file__).resolve().parent.parent
_CAL = load_calibration()
RACK_MAIN = np.array(_CAL["rack"], dtype=np.int32)
RACK_CENTER = np.array([(850, 1110), (880, 670), (1280, 660), (1310, 1110)],
                       dtype=np.int32)
RACK_CENTER_PT = (1700, 900)
MIRROR = np.array(_CAL["mirror"], dtype=np.int32)


def in_rack(cx, cy):
    for poly in (RACK_MAIN, RACK_CENTER):
        if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
            return True
    return False


def in_mirror(cx, cy):
    return cv2.pointPolygonTest(MIRROR, (float(cx), float(cy)), False) >= 0


def project_to_rail(cx, cy, start, end):
    p = np.array([cx, cy], dtype=np.float64)
    d = end - start
    denom = float(np.dot(d, d))
    if denom == 0:
        return 0.0
    return float(np.dot(p - start, d) / denom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--slots", required=True,
                    help="slots.json from calibrate_slots.py")
    ap.add_argument("--start-min", type=float, required=True)
    ap.add_argument("--end-min", type=float, required=True)
    ap.add_argument("--process-every", type=int, default=30)
    ap.add_argument("--hold-seconds", type=float, default=10.0)
    ap.add_argument("--grace-seconds", type=float, default=GRACE_SECONDS)
    ap.add_argument("--carry-window", type=float, default=5.0)
    ap.add_argument("--carry-hold-seconds", type=float, default=3.0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--render-dir", default=None)
    args = ap.parse_args()

    grace_seconds = float(args.grace_seconds)
    slots_cfg = json.loads(Path(args.slots).read_text())
    slot_bounds = [(s["lo"], s["hi"]) for s in slots_cfg["slots"]]
    n_slots = len(slot_bounds)
    rail_start = np.array(slots_cfg["rail_start"], dtype=np.float64)
    rail_end = np.array(slots_cfg["rail_end"], dtype=np.float64)

    vpath = Path(args.video)
    out_dir = Path(args.out_dir) if args.out_dir else (
        BASE / "outputs" / "slots" / f"seg_{vpath.stem[:12]}_"
        f"{args.start_min:.0f}-{args.end_min:.0f}min")
    out_dir.mkdir(parents=True, exist_ok=True)
    render_dir = Path(args.render_dir) if args.render_dir else None
    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)

    print("loading person tracker (yolov8n + BoT-SORT/ReID)...", flush=True)
    yolo = YOLO("yolov8n.pt")
    print("loading cam04cctv-v1 (rack) + dumbbell-v3 (carrying)...",
          flush=True)
    cctv = YOLO(str(BASE / "weights" / "cam04cctv-v1.onnx"))
    v3 = YOLO(str(BASE / "weights" / "dumbbell-v3.onnx"))

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        print(f"cannot open {vpath}", file=sys.stderr)
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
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
        print(f"rescaled polygons to {int(vw)}x{int(vh)}", flush=True)
    print(f"clip: {vpath.name} fps={fps:.2f} frames={total} "
          f"duration={total/fps/60:.1f} min, {n_slots} slots", flush=True)
    sample_fps = fps / args.process_every
    hold_frames = max(1, int(round(args.hold_seconds * sample_fps)))
    carry_hold_frames = max(1, int(round(args.carry_hold_seconds * sample_fps)))
    print(f"segment: {args.start_min:.1f}-{args.end_min:.1f} min "
          f"(~{sample_fps:.2f} fps, hold={args.hold_seconds}s = "
          f"{hold_frames} samples, grace={grace_seconds}s, "
          f"carry_hold={args.carry_hold_seconds}s = {carry_hold_frames} "
          f"samples)", flush=True)

    start_f = int(args.start_min * 60 * fps)
    end_f = int(args.end_min * 60 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    pf = open(out_dir / "per_frame.csv", "w", newline="")
    import csv as _csv
    pf_writer = _csv.DictWriter(
        pf, fieldnames=["t", "occupied_slots", "persons", "carrying"])
    pf_writer.writeheader()

    # Per-slot state: "OCCUPIED" or "EMPTY" (confirmed), plus the
    # consecutive-sample counter toward a flip and the time the flip
    # first appeared (for the carrying window).
    slot_state = ["OCCUPIED"] * n_slots
    slot_pending = [0] * n_slots          # consecutive samples disagreeing
    slot_change_t = [None] * n_slots      # t when the pending flip began
    debounced_carrying = {}
    carry_streak = {}
    carry_miss = {}
    nocarry_streak = {}
    carry_starts = []
    carry_stops = []
    ledgers = {}
    pending_takes = []   # {"slot","track_id","take_id","t"}
    expired_takes = []   # takes that hit MISSING at grace expiry (kept so
                         # a late return can still score +1 to the returner)
    take_seq = 0
    events = []
    applied = []
    inconclusive = []
    rows = []
    sampled = 0
    fidx = start_f

    def ledger_for(tid):
        if tid not in ledgers:
            ledgers[tid] = IdentityScore(tid)
        return ledgers[tid]

    def apply_score(kind, tid, take_id, t, slot):
        if tid is None:
            inconclusive.append({"t": round(t, 1), "type": kind,
                                 "take_id": take_id, "slot": slot,
                                 "reason": "unattributed"})
            return None
        led = ledger_for(tid)
        ev = {"kind": kind, "attributed": True, "slot": slot,
              "take_id": take_id, "t": round(t, 1)}
        changed = led.apply(ev)
        if changed:
            rec = {"track_id": tid, "kind": kind,
                   "delta": 1 if kind == "RETURN" else -1,
                   "take_id": take_id, "slot": slot, "t": round(t, 1)}
            applied.append(rec)
            return rec
        return None

    def expire_grace(now_t):
        nonlocal pending_takes
        still = []
        for tk in pending_takes:
            if now_t - tk["t"] > grace_seconds:
                apply_score("MISSING", tk["track_id"], tk["take_id"],
                            now_t, tk["slot"])
                expired_takes.append(tk)
            else:
                still.append(tk)
        pending_takes = still

    def slot_of(tval):
        for i, (lo, hi) in enumerate(slot_bounds):
            if lo <= tval < hi:
                return i
        return None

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
                continue
            tracks.append({"id": tid, "box": (x0, y0, x1, y1),
                           "cx": cx, "cy": cy})
        # rack dumbbells (main rack only) -> per-slot occupancy.
        # EXCLUDE carried dumbbells: a dumbbell whose centre is inside a
        # tracked person's box is being held, not on the rack. Without
        # this, the taken dumbbell (still in the taker's hand at the
        # rack) keeps its slot "occupied" and no take ever registers —
        # the same swap/pinning failure as total counting, just per slot.
        # (Occlusion false-empties are caught by the carrying
        # confirmation: a slot that goes empty with no carrying START
        # becomes TAKE_UNCONFIRMED, not scored.)
        r1 = cctv.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
        rack_boxes = []
        occupied = set()
        for b in r1.boxes:
            if r1.names[int(b.cls.item())] != "dumbbell":
                continue
            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if cv2.pointPolygonTest(RACK_MAIN, (cx, cy), False) < 0:
                continue
            # carried, not on the rack: centre inside a person's box
            _held = False
            for tr in tracks:
                bx0, by0, bx1, by1 = tr["box"]
                if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                    _held = True
                    break
            if _held:
                continue
            rack_boxes.append((x0, y0, x1, y1))
            si = slot_of(project_to_rail(cx, cy, rail_start, rail_end))
            if si is not None:
                occupied.add(si)
        # carrying: v3 dumbbells + cctv barbells inside a person box
        r3 = v3.predict(frame, conf=0.25, imgsz=960, verbose=False)[0]
        carrying = set()
        carry_boxes = []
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
        for b in r1.boxes:
            if r1.names[int(b.cls.item())] != "barbell":
                continue
            x0, y0, x1, y1 = [float(v) for v in b.xyxy[0].tolist()]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if in_rack(cx, cy):
                continue
            for tr in tracks:
                bx0, by0, bx1, by1 = tr["box"]
                if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                    carrying.add(tr["id"])
                    carry_boxes.append((x0, y0, x1, y1))
        # debounced carrying transitions (tolerant of 1-sample flicker)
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
        while carry_starts and carry_starts[0][0] < t - 120:
            carry_starts.pop(0)
        while carry_stops and carry_stops[0][0] < t - 120:
            carry_stops.pop(0)
        # --- per-slot state machine (10s hold, forgiving reset) ---
        for si in range(n_slots):
            want_empty = si not in occupied
            is_empty = (slot_state[si] == "EMPTY")
            if want_empty != is_empty:
                if slot_pending[si] == 0:
                    slot_change_t[si] = t
                slot_pending[si] += 1
                if slot_pending[si] >= hold_frames:
                    # confirmed flip
                    old_state = slot_state[si]
                    slot_state[si] = "EMPTY" if want_empty else "OCCUPIED"
                    slot_pending[si] = 0
                    t0 = slot_change_t[si] if slot_change_t[si] is not None else t
                    slot_change_t[si] = None
                    kind = "TAKE" if slot_state[si] == "EMPTY" else "RETURN"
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
                        inconclusive.append(
                            {"t": round(t, 1), "type": kind + "_UNCONFIRMED",
                             "slot": si, "from": old_state,
                             "to": slot_state[si],
                             "reason": "no carrying change — slot noise"})
                    else:
                        ev = {"t": round(t, 1), "type": kind, "slot": si,
                              "from": old_state, "to": slot_state[si],
                              "track_id": attrib,
                              "carrying": sorted([c for c in carrying
                                                  if c is not None])}
                        events.append(ev)
                        if kind == "TAKE":
                            take_seq += 1
                            ev["take_id"] = take_seq
                            pending_takes.append(ev)
                        else:  # RETURN
                            # Scoring rule (user, 30 Nov): +1 RETURN goes to
                            # WHOEVER re-racks (the returner = attrib), not
                            # the taker — taker or anyone else, no time
                            # limit, even after MISSING. So match the open
                            # take only to close it / check grace; the +1
                            # goes to attrib. A late return (take already
                            # expired to MISSING) still scores +1 to the
                            # returner (the taker already took -1).
                            match = None
                            for tk in pending_takes:
                                if tk["slot"] == si:
                                    match = tk
                                    break
                            if match is not None:
                                pending_takes.remove(match)
                                rec = apply_score("RETURN", attrib,
                                                  match["take_id"], t, si)
                                if rec is not None:
                                    rec["take_t"] = match["t"]
                                    rec["return_t"] = round(t, 1)
                            else:
                                # no open take: was it a late return of an
                                # expired take, or a return with no take?
                                late = None
                                for tk in expired_takes:
                                    if tk["slot"] == si:
                                        late = tk
                                        break
                                if late is not None:
                                    expired_takes.remove(late)
                                    rec = apply_score("RETURN", attrib,
                                                      late["take_id"], t, si)
                                    if rec is not None:
                                        rec["take_t"] = late["t"]
                                        rec["return_t"] = round(t, 1)
                                        rec["late"] = True
                                else:
                                    inconclusive.append(
                                        {"t": round(t, 1),
                                         "type": "RETURN_NO_TAKE",
                                         "track_id": attrib, "slot": si})
            else:
                # forgiving reset: 1 flicker back does not cancel the
                # pending flip; only 2 consecutive agreeing samples do.
                if slot_pending[si] >= 2:
                    slot_pending[si] = 0
                    slot_change_t[si] = None
                elif slot_pending[si] == 1:
                    # hold at 1 for one more sample (tolerate 1 flicker)
                    pass
                else:
                    slot_pending[si] = 0
        expire_grace(t)
        # --- render ---
        if render_dir is not None:
            vis = frame.copy()
            # rail + slot strip (bottom): green occupied, red empty,
            # yellow pending flip
            H, W = vis.shape[:2]
            y0 = H - 26
            for si in range(n_slots):
                x0 = int(si * W / n_slots)
                x1 = int((si + 1) * W / n_slots)
                if slot_state[si] == "EMPTY":
                    col = (0, 0, 255)
                elif slot_pending[si] > 0:
                    col = (0, 255, 255)
                else:
                    col = (0, 200, 0)
                cv2.rectangle(vis, (x0, y0), (x1, H), col, -1)
                cv2.putText(vis, str(si), (x0 + 2, H - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (255, 255, 255), 1)
            for (rx0, ry0, rx1, ry1) in rack_boxes:
                cv2.rectangle(vis, (int(rx0), int(ry0)), (int(rx1), int(ry1)),
                              (255, 255, 0), 2)
            for (cx0, cy0, cx1, cy1) in carry_boxes:
                cv2.rectangle(vis, (int(cx0), int(cy0)), (int(cx1), int(cy1)),
                              (0, 255, 255), 2)
            for tr in tracks:
                bx0, by0, bx1, by1 = tr["box"]
                is_carry = tr["id"] in carrying
                col = (0, 165, 255) if is_carry else (0, 200, 0)
                cv2.rectangle(vis, (int(bx0), int(by0)), (int(bx1), int(by1)),
                              col, 2)
                lbl = f"ID {tr['id']}" + (" CARRYING" if is_carry else "")
                cv2.putText(vis, lbl, (int(bx0), max(20, int(by0) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            n_occ = sum(1 for s in slot_state if s == "OCCUPIED")
            mm, ss = divmod(int(t), 60)
            hdr = (f"t={mm:02d}:{ss:02d}  Slots {n_occ}/{n_slots}  "
                   f"Persons {len(tracks)}  Carrying {len(carrying)}  "
                   f"grace {int(grace_seconds)}s")
            cv2.rectangle(vis, (0, 0), (W, 34), (0, 0, 0), -1)
            cv2.putText(vis, hdr, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            if events and (t - events[-1]["t"]) < 3.0:
                ev = events[-1]
                ban = (f"{ev['type']} slot {ev['slot']}  "
                       f"track {ev['track_id']}")
                cv2.rectangle(vis, (0, 34), (W, 68), (0, 0, 200), -1)
                cv2.putText(vis, ban, (10, 58), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2)
            cv2.imwrite(str(render_dir / f"f{sampled:05d}.jpg"), vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append({"t": round(t, 1),
                     "occupied_slots": sum(1 for s in slot_state
                                           if s == "OCCUPIED"),
                     "persons": len(tracks),
                     "carrying": ";".join(str(c) for c in sorted(carrying))
                     if carrying else "-"})
        pf_writer.writerow(rows[-1])
        pf.flush()
        sampled += 1
        # Checkpoint: write events.json every 50 samples so a VM restart
        # does not lose the events found so far (the final write at the
        # end replaces this with the complete summary).
        if sampled % 50 == 0:
            _ckpt = {
                "clip": str(vpath),
                "segment_min": [args.start_min, args.end_min],
                "sampled_frames": sampled,
                "partial": True,
                "events_detected": len(events),
                "events": events,
                "applied_scoring_events": applied,
                "inconclusive": inconclusive,
                "scores": {str(tid): led.score for tid, led in ledgers.items()
                           if led.score != 0},
                "slot_occupancy": {
                    "min": min(r["occupied_slots"] for r in rows),
                    "max": max(r["occupied_slots"] for r in rows),
                    "start": rows[0]["occupied_slots"],
                    "end": rows[-1]["occupied_slots"]},
            }
            with open(out_dir / "events.json", "w") as _f:
                json.dump(_ckpt, _f, indent=2)
        if sampled % 50 == 0:
            print(f"  ... {sampled} sampled frames, t={t/60:.1f} min, "
                  f"slots {rows[-1]['occupied_slots']}/{n_slots}", flush=True)
        fidx += 1
    cap.release()
    pending = []
    for tk in pending_takes:
        if tk.get("expired"):
            continue
        pending.append({"t": tk["t"], "track_id": tk["track_id"],
                        "take_id": tk["take_id"], "slot": tk["slot"],
                        "status": "PENDING (segment ended before return/grace)"})
    scores = {str(tid): led.score for tid, led in ledgers.items()
              if led.score != 0}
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
        "model": "cam04cctv-v1 (rack) + dumbbell-v3 (carrying) + "
                 "yolov8n BoT-SORT/ReID (person)",
        "method": "per-slot occupancy (1-D rail projection, "
                  f"{n_slots} calibrated slots)",
        "slots_file": str(args.slots),
        "flicker_filter": {"hold_seconds": args.hold_seconds,
                           "hold_frames": hold_frames,
                           "grace_seconds": grace_seconds,
                           "carry_confirmation": True,
                           "carry_window_seconds": args.carry_window,
                           "carry_hold_seconds": args.carry_hold_seconds},
        "slot_occupancy": {
            "min": min(r["occupied_slots"] for r in rows) if rows else None,
            "max": max(r["occupied_slots"] for r in rows) if rows else None,
            "start": rows[0]["occupied_slots"] if rows else None,
            "end": rows[-1]["occupied_slots"] if rows else None},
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
    print(f"detected {len(events)} confirmed slot events "
          f"({sum(1 for i in inconclusive if i['type'].endswith('_UNCONFIRMED'))} "
          f"slot changes rejected as noise — no carrying change)", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out_dir}/per_frame.csv and events.json", flush=True)


if __name__ == "__main__":
    main()
