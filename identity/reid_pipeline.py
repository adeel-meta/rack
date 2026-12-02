#!/usr/bin/env python3
"""ALL Rack ReID pipeline — Approach 1 (appearance) + Approach 2 (check-in).

Approach 1 — Appearance ReID:
  Person tracking with BoT-SORT + YOLO26 ReID embeddings (clothes/body,
  not face). The tracker re-links a person who re-appears after occlusion
  using appearance. A post-hoc merge then joins any tracks the tracker
  still left split, using cosine similarity between per-track ReID
  embedding galleries (threshold 0.6, justified by the similarity report).
  Mirror-strip tracks are flagged by mean position; the wall mural is
  irrelevant here (no face stage).

Approach 2 — Entry check-in (checkin.py):
  Members are named at the DOOR (QR/card/entry camera), not by the floor
  camera. The demo simulates check-ins for the longest tracks (the clip
  starts mid-session, so no real entry is visible) and shows the named
  scoreboard. The production rule (edge + time window) lives in checkin.py.

Also kept from the identity pipeline: dumbbell carrying signal and the
+1/-1 scoring hook (scoring.py) with its labelled demo feed.

Outputs (outputs/reid/):
  reid_identities.json  per identity: tracks, frames, carrying, score, member
  reid_similarity.json  pairwise track ReID similarities (threshold check)
  track_tNNNs.jpg       annotated frames with IDENTITY labels
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.utils.reid import ReID

from checkin import CheckInLog, DEMO_MEMBERS, named_scoreboard
from scoring import IdentityScore, demo_events

BASE = Path(__file__).resolve().parent.parent
IDENTITY_DIR = BASE / "identity"
OUT = BASE / "outputs" / "reid"
CLIP = Path(os.environ.get(
    "ALLRACK_CLIP",
    str(BASE / "test-clips" / "allrack-cam04-dumbbell-rack-2min.mp4")))
TRACKER = IDENTITY_DIR / "botsort_reid.yaml"
REID_MODEL = BASE / "models" / "yolo26n-reid.onnx"
DUMBBELL = BASE / "weights" / "dumbbell-v3.onnx"

MIRROR_STRIP = (0.0, 0.0, 0.16, 0.45)
PROCESS_EVERY = 6        # ~4.7 fps
REID_EVERY = 3           # ReID + dumbbell pass every 3rd processed frame
MIN_FRAMES = 20
REID_MERGE_THRESH = 0.6  # cosine threshold for post-hoc track merging
MAX_EMBS = 3
DUMBELL_CONF = 0.25
DUMBELL_IMGSZ = 960  # reverted 2026-12-02: 640 gave no speedup (see identity_pipeline)


def in_roi(cx, cy, roi):
    x0, y0, x1, y1 = roi
    return x0 <= cx <= x1 and y0 <= cy <= y1


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class DSU:
    """Union-find for post-hoc track merging."""

    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(BASE / "yolov8n.pt"))
    dumbbell = YOLO(str(DUMBBELL))
    reid = ReID(str(REID_MODEL))

    cap = cv2.VideoCapture(str(CLIP))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 28.0

    track_frames = {}
    track_pos = {}       # tid -> [cx_sum, cy_sum, n]
    track_first = {}     # tid -> {"first_t": t, "first_pos": (cx, cy)}
    track_embs = {}      # tid -> [(emb, area)]
    track_carry = {}     # tid -> carrying frames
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
        res = yolo.track(frame, persist=True, tracker=str(TRACKER),
                         classes=[0], conf=0.25, imgsz=960, verbose=False)
        boxes = res[0].boxes
        persons = []
        if boxes is not None and boxes.id is not None:
            for xyxy, tid in zip(boxes.xyxy.tolist(), boxes.id.tolist()):
                x0, y0, x1, y1 = [int(v) for v in xyxy]
                tid = int(tid)
                track_frames[tid] = track_frames.get(tid, 0) + 1
                pos = track_pos.setdefault(tid, [0.0, 0.0, 0])
                pos[0] += (x0 + x1) / 2 / W
                pos[1] += (y0 + y1) / 2 / H
                pos[2] += 1
                if tid not in track_first:
                    track_first[tid] = {"first_t": round(t, 1),
                                        "first_pos": (round((x0 + x1) / 2 / W, 2),
                                                      round((y0 + y1) / 2 / H, 2))}
                persons.append((tid, (x0, y0, x1, y1)))

        if pidx % REID_EVERY == 0 and persons:
            # --- ReID embeddings for this frame's person crops ---
            dets = np.array([[(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
                             for (_tid, (x0, y0, x1, y1)) in persons],
                            dtype=np.float32)
            embs = reid(frame, dets)
            for (tid, (x0, y0, x1, y1)), emb in zip(persons, embs):
                if emb is None:
                    continue
                area = (x1 - x0) * (y1 - y0)
                lst = track_embs.setdefault(tid, [])
                lst.append((np.asarray(emb, dtype=np.float32), area))
                lst.sort(key=lambda e: e[1], reverse=True)
                del lst[MAX_EMBS:]

            # --- dumbbell carrying signal (sampled) ---
            dres = dumbbell.predict(frame, conf=DUMBELL_CONF,
                                    imgsz=DUMBELL_IMGSZ, verbose=False)[0]
            dumbbells = []
            for b in dres.boxes:
                if dres.names[int(b.cls.item())] != "dumbbell":
                    continue
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                dumbbells.append(((x1 + x2) / 2, (y1 + y2) / 2))
            for (tid, (x0, y0, x1, y1)) in persons:
                if any(x0 <= cx <= x1 and y0 <= cy <= y1 for cx, cy in dumbbells):
                    track_carry[tid] = track_carry.get(tid, 0) + 1

        # annotated frame every ~26 s of video
        if pidx % 60 == 0:
            ann = frame.copy()
            for (tid, (x0, y0, x1, y1)) in persons:
                cv2.rectangle(ann, (x0, y0), (x1, y1), (255, 0, 0), 2)
                cv2.putText(ann, f"T{tid}", (x0, max(15, y0 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            cv2.putText(ann, f"t={t:.1f}s", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(str(OUT / f"track_t{int(t):03d}s.jpg"), ann,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        fidx += 1
    cap.release()

    # --- post-hoc merge: join tracks whose ReID galleries match ---
    with_embs = [tid for tid in track_embs if track_embs[tid]]
    dsu = DSU(with_embs)
    pair_sims = []   # (tid_a, tid_b, max_cosine)
    for i, a in enumerate(with_embs):
        for b in with_embs[i + 1:]:
            sims = [cosine(ea, eb) for (ea, _a) in track_embs[a]
                    for (eb, _b) in track_embs[b]]
            best = max(sims) if sims else 0.0
            pair_sims.append((a, b, round(best, 3)))
            if best >= REID_MERGE_THRESH:
                dsu.union(a, b)
    groups = {}
    for tid in with_embs:
        groups.setdefault(dsu.find(tid), []).append(tid)

    # --- build identities: merged groups + long faceless tracks ---
    identities = []
    for root, tids in sorted(groups.items(), key=lambda kv: -sum(track_frames.get(t, 0) for t in kv[1])):
        frames = sum(track_frames.get(t, 0) for t in tids)
        if frames < MIN_FRAMES and len(tids) == 1:
            continue
        identities.append({"tracks": sorted(tids), "frames": frames})
    merged_tids = {t for ident in identities for t in ident["tracks"]}
    for tid, n in sorted(track_frames.items(), key=lambda kv: -kv[1]):
        if tid not in merged_tids and tid not in track_embs and n >= MIN_FRAMES:
            identities.append({"tracks": [tid], "frames": n})
    # stable identity ids in order of first appearance
    for idx, ident in enumerate(
            sorted(identities, key=lambda d: min(track_first[t]["first_t"] for t in d["tracks"]))):
        ident["identity"] = f"P{idx + 1}"
        cx = sum(track_pos[t][0] for t in ident["tracks"]) / max(1, sum(track_pos[t][2] for t in ident["tracks"]))
        cy = sum(track_pos[t][1] for t in ident["tracks"]) / max(1, sum(track_pos[t][2] for t in ident["tracks"]))
        ident["mirror_suspect"] = in_roi(cx, cy, MIRROR_STRIP)
        ident["carrying_frames"] = sum(track_carry.get(t, 0) for t in ident["tracks"])
        ident["mean_pos"] = [round(cx, 2), round(cy, 2)]

    # --- similarity report (threshold justification) ---
    merged_pairs = [s for (_a, _b, s) in pair_sims
                    if dsu.find(_a) == dsu.find(_b)]
    split_pairs = [s for (_a, _b, s) in pair_sims
                   if dsu.find(_a) != dsu.find(_b)]
    sim_report = {
        "threshold": REID_MERGE_THRESH,
        "track_pairs": len(pair_sims),
        "pairs_merged": len(merged_pairs),
        "merged_min": min(merged_pairs) if merged_pairs else None,
        "merged_mean": round(sum(merged_pairs) / len(merged_pairs), 3) if merged_pairs else None,
        "split_max": max(split_pairs) if split_pairs else None,
        "split_mean": round(sum(split_pairs) / len(split_pairs), 3) if split_pairs else None,
        "top_pairs": sorted(pair_sims, key=lambda p: -p[2])[:10],
    }
    with open(OUT / "reid_similarity.json", "w") as fh:
        json.dump(sim_report, fh, indent=2)

    # --- scoring demo (labelled logic test, not real events) ---
    real = [i for i in identities if not i["mirror_suspect"]]
    scores = {i["identity"]: IdentityScore(i["identity"]) for i in identities}
    feed = demo_events([i["identity"] for i in real])
    for ev in feed:
        if ev["identity"] in scores:
            scores[ev["identity"]].apply(ev)
    for ev in feed:
        if ev["identity"] in scores:
            scores[ev["identity"]].apply(ev)

    # --- check-in demo ---
    # Production rule first: link tracks to check-ins by entry (edge +
    # time window). On this clip it links ~nothing — the clip starts
    # mid-session, nobody enters on camera. That is the honest result.
    log = CheckInLog()
    for mid in list(DEMO_MEMBERS):
        log.check_in(mid, 0.0)
    prod_links = log.link_tracks(track_first)
    # Demo fallback (labelled): the clip starts mid-session, so simulate
    # that the 5 longest real identities checked in just before it.
    # This shows the named-scoreboard mechanism, not a real entry.
    demo_links = {}
    longest_real = sorted(real, key=lambda d: -d["frames"])[:5]
    for ident, mid in zip(longest_real, list(DEMO_MEMBERS)[:len(longest_real)]):
        demo_links[ident["tracks"][0]] = mid
    board = named_scoreboard(
        [{"identity": i["identity"], "tracks": i["tracks"]} for i in identities],
        demo_links, {pid: s.score for pid, s in scores.items()})
    for row in board:
        row["score"] = scores[row["identity"]].score

    for ident in identities:
        ident["score"] = scores[ident["identity"]].score
        ident["member"] = next(
            (r["member"] for r in board if r["identity"] == ident["identity"]),
            "Unlinked — INCONCLUSIVE")

    summary = {
        "processed_frames": pidx,
        "raw_track_ids": len(track_frames),
        "identities": len(identities),
        "real_identities": len(real),
        "mirror_identities": len(identities) - len(real),
        "production_rule_links": len(prod_links),
        "demo_scoreboard": board,
        "identities_detail": identities,
    }
    with open(OUT / "reid_identities.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(json.dumps(sim_report, indent=2))


if __name__ == "__main__":
    main()
