# ALL Rack — AI-Powered Gym Compliance & Reward Platform

**Client:** Blitz Mobile Apps — Leonardo Barreto & Daruco Pacouloute
**Contract:** SOW v1.0, 2026-10-02
**Scope:** ONE camera — **CAM 04 (dumbbell rack view)**, 192.168.2.247
**Status (30 Nov 2026):** Retrain complete, demo delivered 27 Nov, scoring logic verified. **Per-slot occupancy IMPLEMENTED + VERIFIED on test.webm (30 Nov): 6 confirmed events where total counting gave 0.** Console Live Lab ported to per-slot (v19).

## 1. What this is

A computer-vision system that watches the dumbbell rack and scores gym members on re-racking:

- A dumbbell taken from the rack must be **returned within 5 minutes** (grace = 300 s) or the taker scores **−1**.
- **Returned → +1, to whoever re-racks it** (the taker or anyone else, no time limit). **Not returned in time → −1** to the person who took it.
- If attribution is unreliable, the event is **INCONCLUSIVE** — never an automatic demerit (SOW §12: acceptance is **event-level**, not detector accuracy).

## 2. Pipeline

```
Detect → State → Transition / Restoration → Person Attribution → Event → Rule / Score
```

**Event source is per-slot occupancy (30 Nov 2026).** Total-count rack level is kept only as a diagnostic — it is proven broken: on test.webm the total stayed pinned at 36/36 for the whole video (when a dumbbell is taken the model detects a different one in its place), so 0 events fired despite visible takes. Per-slot checks each of the 32 calibrated rail slots individually, so one slot going empty IS a take no matter what the model detects elsewhere. See `per-slot-occupancy-design.md` and `scripts/analyze_slots.py`.

1. **Detect** — `cam04cctv-v1` counts dumbbells + barbells on the rack (one unified level — type/weight ignored, user rule 30 Nov 2026); `dumbbell-v3` detects carried dumbbells; carried barbells come from `cam04cctv-v1` barbell boxes near a person and off the rack (no separate model); `yolov8n` + BoT-SORT/ReID tracks people.
2. **State (per-slot)** — each of the 32 rail slots is OCCUPIED when a dumbbell centre (inside the main-rack polygon, NOT inside any person's box — a held dumbbell is not on the rack) projects into its calibrated [lo, hi) rail interval. A slot must stay empty/filled for **10 s** to flip (flicker filter, forgiving reset: 1 flicker back does not cancel the hold).
3. **Transition / Restoration** — a slot going EMPTY (held 10 s) = TAKE; a slot refilling (held 10 s) = RETURN.
4. **Person Attribution** — the track whose **carrying STARTED (TAKE) or STOPPED (RETURN) within ±5 s** of the slot starting to flip. Never the nearest bystander.
5. **Event** — a slot flip confirms **only** with that carrying change. Without it, the flip is logged as `TAKE_UNCONFIRMED` / `RETURN_UNCONFIRMED` (slot noise) and is **not scored**. This rule was approved 27 Nov after a frame-by-frame footage review proved both old-logic events (23:12 RETURN, 25:36 TAKE) were detection noise.
6. **Rule / Score** — `identity/scoring.py`: RETURN = **+1** to whoever re-racks it (the returner, not the taker; no time limit, even after MISSING); **MISSING = −1** to the taker when the 300 s grace expires (`GRACE_SECONDS = 300`).

## 3. The rack is a fixed ROI, never a YOLO class

Native 2560×1440 coordinates in `scripts/analyze_segment.py`:

- `RACK_MAIN` — the long dumbbell rack on the right wall.
- `RACK_CENTER` — the centre barbell/EZ-curl rack. (Measured 29 Nov: the 32-count baseline lives **entirely on the main rack**; the centre rack contributes 0 dumbbells — its bars are not counted.)
- **Mirror fix (29 Nov):** the left-wall mirror reflects people and YOLO tracked the reflections as extra persons (mean 6.5 persons/frame in a quiet window, max 12). Person tracks whose centre falls in the mirror polygon are now excluded, and person confidence was raised 0.25 → 0.4. Verified: mean **5.88 → 3.79 (−36%)**, max 11 → 7, no real person lost.

**A new camera angle always needs the polygons redrawn.** Small angle change = polygons + verify the 32 baseline, no retrain. Large change = fine-tune on ~100–200 new-angle frames added to the existing 405.

## 4. Models

| Model | File | Role |
|---|---|---|
| cam04cctv-v1 | `weights/cam04cctv-v1.onnx` (+ `.pt` checkpoint) | Rack dumbbell count. Retrained 26 Nov on CCTV: **405 CVAT frames, 15,878 boxes, val mAP50 0.982** (Kaggle YOLO26m, best epoch 144). All 4 classes fire. |
| dumbbell-v3 | `weights/dumbbell-v3.onnx` | Carried-dumbbell detection (v1 missed in-hand dumbbells; v3 sees them). |
| yolov8n | `yolov8n.pt` | Person detection for tracking. |
| yolo26n-reid | `yolo26n-reid.onnx` | BoT-SORT ReID embeddings (see `identity/botsort_reid.yaml`). |

**Face re-ID is NOT the attribution key.** Design is BoT-SORT appearance ReID + entry check-in (`identity/checkin.py`). Face models in `models/` are experimental only.

Note: `weights/barbell-v1.*` and `weights/plates-v1.*` were trained but are **not used by the current pipeline** and are not shipped in this package.

## 5. How to run

### 5.1 Analyse a segment — per-slot (the scoring pipeline, use this)

```bash
cd all-rack
# create the venv first: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# 1. Calibrate the 32 slots once from a full-rack frame:
.venv/bin/python scripts/calibrate_slots.py "<video>" \
  --t-seconds 10 --out runs/<name>/slots.json
# 2. Run the per-slot analysis:
.venv/bin/python scripts/analyze_slots.py "<video>" \
  --slots runs/<name>/slots.json \
  --start-min 0 --end-min 3.77 \
  --process-every 30 --hold-seconds 10 \
  --grace-seconds 300 --carry-window 5 --carry-hold-seconds 3 \
  --out-dir runs/<name> --render-dir runs/<name>/frames
```

Outputs: `per_frame.csv` (saved incrementally — a VM restart loses nothing already processed) and `events.json` (confirmed slot events with slot numbers, unconfirmed noise, scores). Rendered frames in `frames/` stitch into an H.264 annotated video with `ffmpeg -framerate 5 -i frames/f%05d.jpg -c:v libx264 -pix_fmt yuv420p -movflags +faststart`.

### 5.2 Total-count analysis (diagnostic only — do not use for scoring)

`scripts/analyze_segment.py` is the old total-count pipeline (same flags as §5.1 minus `--slots`). It is kept for diagnostics and for the total-count funnel. **It cannot score on footage where the total stays pinned** (see §6, test.webm) — use per-slot (§5.1) for events.

### 5.2 Operator Console (integrated app)

`backend/` is a FastAPI backend (start with `bash start.sh`, uvicorn on `0.0.0.0:8000`) serving the Operator Console (Space `all-rack-operator-console-2`): real backend with a shared DB, persists on reload, 8 screens + Evaluation/Testing page. Settings rules feed Evaluation; confirmed events update the Dashboard/LED. **The local console's Evaluation page (`/api/evaluate`) runs per-slot since 1 Dec 2026:** it calibrates the rail slots from a full-rack frame (default t=10s, adjustable in the form) then runs `analyze_slots.py` — the same per-slot logic as §5.1. The timeline plots occupied slots, events carry slot numbers, and the job status reads the per-slot progress line. Verified end-to-end 1 Dec 2026 on a 75 s clip: 11 events, scores applied. Note: calibration trusts the detections at the calibration frame — on a re-encoded clip it found 33 slots instead of 32 (one extra detection), which shifts slot numbers; on the original CAM 04 footage it finds exactly 32. If a run reports an unexpected slot count, re-check the calibration frame.

### 5.3 Demo videos (in `outputs/`)

- Main demo: `outputs/cam04-v1-demo/allrack-cam04-v1-all-classes-demo-4fps-h264.mp4` (4 fps re-render, 60.25 s, H.264).
- ReID tracking video: `outputs/reid/` (56 s, H.264).
- Demo order: 4 fps video → ReID tracking video → scoring. Rundown: `demo-rundown-friday.md`.

## 6. Verified results (29–30 Nov 2026)

| Test | Result |
|---|---|
| Full 6-min re-run, 20–26 min, new carrying logic (29 Nov) | **0 confirmed events.** 23:12 RETURN never a level change (10 s hold filtered ~2 s flicker); 25:36 TAKE had no carrying change within ±5 s. Logic verified working end-to-end. |
| Mirror-fix verification, 25–26 min (29 Nov) | Persons mean 5.88 → 3.79, max 11 → 7; bench man still tracked; events unchanged (0 confirmed). |
| Peak-hours test, 19:30–20:00, 3 Nov (29–30 Nov) | **0 confirmed events in the busiest 30 min.** Raw rack count swings 28–32 at peak (vs 31–32 quiet); carrying signal is flickery 1–5 sample bursts. Conclusion: more footage with the same pipeline is not the next step — per-slot occupancy is. |
| test.webm (3:46, 1680×1050), total-count, grace 300s (30 Nov) | **0 events. Rack count pinned at 36/36 in all 214 frames** (32 dumbbells + 4 barbells). Persons 1–7, carrying in 86/214 frames — people ARE taking dumbbells, but the total never drops (the model swaps one detection for another). Total counting is broken on this footage. **Also found:** the video is 1680×1050, not 2560×1440 — rack/mirror polygons must be scaled to the video resolution (now automatic in both scripts), or the count collapses to 6. |
| test.webm, **per-slot**, grace 300s (30 Nov) | **6 confirmed events — per-slot WORKS.** TAKE slots 17/19/21 at t=28–29 s (track 14); RETURN slots 17/19 at t=40 s (track 20), slot 21 at t=69 s (track 17). Slots 32 → 29 → 32. Scores: track 20 **+2**, track 17 **+1**, track 14 **0** (all returned in grace). 2 unconfirmed (slot 15) correctly rejected as noise. The fix that made it work: **carried dumbbells are excluded from slot occupancy** (a dumbbell inside a person's box is held, not on the rack) — without this, per-slot also stayed 32/32. |

## 7. Honest gaps (known, not hidden)

- **Per-slot occupancy is implemented + verified (30 Nov)** on test.webm — see §6. It is now the event source (Python `analyze_slots.py` + console Live Lab). The centre-rack barbell slots are NOT tracked (barbells are counted in the total only); a separate barbell slot set is a scope question.
- **Person count** is fixed by the mirror fix above, but a small residual inflation may remain (max 7 in one verified frame).
- **Demo scoreboard names (Ahmed +1, Bilal −1) are placeholders**, not real people.
- **Centre-rack barbells are not tracked** (0 dumbbells there); tracking them needs the `barbell` class and is a scope question for the client.
- Demo feedback from 27 Nov is still awaited.

## 8. File map

```
all-rack/
├── README.md                        ← this file (project definition)
├── PROJECT_PLAN.md / REPORT.md      ← original plan & report
├── demo-rundown-friday.md           ← demo order & script (Fri 27 Nov)
├── per-slot-occupancy-design.md     ← per-slot design (pending implementation)
├── scripts/
│   ├── analyze_slots.py             ← per-slot scoring analysis (THE pipeline, use this)
│   ├── calibrate_slots.py           ← one-time 32-slot rail calibration from a full-rack frame
│   ├── analyze_segment.py           ← total-count analysis (diagnostic only, see §5.2)
│   └── ...                          ← training / tracking / review helpers
├── identity/
│   ├── scoring.py                   ← +1 / −1 rules, GRACE_SECONDS = 300
│   ├── checkin.py                   ← entry check-in (attribution)
│   └── botsort_reid.yaml            ← BoT-SORT + ReID tracker config
├── backend/                         ← FastAPI backend for the Operator Console
├── weights/                         ← model weights (see §4)
├── models/                          ← person / face / ReID model files
├── cctv-train/RESUME.md             ← retrain log (405 frames, mAP50 0.982)
├── runs/                            ← analysis evidence (per_frame.csv, events.json)
├── outputs/                         ← demo videos (main + ReID)
├── data/ / docs/ / training_pack/   ← supporting data & training pack
└── kaggle / review_dataset.py       ← training helpers
```

**Not in this package (excluded deliberately):** the Python venv (`.venv`, recreate it), `wheel-cache`, `__pycache__`, the 1.7 GB CCTV training data (`cctv-train/` bulk — log kept as `RESUME.md`), the 505 MB test clips (`test-clips/`), and the unused `barbell-v1` / `plates-v1` weights. Raw CCTV footage is not included — it stays with the source (Shuraim).

## 9. Key rules (do not change without the client)

- **Scope is ONE camera (CAM 04).** Other cameras (03, 05, 11, 12, 14) need client approval + footage + new polygons.
- **+1 / −1, 300 s (5 min) grace; +1 to whoever re-racks, no time limit** — user rule 30 Nov 2026 (was 120 s grace, +1 within grace only, 27 Nov 2026).
- **An event confirms only with a carrying change within ±5 s.** Unconfirmed = noise, never scored.
- **INCONCLUSIVE, never an auto demerit,** when attribution is unreliable.
- **'1–2 slots empty = non-compliant' is REJECTED** (SOW §5.5 grace applies; Cam 3 draft needs client confirmation).

## 10. Operator Console — local copy (NEW in this zip)

`console/` is the **same Operator Console you use on muse.ai**
(`all-rack-operator-console-2`) — all 8 pages, the same rules, the same
Live Model Lab — packaged to run on your Windows PC with no internet
needed. See `console/README.md` for the exact steps: extract, open
`console`, double-click `start-console.bat`, open
http://localhost:8130. The Live Lab loads the rack, person and ReID
models from the local files in `console/dist/assets/`. Your console
data lives in `console/data/console.db`. The Python backend
(`backend/`, http://localhost:8000) is separate and unchanged.
