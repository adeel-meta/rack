# ALL Rack — Detection Baseline Report

Date: 2026-10-19. CPU-only inference baselines. **No training was performed.**
Client CCTV footage was not available, so all tests run on public sample images.

## 1. What was tested

| # | Experiment | Model checkpoint | Classes kept | Purpose |
|---|-----------|------------------|--------------|---------|
| 1 | Baseline A — persons | `models/yolov8n.pt` (COCO-pretrained, Ultralytics) | `person` | Person detection quality on gym images |
| 2 | Baseline B — dumbbells | `models/yolov8n-oiv7.pt` (OpenImages V7-pretrained, Ultralytics) | `Dumbbell` (class 175) | Whether a stock OpenImages model sees dumbbells |
| 3 | Exp3 — open-vocabulary probe | `models/yolov8s-worldv2.pt` (YOLO-World v2, Ultralytics) | text prompts: `dumbbell`, `weight plate`, `barbell` | Probe open-vocab detection + pre-labeling potential |

Confidence threshold: 0.25 everywhere. Single-threaded CPU inference (`torch.set_num_threads(1)`).

## 2. Dataset

**Source:** Wikimedia Commons API (openly licensed images), queried 2026-10-19 with:
- `dumbbell rack` (14), `dumbbells gym` (12), `leg press machine` (12), `smith machine gym` (12)

50 images, 6.8 MB total, 800px thumbnails, stored in `data/samples/` with per-file
provenance (title, author, license, source URL) in `data/samples/MANIFEST.json`.
Scripts: `scripts/download_samples.py`.

Note: several `smith machine gym` results are exercise-diagram illustrations rather
than photos — kept in the set and flagged here instead of silently dropped.

## 3. Aggregate stats

**Baseline A — persons (yolov8n, COCO), n=50, conf>=0.25**

| Metric | Value |
|---|---|
| Images with ≥1 person | 16 / 50 |
| Images with 0 persons | 34 / 50 |
| Total person boxes | 26 |
| Mean person confidence | 0.679 |

Person detection behaves as expected: fires on photos containing people, silent on
equipment close-ups, diagrams and book covers.

**Baseline B — dumbbells (yolov8n-oiv7, OpenImages V7 class 175), n=50, conf>=0.25**

| Metric | Value |
|---|---|
| Images with ≥1 dumbbell | **0 / 50** |
| Images with 0 dumbbells | **50 / 50** |
| Total dumbbell boxes | **0** |

Zero detections even on textbook dumbbell-rack photos. Spot-check at conf>=0.05 on
`sample_10.jpg` (dense dumbbell rack): top OIv7 outputs were `Camera` 0.18/0.12
(nonsense); COCO called the dumbbell ends `donut` 0.31. The OpenImages `Dumbbell`
class was evidently trained on isolated, large dumbbells — it has ~zero recall on
dense rack scenes. **Stock OIv7 is not a usable dumbbell baseline for this project.**

Per-image details: `outputs/baseline_stats.json`. Annotated images: `outputs/annotated/`.

## 4. YOLO-World probe (Exp3) — qualitative note

Model `yolov8s-worldv2.pt`, prompts `dumbbell` / `weight plate` / `barbell`,
conf>=0.25, 10 images → **0 boxes for all three prompts on every image**
(`outputs/world_stats.json`, annotated in `outputs/annotated/world/`).
Spot-checks at conf>=0.05 on clear dumbbell photos also returned nothing, while a
control prompt (`person`) fired correctly (0.62) — so the model runs; it genuinely
does not associate these prompts with the gym equipment in these images.

**Verdict:**
- YOLO-World does **not** find dumbbells the OIv7 baseline missed — both score zero
  here. It is not a shortcut around fine-tuning for the rack-camera views.
- As a **pre-labeling assistant** for future fine-tuning data it is still worth one
  more try on *client CCTV footage* (fixed angle, consistent scale) with tuned
  prompts (e.g. `a black dumbbell`, `hex dumbbell`), because open-vocabulary models
  can bootstrap annotations when the visual domain is narrow. On generic web photos
  it contributed nothing in this probe.
- Cost note: running YOLO-World auto-pulled a 338 MB CLIP text-encoder download —
  factor that into any edge-deployment sizing.

## 5. Honest limitations

1. **Public web images, not client CCTV.** Different angles, lighting, framing and
   compression than the fixed gym cameras. Nothing here predicts CCTV performance.
2. **Inference baselines only — no training.** No fine-tuning, no domain adaptation.
3. **No tracking.** Frame-level boxes only; no ByteTrack/BoT-SORT, no person–equipment
   association, no state machine, no event logic.
4. **No ground-truth labels.** Counts below are raw detector outputs; precision/recall
   cannot be computed without annotations.
5. **Small sample (n=50).** Directional signal only.
6. **Detector accuracy ≠ project accuracy.** Per the SOW, acceptance is measured on
   event-level metrics (Event Precision/Recall, Attribution Accuracy,
   False Attribution Rate, INCONCLUSIVE Rate), not on detector mAP.

## 6. Files

- `scripts/detect_baseline.py` — baselines A+B
- `scripts/world_probe.py` — Exp3 open-vocabulary probe
- `scripts/download_samples.py` — sample downloader
- `outputs/baseline_stats.json` — per-image + aggregate stats (A+B)
- `outputs/world_stats.json` — per-image stats (Exp3)
- `outputs/annotated/` — annotated images (A+B)
- `outputs/annotated/world/` — annotated images (Exp3)
- `.venv/` — Python 3.12 venv: torch 2.8.0+cpu, torchvision 0.23.0+cpu, ultralytics 8.4.182

## 7. Environment notes (honest)

- The 500 MB download budget was **exceeded** (~0.9–1 GB fetched). Breakdown:
  torch 2.8.0+cpu wheel ~200 MB (PyPI's default torch 2.14.1 CUDA wheel is 554 MB and
  repeatedly failed on this VM's flaky network, so torch was pinned to the CPU index
  build); ultralytics + deps (opencv-headless, matplotlib, scipy, polars…) ~150 MB;
  YOLO-World auto-pulled a **338 MB CLIP text encoder** on first run (unavoidable for
  the Exp3 probe); model checkpoints 39 MB; sample images 6.8 MB.
- `/tmp` on this VM is a 512 MB tmpfs — pip unpacking overflowed it; installs were
  run with `TMPDIR=~/workspace/all-rack/.tmp` (cleaned up afterwards).
- pip's resolver tried to replace the `+cpu` torch with the CUDA build (2 GB+ of
  nvidia wheels) because `torchvision` pins `torch==2.8.0` exactly; worked around with
  `--no-deps` installs. Worth knowing if this venv is ever rebuilt.
