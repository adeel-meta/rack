# ALL Rack — Build Plan (corrected, 2026-10-22)

Architecture (per diagram, accepted): 3 PoE IP cameras (RTSP) → **Jetson Orin Nano edge**
(YOLO detector + ByteTrack + state machine, on-device) → events via HTTPS REST →
**FastAPI + PostgreSQL** cloud, **S3** for clips → **Admin dashboard** (compliance status,
events, INCONCLUSIVE review queue).

Already done (carries over, do not redo):
- Detection baselines Exp1–Exp3 on public images + 2 test clips — stock YOLO scores ZERO
  on dense racks → fine-tuning is mandatory (~/workspace/all-rack/REPORT.md)
- Training pack (train.py, merge_datasets.py, Colab notebook) — ~/workspace/all-rack/training_pack/
- Frame extraction plan for when footage arrives

## Phase 0 — Discovery (Day 1–2) — GATING
- [ ] State definitions confirmed by client — docs/STATE_DEFINITIONS.md (DRAFT sent)
- [ ] Cam 3 rule confirmed: "plates left loaded = non-compliant" (working definition)
- [ ] Grace period values per rule (Discovery number)
- [ ] Camera models / RTSP / ONVIF confirmed; test streams when access is given
      (cannot be done from here — needs site/camera access)
- [ ] Identity mechanism decided (check-in / QR-RFID / visual continuity / face) — OPEN
- [ ] PM clarification: SOW §21 "4–6 weeks" vs signature page "24 WEEKS" — OPEN
- [ ] The "1915 + 2251 images" from the other plan — NOT in this workspace; user to provide

## Phase 1 — Data Setup (Day 3–5)
- Classes FINAL: `person`, `dumbbell`, `weight_plate` — ONLY these.
  Racks/machines are fixed ROI polygons (calibration), never detection classes.
- Sources: (a) labeled frames from client footage [highest value], (b) Roboflow public
  gym sets (needs user's API key), (c) any user-provided image sets once delivered
- Merge + clean with training_pack/merge_datasets.py → merged/data.yaml

## Phase 2 — Model (fine-tune)
- YOLOv8m @ imgsz 1280 on Colab T4 (train_colab.ipynb) — gate: dumbbell recall ≥ 85%
  on held-out CLIENT frames
- Export best.pt + ONNX

## Phase 3 — Edge pipeline (Jetson)
- Detector → ByteTrack (temporary IDs) → zone/slot occupancy engine →
  state machine (docs/STATE_DEFINITIONS.md) → attribution → event emitter
- Offline-capable; events queued and synced when link is up

## Phase 4 — Cloud + Dashboard
- FastAPI events ingestion API (auth) → PostgreSQL (events, members, scores)
- S3 clip storage (DB stores paths only)
- Admin dashboard: Green/Amber/Red compliance, events list + clip playback,
  INCONCLUSIVE review queue (resolve & annotate)

## Phase 5 — Acceptance (SOW §12, event-level)
- Event Precision / Recall, Attribution Accuracy, False Attribution Rate,
  INCONCLUSIVE Rate — measured on client footage, NOT detector mAP
