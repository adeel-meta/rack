# Frame Extraction & Benchmark Plan — ALL Rack (run when 3 raw clips arrive)

Target: run Exp1 + Exp2 in ~30 minutes on the client's machine or this VM, show the PM numbers.

## 0. What we need from the client (already requested)

2–5 min RAW clip per camera (original CCTV/RTSP quality, NOT WhatsApp-compressed):
- cam1 = Dumbbell Rack Area
- cam2 = Secondary Dumbbell Rack Area
- cam3 = Leg Press + Guided Squat Machine Area

Name files: `cam1_raw.mp4`, `cam2_raw.mp4`, `cam3_raw.mp4`.

## 1. Extract frames (5 min)

```bash
cd ~/workspace/all-rack
source .venv/bin/activate          # or: pip install opencv-python ultralytics
python scripts/extract_frames.py --video /path/to/cam1_raw.mp4 --camera cam1
python scripts/extract_frames.py --video /path/to/cam2_raw.mp4 --camera cam2
python scripts/extract_frames.py --video /path/to/cam3_raw.mp4 --camera cam3
```

Produces per camera:
- `frames/<camera>/uniform/` — 1 fps extraction (full coverage, for Exp1/Exp2 scoring)
- `frames/<camera>/diverse/` — 300 stratified frames spread across the clip (labeling pool for Exp4)

## 2. Run Exp1 + Exp2 (20 min)

```bash
python scripts/detect_baseline.py --input frames/cam1/uniform --camera cam1
python scripts/detect_baseline.py --input frames/cam2/uniform --camera cam2
python scripts/detect_baseline.py --input frames/cam3/uniform --camera cam3
```

- Exp1: yolov8n (COCO) person detection — expect >95%.
- Exp2: yolov8n-oiv7 dumbbell detection — count rack dumbbells found vs visible.
- Annotated outputs go to `outputs/annotated/<camera>/` for PM review.

## 3. Decision rule

| Exp2 dumbbell recall/precision on rack | Verdict |
|---|---|
| ≥ 85% | OIV7 baseline may suffice for MVP; fine-tune later for edge cases |
| < 85% | Exp4 required: label 200–300 diverse frames, fine-tune small YOLO |

This is the normal outcome — published gym studies hit 90–95% only *after* fine-tuning.

## 4. Exp4 labeling (if needed)

- Label ONLY: `person`, `dumbbell` (+ `weight_plate` if Camera 3's rule needs it — pending Discovery).
- Do NOT label racks/machines — those become fixed ROI polygons at calibration.
- Speed tip: use the YOLO-World probe (Exp3) as a pre-labeling assistant, then correct in CVAT / Label Studio / Roboflow.
- Diverse frame pool from step 1 already covers: empty rack, removal, return, floor placement, multi-person, occlusion, varied light — pick across it.

## 5. What NOT to do

- No permanent dumbbell serial IDs — temporary track IDs only (ByteTrack), reason on slot events.
- No rack/machine detection training — fixed polygons, geometry checks only.
- No auto-demerit on INCONCLUSIVE attribution (SOW 5.8).
