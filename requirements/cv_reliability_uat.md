# CAM_01 detection, tracking, and calibration audit

## Root causes and changes

- The gym checkpoint has no useful person detections on the prior camera check. Person inference remains the local COCO YOLOv8n specialist; gym and dumbbell models retain equipment responsibilities. All networks now share one production detector instance rather than loading twice.
- The person specialist used the equipment NMS threshold because COCO Person is class 0. It now uses the person threshold (0.65), as does person merging. The 640 letterboxed input and inverse coordinate mapping are retained. Small-person minimum box dimensions are relaxed; the person limit increases from 8 to 30 boxes per frame. Nested upper-body duplicates are removed while separate adjacent boxes remain.
- Boxes between 0.12 and 0.25 can refresh a spatially and visually matching existing ID. They never create new IDs. A distant person's raw score is not raised or presented as calibrated probability. Motion-only tracks require repeated observations before display or rule attribution, and their overlay says `motion` instead of presenting an invented model score.
- Appearance now uses two body-region HSV histograms instead of three channel averages. Association processes strong observations first, then weak observations. Lost tracks can match their last observed position if motion stopped during occlusion. The four-second source-time retention is independent of sampling frequency. Unmatched tracks remain hidden while retained internally. IDs are local to one run and include equipment allocations; a large numeric ID is not a count of unique people. Severe crowd occlusion can still switch IDs.
- The workout polygon was accidentally also a detection ROI. It no longer crops detections: only an explicit detection ROI or the camera default controls inference, even in detection-only mode. Rule zones and detection regions therefore have separate purposes.

## Calibration findings and workflow

The saved CAM_01 JSON had `calibrated: true`, normalized polygons, and reference dimensions, but no reference video. Earlier runs also selected detection-only mode, which displayed `UNCALIBRATED`. That flag alone was insufficient proof of valid calibration.

`GET /api/cv/calibration-status/CAM_01?filename=<upload>` now reports validity and actionable errors. Saving rejects missing files, incorrect camera/source dimensions, repeated vertices, negligible-area or self-intersecting polygons, and invalid coordinates. Successful saves persist camera ID, source, dimensions, version, and timestamp in PostgreSQL. Pipeline initialization independently checks source and geometry before calibrated rules run. Detection-only runs explicitly display `DETECTION ONLY`.

Upload the intended fixed-camera video, review the retained draft outlines on its actual frame, draw rack/floor/workout polygons as needed, and select **Save calibration**. Reloading restores the saved geometry and verified status. A different video requires review and another save; drafts are retained without silently declaring them valid. Custom detection and ignore regions survive editor saves. This is image-space zone calibration; it does not estimate camera intrinsics, homography, or distances in meters. The old incomplete database calibration was not silently promoted to valid.

## Measured sequence comparison

Date: 2026-11-06. Same 12-second CAM_01 excerpt (`backend/media/analysis/tracking_diagnostic_clip.mp4`, source interval 328–340 s), 30 FPS, sampled at 1 FPS. Both checks decoded 360 frames and processed 12 samples.

| Measure | Before | After |
| --- | ---: | ---: |
| Mean inference latency | 427 ms | 428 ms |
| p95 inference latency | 488 ms | 460 ms |
| Decode + detection + tracking throughput | 46.7 FPS | 44.5 FPS |
| Distinct displayed IDs | 3 | 3 |
| Foreground ID 1 observations | 12/12 | 12/12 |
| Distant ID 3 observations | 8/12 | 10/12 |

Throughput excludes annotation rendering, preview delivery, and video encoding. The sample count is small and machine load varies. These observation counts demonstrate continuity, not independent detection recall or identity accuracy. No independently reviewed person-ID sequence annotations were supplied; precision, recall, full-clip ID switches, and fragmentation remain unmeasured for this clip. The earlier COCO-proposed 62-frame labels are not used as an independent acceptance score.

## Reproduction and acceptance

Run from the repository root:

```sh
docker compose run --rm --no-deps -e PYTHONPATH=/app -v ./backend/tests:/app/tests:ro backend pytest -q tests
docker compose run --rm --no-deps -e PYTHONPATH=/app backend python scripts/diagnose_person_tracking.py --video /app/media/analysis/tracking_diagnostic_clip.mp4 --camera CAM_01 --seconds 12 --sample-fps 1 --output /app/media/analysis/cam01_check.json
```

For an independent score, add `--annotations /path/reviewed_tracks.json`. The file is a list of sampled frames: `[{"timestamp_sec":0,"people":[{"id":"person-A","bbox":[0.1,0.2,0.3,0.8]}]}]`. Use normalized full-frame boxes and maintain the same reviewed person ID through occlusions. Match timestamps to the diagnostic's recorded source times. The command reports IoU-0.5 precision/recall, misses, false positives, identity switches, and fragmentation on annotated frames only. It writes no database records.

Regression tests exercise real calibration save/reload in an isolated database, invalid references and geometry, weak-score continuation without noise births, stopped-motion recovery after occlusion, motion confirmation, neighboring-person NMS, coordinate transforms, and diagnostic metric calculations. Calibration and identity accuracy require visual review on the intended camera; tests do not prove semantic correctness of manually drawn rack boundaries.

Final verification: **55 backend tests passed**; frontend production build passed.

Recommended starting settings: `PERSON_CONF_THRESHOLD=0.25`, `PERSON_TRACKING_CONF_THRESHOLD=0.12`, `PERSON_NMS_IOU=0.65`, `PERSON_TRACK_BUFFER_SEC=4`, 640-pixel inference, 1 FPS model sampling, two CPU inference threads. Raising sampling rate costs additional model calls. Retain the existing buffered preview; sustained slow processing changes preview playback speed while the final output retains source timing. The optional dumbbell checkpoint mount currently points at a directory and remains unavailable; supply its real weight file to assess specialist equipment performance.
