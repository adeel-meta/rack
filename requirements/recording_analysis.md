# Complete recording analysis

`backend/scripts/analyze_identity_recording.py` is a read-only diagnostic for whole recordings. It uses the existing COCO person model, ByteTrack and best-crop SFace resolver. It does not create camera/station records, compliance events, or points. In particular, supplying `--camera CAM_04` labels this offline diagnostic; it does not configure a fourth production camera or equipment ROI.

Install `backend/requirements-analysis.txt` on top of a working backend environment. Export the existing person checkpoint, then analyze local files:

```bash
PYTHONPATH=backend python backend/scripts/export_person_model.py \
  --output /data/models/person_fp32.onnx

PYTHONPATH=backend python backend/scripts/analyze_identity_recording.py \
  --videos /data/cam04/part01.mkv /data/cam04/part02.mkv \
  --offsets 0 ORIGINAL_CUT_TIME_SECONDS --camera CAM_04 \
  --model /data/models/person_fp32.onnx --runtime onnx \
  --fps 5 --threads 2 --output /data/cam04/analysis
```

Use the configured backend `DATABASE_URL`; credentials are not written to output. The gallery contains currently eligible active, checked-in, enrolled members. It refreshes every 30 source seconds for this offline diagnostic. This is not a historical attendance roster and does not establish who was present in old recordings. Production eligibility invalidation remains separate from this analysis tool.

Offsets must reference the original camera timeline. At a keyframe-aligned split, use the first video packet's original source time; container durations may include overlapping subtitle cues. The same tracker remains alive across consecutive chunks, so the artificial file boundary does not reset its IDs or crop window.

Optional VAAPI decoding is enabled with `--hardware-decode`; `--vaapi-device` and `--vaapi-driver` are configurable. Probe decoder/driver support before using this option. The software decode path is the default. OpenVINO is an optional separately installed experimental runtime; benchmark it before choosing it.

For source gaps, supply `--timing-audit timing.json` containing:

```json
{"gaps": [{"before_sec": 100.0, "after_sec": 101.034}]}
```

The FPS filter repeats images over missing source frames. Gap intervals, plus a one-sample guard, are excluded from new detections and face confirmation. Their output rows remain marked `source_gap` and contain no observed tracks. ByteTrack advances across the elapsed source interval at the next real detection; tracks still expire by time since their last observation.

Use `--ignore-zones masks.json` to test fixed sites such as mannequins and mirrors. The file is a JSON array of polygons, each with at least three `[x, y]` points normalized to the original frame. Detections whose box centers fall in these polygons are excluded. Review the masks on representative frames to avoid suppressing people who pass in front of displays. Use `--no-fuse-score` or `--new-track-threshold` for comparison runs on labeled sequences. The summary records the masks and association settings used.

For the reviewed CAM_04 recording, `qa/cam_04_display_ignore_zones.json` contains draft center masks for the two displays on the left wall. Apply them with `--ignore-zones qa/cam_04_display_ignore_zones.json` and recheck their position if the camera moves or the input is cropped.

A substantially smaller person box can continue a recent track during a brief occlusion if its position and appearance agree and no other person or detection competes for the match. These output rows mark that track as `partial_observation`. The displayed box follows the visible fragment while prediction retains the last reliable body dimensions. Partial observations provide no new face samples, and equipment actions involving a partial actor are treated as ambiguous.

The tool preserves original-resolution face crops in bounded in-memory windows, streams frame metadata to `frames.jsonl`, emits `progress.json`, saves periodic annotated scene snapshots, and writes per-part/global summaries. No face crops, embeddings, or gallery vectors are saved. Numeric summaries/catalogues scale with recording length, while decoded images are processed one at a time. An existing results directory is rejected to avoid silently overwriting an earlier run.

Compare optimized inference with the native model on representative frames before interpreting results. A faster rectangular input or quantized export can change detections even when model weights are unchanged. Trajectories are not a people census. Without independently labeled tracks and identities, HOTA, IDF1, false-match rates, and recognition recall are unmeasured.
