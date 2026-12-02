# cam04-cctv pseudo-label retrain — RESUME NOTES (written 25 Nov 2026, ~17:45 UTC)

## Status: BLOCKED on Kaggle free-GPU queue (not a code error)
- Labeling kernel v3 has been QUEUED for ~50 min (pushed 16:51 UTC, still
  QUEUED at 17:42 UTC). It will run when a T4 frees up; do NOT re-push
  (that puts it at the back of the queue).

## What is done and verified
- Dataset `adeelumer123/cam04-frames` — READY, 405 files (87x 30oct + 318x 03nov),
  all jpg. Kaggle extracted the uploaded zip server-side.
  URL: https://www.kaggle.com/datasets/adeelumer123/cam04-frames
- Labeling kernel (v3): `adeelumer123/cam04cctv-pseudo-label-grounding-dino`
  URL: https://www.kaggle.com/code/adeelumer123/cam04cctv-pseudo-label-grounding-dino
  - v1+v2 ran but labeled 0 images: dataset mounted at
    /kaggle/input/datasets/<slug>, NOT /kaggle/input/<slug> (proven by a
    diagnostic CPU kernel). v3 fixes this with robust mount-path resolution
    (tries both paths, fails loudly with the /kaggle/input listing).
  - v1 failure mode #1: first `datasets create` (405 loose jpgs, one-by-one
    at ~60kB/s) died after ~10 min with "Dataset creation error: Internal
    error". Fix that worked: single 89MB zip upload (~30s at ~3MB/s);
    Kaggle extracted it. The loose-jpg folder is
    kaggle-pkg/cam04-frames (do NOT re-upload that way).
  - v3 push note: kernel-metadata.json id MUST equal the title-derived slug
    (`...-grounding-dino`), else push 409s. Already fixed in the file.
- Training notebook built + validated:
  `cctv-train/kaggle-pkg/cam04cctv-v1-train.ipynb` and
  `cctv-train/kaggle-pkg/train-kernel/kernel-metadata.json`
  (references dataset `adeelumer123/cam04cctv-pseudo`, which does NOT exist
  yet — it is created from the labeling kernel output after the gate passes).
- Labeling notebook builder: `cctv-train/build_label_notebook.py`
  (Grounding DINO box 0.35 / text 0.25, dumbbell-overlap filter IoU>0.5,
  80/10/10 split seed 42, 20 spot-check renders).
- CLI wrapper: `~/workspace/all-rack/kaggle` (NOT bare `kaggle`).
  Kaggle auth verified; user slug is `adeelumer123` (display name Adeel_Umer_123).

## Resume steps (in order)
1. `~/workspace/all-rack/kaggle kernels status adeelumer123/cam04cctv-pseudo-label-grounding-dino`
   When COMPLETE, download output to a fresh dir:
   `~/workspace/all-rack/kaggle kernels output adeelumer123/cam04cctv-pseudo-label-grounding-dino -p <dir>`
2. QUALITY GATE (mandatory): read `<dir>/label_summary.json` — expect
   ~3-8 boxes/image (hand labels averaged 7.5). If avg <2 or >15, or many
   zero-box images, STOP and adjust thresholds (do NOT train on junk).
   Then VISUALLY inspect the 20 `<dir>/spotcheck/*.jpg` (boxes drawn) —
   confirm plates/barbells are boxed correctly and dumbbells are NOT
   labeled as barbells. Only proceed if the spot-check looks right.
3. Upload the labeled YOLO dataset from the kernel output
   (`<dir>/cam04cctv-pseudo/` = train/val/test + data.yaml) as Kaggle
   dataset `adeelumer123/cam04cctv-pseudo` (single zip, same as step 1 —
   do NOT upload loose files). Note: rewrite data.yaml paths to
   /kaggle/input/cam04cctv-pseudo/... — the training notebook does this
   itself in Cell 2, so no manual edit needed.
4. Push the training kernel:
   `cd cctv-train/kaggle-pkg/train-kernel && ~/workspace/all-rack/kaggle kernels push`
   (YOLO26m, 300 epochs, imgsz 640, batch 16, patience 50). Monitor to
   COMPLETE, note val mAP50 from the log. Download output; place
   `cam04cctv-v1.pt` + `cam04cctv-v1.onnx` into `~/workspace/all-rack/weights/`.
5. Integration check: `scripts/cam04_integration_check.py` currently loads
   separate plates-v1.onnx / barbell-v1.onnx. The new model is ONE file
   (cam04cctv-v1.onnx, classes weight_plate=0, barbell=1) — add
   --plates/--barbell model args + class filtering (plates->weight_plate
   only, barbell->barbell only) before running. Run on the 2-min clip
   (test-clips/allrack-cam04-dumbbell-rack-2min.mp4, 1 fps, conf 0.25,
   imgsz 1280). Success bar: plates + barbell firing at conf >= 0.25
   (old models peaked 0.029 / 0.004).
6. Report: dataset + notebook URLs, labeling stats, spot-check verdict,
   val mAP50, per-class 2-min clip results.

## Known facts / gotchas
- Kaggle mounts datasets at /kaggle/input/datasets/<slug> in this runtime
  (verified by diagnostic kernel), NOT /kaggle/input/<slug>.
- Kaggle free GPU = T4 x2, ~30 GPU-h/week, resets Sat 00:00 UTC, 12h sessions.
- Roboflow: do NOT touch (86 hand annotations locked, 0 credits). No money spent.
- The labeling kernel v3 is already queued; when it completes, its output is
  downloadable with `kernels output` — nothing is lost by waiting.

## 25 Nov 2026 ~22:48 PKT — v3 ERRORED, v4 fix (main agent)
- v3 got a GPU slot (Tesla T4) but ERRORED in ~40s: `RuntimeError: cam04-frames
  dataset not found. /kaggle/input = ['datasets']; /kaggle/input/datasets =
  ['adeelumer123']`. Root cause: Kaggle mounts datasets OWNER-NESTED at
  /kaggle/input/datasets/<owner>/<slug> = /kaggle/input/datasets/adeelumer123/cam04-frames,
  but v3 only tried /kaggle/input/<slug> and /kaggle/input/datasets/<slug>.
- Fix (build_label_notebook.py, Cell 2): added the owner-nested candidate +
  a recursive glob for any dir named cam04-frames under /kaggle/input.
  Rebuilt the .ipynb, copied to kaggle-pkg/pseudo-label-kernel/, pushed as
  **kernel version 4** — status RUNNING immediately (no queue this time).
- Kernel log for v3 saved at kaggle-output-label-v3/cam04cctv-pseudo-label-grounding-dino.log.
- Next: when v4 is COMPLETE, download output with `kernels output` and
  continue from the gate (step 2 in the original resume list above).

## 25 Nov 2026 ~23:23 PKT — v4 ERRORED (transformers 5.x API), v5 fix (main agent)
- v4 got a T4 and found the dataset (FRAMES_DIR resolved correctly), but
  ERRORED at the first image: `TypeError: GroundingDinoProcessor.
  post_process_grounded_object_detection() got an unexpected keyword argument
  'box_threshold'`. Root cause: transformers 5.x renamed box_threshold ->
  threshold. Verified against the real transformers 5.24.1 source
  (downloaded to /tmp/tf524): signature is
  (outputs, input_ids, threshold=0.25, text_threshold=0.25, target_sizes, ...).
- Fix (build_label_notebook.py): post_process now uses threshold=BOX_THRESHOLD;
  Cell 1 pins transformers==5.24.1 (the version that ran). Rebuilt, pushed as
  **kernel version 5** — status QUEUED (waiting for a GPU slot again).
- Kernel log for v4 saved at kaggle-output-label-v4/cam04cctv-pseudo-label-grounding-dino.log.
- Next: when v5 is COMPLETE, download output with `kernels output` and
  continue from the gate (step 2 in the original resume list above).

## 25 Nov 2026 ~23:30 PKT — v5 ERRORED (KeyError 'barbell dumbbell'), probe running (main agent)
- v5 did NOT queue (user was right) — it ran on a T4 and labeled 99 frames,
  then ERRORED at image #100 (03nov_1822_0020). Log: kaggle-output-label-v5/.
- Root cause of the crash: Grounding DINO returned a COMBINED phrase label
  'barbell dumbbell' for one box; CLASS_ID has no such key -> KeyError at
  lines.append(f"{CLASS_ID[cls]} ..."). Fix needed: normalize labels
  (contains 'dumbbell' -> dumbbell/skip; contains 'barbell' -> barbell;
  contains 'weight plate' -> weight_plate; else drop).
- Deeper problem: the 99 label files that DID get written are ALL EMPTY
  (0 boxes total). So DINO is returning ~0 plates/barbells above
  threshold=0.35 on these frames (dumbbells are detected but skipped by
  design). Frame 03nov_1702_0001 viewed: wide gym shot, plates small/scattered,
  dumbbells prominent — threshold 0.35 may be too strict for small plates.
- Local diagnosis: transformers==5.24.1 installed (user site); probe script
  dino_probe.py runs grounding-dino-base on 3 frames (03nov_1702_0001,
  03nov_1822_0020, 30oct_1657_0001) at threshold 0.15 AND 0.35/0.25 to print
  raw boxes/labels/scores. Running in background (model download ~600MB +
  CPU inference). Await its output before choosing the v6 threshold.

## 25 Nov 2026 ~23:41 PKT — PROBE RESULT: plain DINO cannot label plates (main agent)
- Local probe (dino_probe.py, transformers 5.24.1, CPU, grounding-dino-base)
  on 3 frames, prompt "weight plate . barbell . dumbbell .":
  - 03nov_1702_0001: @0.35/0.25 = 0 boxes. @0.15 = some boxes, all dumbbell.
  - 03nov_1822_0020 (the v5 crash frame): @0.35 = 1 box, label 'barbell
    dumbbell' (score 0.386) — THE KeyError box. @0.15 = 37 boxes, mostly
    'barbell dumbbell' combined, some 'barbell'/'dumbbell', ZERO 'weight plate'.
  - 30oct_1657_0001: @0.35 = 0 boxes. @0.15 = 31 boxes, mostly
    'barbell dumbbell', one tokenizer artifact '##bell dumbbell',
    ZERO 'weight plate'.
- Conclusion: DINO does not detect 'weight plate' on these CCTV frames at any
  threshold; 'barbell dumbbell' boxes are LARGE overlapping region boxes over
  the rack, not tight object boxes. Training YOLO on these would teach big
  rack boxes, not plates/barbells — DO NOT push a v6 with this config.
- Next test (running): dino_crop_probe.py — 3 crops (plate-tree left,
  center rack, right rack) upscaled 2x, same prompt. If a crop yields real
  'weight plate' boxes, rebuild the labeling kernel with tiling/cropping.
  If not, the free pseudo-label route is a dead end for plates and the user
  must choose: (a) Roboflow credits ($60) to version his 87 hand-annotated
  images (real labels), (b) demo without plates/barbell retrain (works on
  person+dumbbell), or (c) another free labeling technique.

## 25 Nov 2026 ~23:44 PKT — CROP PROBE RESULT: DINO is a dead end for plates (main agent)
- Crop probe (dino_crop_probe.py, 3 crops of 03nov_1702_0001, 2x upscale,
  same prompt, thr 0.15):
  - plate-tree-left: 19 boxes, ZERO 'weight plate' (labels barbell/dumbbell only).
  - center-rack: 32 boxes, ZERO 'weight plate' (mostly 'barbell dumbbell').
  - right-rack: 6 boxes, ONE 'weight plate' (0.180) but box [2,654,304,939]
    is a huge region identical to a higher-score 'dumbbell' box (0.223) —
    confusion, not a real plate detection. Also a junk 'bar' label.
- CONCLUSION: Grounding DINO cannot detect 'weight plate' on these CCTV
  frames, full-frame or cropped. The free pseudo-label route is a DEAD END
  for plates. Do NOT push a DINO-based v6 — it would train YOLO on sloppy
  region boxes with zero plate labels.
- The user's 87 hand-annotated Roboflow images (650 boxes: barbell 358,
  weight_plate 292) remain the only real plate labels, but they are locked
  behind a Roboflow version = 15 credits ($60). Decision is the user's:
  (a) pay $60 for a guaranteed retrain, or (b) demo without the
  plates/barbell retrain (person + dumbbell + ReID + check-in + scoring
  already work). No further Kaggle labeling pushes until he decides.

## 26 Nov 2026 ~00:05 PKT — Dumbbell demo video DONE, upload approval timed out (main agent)
- User: "demo ready karo" (full Friday demo, not just a dumbbell clip).
- Rendered scripts/render_dumbbell_demo.py: 60s CAM 04 clip, person (yolov8n)
  + dumbbell (Roboflow v3 ONNX), boxes + live counts, 121 processed frames.
  Dumbbells 1-6/frame throughout. Re-encoded H.264 (60.5s, 1280x720,
  14.5 MB); frame t=30s visually verified: 5 dumbbells, 7 persons, boxes
  correct. Note: dumbbell boxes render BLUE (cv2 BGR), not orange —
  rundown corrected.
- Upload via remote-storage TIMED OUT (approval_expired, not approved).
  Do NOT retry until the user says so. File safe at
  outputs/dumbbell-demo/allrack-cam04-dumbbell-demo-h264.mp4.
- Demo package status: dumbbell video ready (link pending approval),
  ReID video link live (expires Fri 27 Nov 8:31 PM PKT),
  rundown at ~/workspace/all-rack/demo-rundown-friday.md.

## 26 Nov 2026 ~17:52 PKT — TRAINING STARTED (CVAT hand labels, main agent)
- User annotated ALL 405 frames in CVAT (15,878 boxes: dumbbell 13,053 /
  weight_plate 1,140 / barbell 1,685). YOLO 1.1 export verified by hand
  (405/405 label files, 0 empty). Roboflow is fully bypassed — no credits
  needed for this route.
- Kaggle dataset `adeelumer123/cam04cctv-v1` uploaded (90MB zip, train 324 /
  val 81, seed 42, data.yaml) — status ready.
  URL: https://www.kaggle.com/datasets/adeelumer123/cam04cctv-v1
- Training kernel pushed v1: `adeelumer123/cam04cctv-v1-train-yolo26m-cvat-hand-labels`
  URL: https://www.kaggle.com/code/adeelumer123/cam04cctv-v1-train-yolo26m-cvat-hand-labels
  Config: YOLO26m, 200 epochs, imgsz 640, batch 16, patience 50, 3 classes.
  Status at push: QUEUED (waiting for a T4 GPU slot). Do NOT re-push
  (that puts it at the back of the queue).
- Next: when COMPLETE, download output (cam04cctv-v1.pt + cam04cctv-v1.onnx)
  to ~/workspace/all-rack/weights/, note val mAP50 + per-class mAP50, then
  run the CAM 04 integration check (success bar: plates/barbell firing at
  conf >= 0.25 on the 2-min clip). Caveat: class imbalance is steep
  (dumbbell 13k vs plates 1.1k) — expect dumbbell to learn best.

## 26 Nov 2026 ~18:45 PKT — Training v1 ERRORED (read-only /kaggle/input), v2 RUNNING (main agent)
- v1 got a T4 (torch 2.11, ultralytics 8.4.219) and found the dataset, but
  ERRORED in Cell 2: `OSError: [Errno 30] Read-only file system` — the
  notebook tried to WRITE data.yaml into /kaggle/input (read-only).
  Dataset counts were verified before the crash (train 324/12,720 boxes,
  val 81/3,158 boxes — exact match to local).
- Fix: write data.yaml to /kaggle/working/data.yaml (writable) and train
  from that path. Re-pushed as kernel v2 — BUT the first re-push 409'd:
  kernel-metadata `id` must equal the title-derived slug
  (cam04cctv-v1-train-yolo26m-cvat-hand-labels), not the short id.
  Fixed the id, v2 pushed successfully and is RUNNING (got a GPU at once).
- Next: when v2 is COMPLETE, download output (cam04cctv-v1.pt +
  cam04cctv-v1.onnx), note val mAP50 + per-class mAP50, then run the CAM 04
  integration check (success bar: plates/barbell firing at conf >= 0.25).

## 26 Nov 2026 ~21:38 PKT — TRAINING COMPLETE + INTEGRATION CHECK VERIFIED (main agent)
- v2 COMPLETE: 194 epochs in 0.754h (~45 min), early stop (patience 50),
  best epoch 144. Val mAP50 0.982 — per-class AP50: dumbbell 0.988 /
  weight_plate 0.982 / barbell 0.976.
- Weights downloaded to ~/workspace/all-rack/weights/:
  cam04cctv-v1.pt (44MB) + cam04cctv-v1.onnx (82MB).
- CAM 04 integration check (scripts/cam04_integration_check_v1.py,
  2-min clip, 121 frames, conf 0.25, imgsz 1280, outputs/cam04-integration-v1/):
  ALL 4 classes fire on ALL 121 frames —
  person 704 total (mean 5.8), dumbbell 3,872 (mean 32.0/frame),
  weight_plate 355 (mean 2.9), barbell 767 (mean 6.3).
  Old models: dumbbell 299 total / plates 0 / barbell 0.
- Visually verified t=30s annotated frame: rack dumbbells individually
  boxed (conf 0.72–0.99), barbell rack + plates correctly boxed.
  DOMAIN GAP CLOSED. Friday 27 Nov demo can now show plates + barbell
  live on CAM 04 (not just person + dumbbell).

## 27 Nov 2026 ~11:30 PKT — SCORING EVENT ANALYSIS (full 2-min clip, main agent)
- User asked: do scoring events (+1/-1) actually fire? Ran the FULL clip
  (scripts/analyze_scoring_events.py, 561 sampled frames @4.7 fps, BoT-SORT
  + ReID person tracking, cam04cctv-v1 dumbbell, rack ROI polygons).
  Output: outputs/scoring-events/ (per_frame.csv + events.json).
- RESULT: 0 scoring events. Rack dumbbell count CONSTANT at 32 for the
  whole 2 min (min 32, max 33 — only 3 one-frame noise blips, smoothed out).
  Carrying signal = 0 frames with the v1 model. Scores all empty.
- ROOT CAUSE (two parts):
  (a) The clip is a QUIET window: it starts mid-session. The dumbbell in
      the man's hand was taken BEFORE the clip started, so there is no
      take event inside the window, and nobody returned one either.
      Even perfect detection would find no transitions here.
  (b) The v1 model MISSES in-hand dumbbells. Verified at t=30s on the
      preacher-curl man (clearly holding a black dumbbell): v1 = 0 boxes
      near him, v3 = 2 boxes (conf 0.55, 0.26). The old v3 model DID see
      carrying (ReID run 25 Nov: P1 46 frames, P2 14 frames). v1 is
      rack-perfect (32/frame) but carrying-blind — CVAT data is
      rack-dominated (13,053 boxes, mostly neat rack rows); in-hand
      dumbbells are underrepresented and look different (angle, occlusion).
- DEMO IMPLICATION: do NOT claim live scoring (+1/-1) works today. The
  rundown's "P1 +1, P2 -1" came from demo_events() (labelled/fake), and
  the carrying signal quoted there was from the OLD v3 model, not v1.
  Detection (4fps video) is the real demo; scoring is not demonstrated
  end-to-end on this clip.
- FIXES (for after the demo): (1) hybrid — v1 for rack occupancy + v3
  for carrying/attribution; (2) test scoring on a LONGER clip (18-24 min
  CAM 04 videos) that contains a real take AND return; (3) retrain v1
  with more in-hand dumbbell examples (needs more annotation).

## 27 Nov 2026 ~14:45 PKT — SCORING EVENT ANALYSIS, 18_ video segment (main agent)
- User picked the most-active video: 18_CAM 04 (3 Nov 17:02-18:22, 85 rack
  changes in the 30s scan). Ran scripts/analyze_segment.py on minutes
  20-26 (6 min, 858 sampled frames @2.38 fps), hybrid: v1 for rack count
  + v3 for carrying + yolov8n/BoT-SORT person tracking.
  Output: outputs/scoring-events/seg_18_CAM 04(19_20-26min/ (events.json).
- RESULT: 81 events detected, 38 applied scoring events — ALL RETURN +1,
  ZERO MISSING -1, 1 inconclusive, 4 pending takes. Scores across 24
  tracks (mostly +1; track 419 = +10, track 861 = +3, track 1 = +4).
- BUT — HONEST CAVEAT: most of these are FLICKER, not real take/return
  cycles. Evidence: take->return gaps are SECONDS (3-35s), never minutes.
  A real dumbbell set takes 1-5 min. Track 419 got +10 in ~2 min —
  impossible for real sets. Root cause: rack count flickers 32<->33<->34
  (false positives / a dumbbell held over the rack polygon), so the
  detector counts each flicker as a TAKE/RETURN. Real events are only
  32<->31 (rack full <-> one out); 33+ is noise. HOLD_FRAMES=3 at 2.38 fps
  is only ~1.3s — too short.
- GOOD NEWS: the scoring MACHINERY works end-to-end (events -> ledger ->
  +1), and the v3 CARRYING signal works (carrying tracks appear in events,
  e.g. [14.0], [70.0], [85.0, 97.0]). The gap is the rack-count flicker
  filter, not the scoring logic.
- FIX (post-demo): require a longer hold (10-15s) and only count 32<->31
  transitions (ignore 33+). Then re-run to get clean, real events.
  Do NOT quote "38 scoring events" at the demo — they are mostly noise.

## 27 Nov 2026 ~17:44 PKT — FIX VERIFIED on 1-min segment (main agent)
- Fixed analyze_segment.py (rack clamp to 32 + 10s hold + 120s grace),
  re-ran on 18_ video minutes 23-24 (143 frames @2.38 fps).
  Output: outputs/scoring-events/seg_18_CAM04_23-24min_FIXED/events.json.
- RESULT: 1 event (was ~14 flicker events unfixed in the same minute).
  Single RETURN 31->32 at t=1392.2s (23.2 min), track 11. No score
  applied — the TAKE happened before the segment started (rack was
  already 31 at 23.0 min), so it is RETURN_NO_TAKE (inconclusive).
  Rack min 31 / max 32 (clamp holds, no 33+). Carrying detected in
  19 frames. FIX CONFIRMED: flicker gone, only real level changes count.
- VM restarted 5x today (07:45, 10:53, 15:36, 16:30, ~17:15 PKT),
  killing the 6-min and 2-min fixed runs; the 1-min run completed.
  Incremental per_frame.csv append added so partial progress survives.
- Figma UI build STARTED 27 Nov ~17:43 PKT (coordinator subagent):
  full ALL RACK web app (FastAPI backend + Figma-exact frontend +
  Evaluation/Testing page for video upload). Backend + frontend in
  ~/workspace/all-rack/backend/.

## 27 Nov 2026 ~19:20 PKT — 6-min FIXED analysis COMPLETE (main agent)
- 18_ video minutes 20-26, fixed pipeline (clamp 32, 10s hold, 120s
  grace). Run split by VM restarts: part 1 (20-21.8 min, 260 frames)
  killed by 18:43 restart (7th today); part 2 (21.8-26 min, 601
  frames) RESUMED and COMPLETED 19:20, before the 19:49 restart (8th).
  Total 861 frames. Outputs: seg_18_CAM04_20-26min_FIXED/per_frame.csv
  (260 rows) + seg_18_CAM04_21.8-26min_FIXED/events.json.
- RESULT (honest): 1 TAKE at 25:36 (t=1536.0s, 32->31, track 526),
  PENDING — rack still 31 at 26:00, no return inside window, grace
  not expired. 0 RETURN, 0 scored. Rack min 31 / max 32 (clamp holds).
  The 81 unfixed "events" in this window were ~all flicker; only ONE
  sustained take is real. The take was still out at 26:00 — extend
  past 26:00 to catch its return.
- TAKE video rendered (25:30-26:00, 30.75s, H.264 6.9 MB):
  outputs/scoring-events/event-2536-take-h264.mp4, shared 27 Nov.
  Earlier RETURN video (23:00-23:40, 41s): event-23min-return-h264.mp4.
- FastAPI backend restarted after 18:02 wipe (health 200). Tunnels
  BLOCKED on this VM (Cloudflare 403, ngrok 403, SSH via proxy times
  out) — backend not publicly reachable; the fullstack artifact
  (all-rack-operator-console-2) is the shareable integrated app.

## 27 Nov 2026 ~20:30 PKT — Carrying-confirmation logic (user-approved)
- Footage review (frames at 23:05/23:12 + 25:30/25:36/25:42/25:59):
  TAKE at 25:36 and RETURN at 23:12 have NO visible take/return action
  and carrying=[] for the attributed track. Root cause: the rack is
  viewed obliquely, densely packed, partly occluded — count 31/32
  fluctuates from detection noise, not real take/return.
- NEW LOGIC in scripts/analyze_segment.py (user: "Yes yeh logic hi"):
  an event is confirmed ONLY if a carrying change supports it —
  TAKE needs a carrying START, RETURN needs a carrying STOP, within
  --carry-window (5s) of the rack level change. Attribution = the track
  whose carrying changed, never the nearest bystander. Unconfirmed
  changes are logged as TAKE_UNCONFIRMED / RETURN_UNCONFIRMED and NOT
  scored. New flag: --carry-hold-seconds (default 3s).
- DEBOUNCE (found by testing): the raw v3 carrying signal itself
  flickers frame-to-frame (track 1.0 in/out of carrying on consecutive
  samples), so a raw start/stop is not a real pick-up/put-down. A
  transition only counts when the new state holds for
  --carry-hold-seconds (3s = 7 samples). Streaks count CONSECUTIVE
  samples only (a 1-frame gap resets the streak — this was a real bug
  found in v3: the streak accumulated across non-consecutive samples).
- VERIFIED by simulation on the v4 run's saved per_frame.csv (133 rows,
  t=1380-1435.4): debounced carrying STARTS = [], STOPS = [] — the
  RETURN at 23:12 (t=1392.2) is REJECTED as unconfirmed noise. The
  logic is correct. (Full v4 1-min re-run was killed by the 9th VM
  restart at 134/144 rows, 93% — the simulation on its saved data is
  the verification.)
- NEXT: re-run the full 6-min (20-26) with the new logic to find REAL
  (carrying-confirmed) events; the old 1 TAKE / 0 RETURN result used
  the unconfirmed logic and is superseded.
