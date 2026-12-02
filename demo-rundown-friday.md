# ALL Rack — Friday 27 Nov 2026 Office Demo Rundown

CAM 04 (dumbbell rack view). One camera, one demo. Keep it to ~5 minutes.
Updated 27 Nov ~07:00 PKT for the RETRAINED v1 model — this supersedes the
26 Nov V3 rundown. V3 (dumbbell-only, old model) is now the BACKUP only.

## What to show (in this order)

### 1. All-classes detection — the retrained model (60s video, V1 ONLY)
- File: `outputs/cam04-v1-demo/allrack-cam04-v1-all-classes-demo-4fps-h264.mp4`
  (H.264, 1280x720 — plays on phone/WhatsApp. Smoother 4 fps detection
  re-render of the 26 Nov v1 video; the user flagged the first cut laggy
  because detection ran at 2 fps. Fallback if anything is wrong with it:
  `allrack-cam04-v1-all-classes-demo-h264.mp4`, the original 10 fps cut,
  same footage and model.)
- What it shows: person (green) + dumbbell (orange, ~32/frame — the rack
  lights up now) + weight_plate (cyan) + barbell (yellow) + live counts in
  the header, plus magenta RACK zones over each rack (fixed ROI — the racks
  do not move). Frame-checked at t=30s: "Dumbbells: 32  Plates: 3
  Barbells: 7  Persons: 7".
- Numbers to quote (2-min clip, 121 frames, conf 0.25, integration run
  26 Nov ~21:48 PKT, retrained cam04cctv-v1 model, val mAP50 0.982):
  - Person: 121/121 frames, 704 detections (median 6/frame).
  - Dumbbell: 121/121 frames, 3,872 detections (was 299 with the old v3).
  - Weight plate: 121/121 frames, 355 detections (was 0 — domain gap closed).
  - Barbell: 121/121 frames, 767 detections (was 0 — domain gap closed).
  - Val mAP50: dumbbell 0.988 / plate 0.982 / barbell 0.976.
- Say: "All four classes now fire live on the rack camera — person,
  dumbbell, plates and barbell — after retraining on 405 hand-annotated
  CCTV frames from this same camera."
- The header count is detected objects per frame, NOT rack occupancy per
  slot — slot-level occupancy is still the next step (see §3).

### 2. Person tracking + identity — ReID (56s video)
- File: `outputs/reid/allrack-cam04-reid-tracking-h264.mp4`
  (H.264. NOTE: its share link expires Fri 27 Nov 8:31 PM PKT — the file
  itself is safe locally; play it from the phone, not the link.)
- What it shows: BoT-SORT + appearance ReID tracking, 39 raw tracks merged
  to 15 identities (10 real + 5 mirror reflections). IDs stay stable when a
  person walks behind the machine.
- Say: "Identity is by appearance, not face — faces on this CCTV are 25px
  wide, too small to trust. The tracker re-joins the same person after an
  occlusion instead of giving them a new ID."
- Note: mirror reflections inflate the count (3 of the 11-person peak are
  mirror images). The fix — exclude the mirror wall from the ROI — is
  already scoped; do not claim the raw count is exact.

### 3. Scoring — +1 / −1, attributed to the person
- Rule (confirmed by the user 25 Nov): return a dumbbell = +1,
  missing = −1, attributed to the person who took it. Unreliable
  attribution = INCONCLUSIVE, no auto demerit.
- ⚠️ CORRECTED 27 Nov ~14:45 PKT (18_ video, minutes 20-26, hybrid
  v1 rack + v3 carrying, outputs/scoring-events/seg_18_CAM 04(19_20-26min/):
  the scoring machinery DOES run end-to-end — 81 rack events detected,
  38 applied (+1 RETURN each), 0 MISSING, 4 pending takes, carrying signal
  works (v3 finds people holding dumbbells). BUT most events are FLICKER,
  not real take/return cycles: take→return gaps are seconds (3–35s), never
  minutes, and one track got +10 in ~2 min (impossible for real sets).
  Root cause: rack count flickers 32↔33↔34 (false positives / dumbbell held
  over the rack); real events are only 32↔31. The 2-min clip earlier showed
  0 events (quiet window). Do NOT quote "38 scoring events" — they are
  mostly noise. Fix (post-demo): longer hold (10–15s) + count only 32↔31.
- Say: "The score follows the person, not the rack. If the system cannot
  attribute a take confidently, it says INCONCLUSIVE instead of guessing."
- Do NOT claim live scoring is demonstrated on this clip. The detection
  video (step 1) is the real demo. Scoring needs either a longer clip
  with a real take AND return, or a hybrid (v1 for rack + v3 for
  carrying) — both are post-demo work.

## What changed since the 26 Nov V3 rundown (do NOT use the old numbers)

- The old rundown said plates/barbell score 0/121 and the retrain was
  "not underway". Both are now wrong: the user annotated all 405 frames
  in CVAT on 26 Nov (15,878 boxes), training v2 finished 26 Nov ~21:38
  PKT on a free Kaggle T4 (194 epochs, best 144), and the integration
  check the same evening shows all four classes on all 121 frames.
- Do NOT say "plates and barbell don't work yet" — they do now, on CCTV.
- Do NOT quote dumbbell as "105/121 frames, 299 detections" — that was
  the old Roboflow v3 model. The retrained model is 121/121, 3,872.
- Do NOT show the V3 dumbbell-only video as the main demo — it is the
  backup. The v1 all-classes video is the demo.

## The honest gaps that remain (say them before they ask)

- Rack occupancy per slot is NOT counted yet. The header counts detected
  dumbbells (~32/frame); the rack holds dozens more, and per-slot
  occupancy needs ROI + overlap per slot polygon, not the raw count.
  Class imbalance is steep (13,053 dumbbell boxes vs 1,140 plates in
  training), so expect dumbbell to be the strongest class.
- Person count is not exact: mirror reflections inflate it (see §2), and
  the ReID merge still leaves 10 identities vs the user's 4–5 real people
  (tail fragments below the 0.6 merge threshold).
- Face recognition is NOT the attribution key (same-person face similarity
  overlaps different-person similarity on this CCTV). Appearance ReID +
  entry check-in is the working identity; face is opportunistic only.
- Frame it as: "Detection on this camera is now live for all four
  classes. Next is per-slot rack occupancy and the live scoring loop."

## Do not claim

- Do not claim every rack dumbbell is counted — the header count is
  detected dumbbells only; rack occupancy per slot needs the next step.
- Do not quote the raw 11-person peak as 11 people (3 are mirror images).
- Do not show the old mp4v ReID link (does not play on phones); use the
  H.264 file only.
- Demo names on the scoreboard (Ahmed, Bilal) are placeholders, not the
  real people in the clip.
- Do not claim the scoring loop is live end to end today (see §3 caveat).

## Practical

- Both videos are H.264, play on phone/WhatsApp. Play from the phone at
  the office (do not rely on the venue Wi-Fi).
- V1 all-classes share link is valid until Sat 28 Nov ~10 PM PKT; the V3
  backup link until Sat 28 Nov 9:46 AM PKT; the ReID link until Fri 27 Nov
  8:31 PM PKT. Files are safe locally regardless of link expiry.
- If the client asks about the 3-camera scope: it was reduced to ONE camera
  (CAM 04) by agreement on 24 Nov — the SOW still says three, that is an
  open scope item, not a demo blocker.
- If they ask about RTSP/live: the demo is on recorded CAM 04 footage; live
  RTSP access is still an open item with the client.
