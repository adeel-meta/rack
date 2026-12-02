# Track first, then identify

The runtime uses the installed Ultralytics `BYTETracker`, implementing high-score association followed by low-score recovery from [ByteTrack](https://github.com/FoundationVision/ByteTrack). `lap>=0.5.12` is an explicit dependency. People use ByteTrack; equipment retains the existing object tracker and station rules.

## Body and identity state

Uploaded video jobs target 5–10 model updates per source second, default 5. Webcam/saved-video diagnostics target 5 updates per second with one HTTP request in flight. Actual analysis rate depends on this machine's processing time; playback keeps its independent source clock and normal speed.

Each body has a camera-local label such as `CAM_01_T_12`. A new camera starts unverified. Every recording/session also has a unique tracking run ID: identical local labels in different recordings do not identify the same person. Ambiguous association starts a new identity epoch and clears prior crops/identity. Reliable body continuity preserves verification through hidden faces and short occlusion. Appearance cannot transfer a member ID between cameras.

## Crop collection and the single recognition batch

1. YOLO person boxes feed ByteTrack, including lower-confidence boxes for existing-track recovery; weak boxes cannot start tracks.
2. Unverified tracks are probed with YuNet at most once every 0.5 source seconds. Detection and quality checks run separately from SFace feature inference.
3. Reject missing/multiple faces, faces with a minimum dimension below 40px, pronounced landmark-based yaw/roll, poor illumination, and aligned-face sharpness below 35 Laplacian variance. The quality gates are provisional pilot settings, not an identity-accuracy measurement.
4. Retain only the three best aligned crops, ranked by face size, frontal landmark geometry, and sharpness. All three must come from different source frames. The online collection window lasts at least 1.5 seconds from the first accepted crop, allowing better crops to replace weaker ones. At track retirement or recording end, a shorter window can still resolve if three qualifying frames were collected.
5. Run SFace once per retained crop in **one batch per stable track segment/gallery version**, not on every tracking frame. Each crop must agree on the same distinct enrolled member and pass cosine score **0.60** and runner-up margin **0.08**. Three individual comparisons are required; averaging weak frames into a match is not permitted.
6. Release retained pixels after the batch. A failed batch stays unknown until a new identity segment, enrollment/gallery version, or test session. Continuous face contradiction monitoring is not performed after the one batch; ambiguous body association still invalidates identity. Active/checked-in enrollment eligibility is refreshed during processing.

“Best” means best observed in the collection window, with end-of-track finalization; an online system cannot select future lifetime-best frames before they have arrived. Pixels remain bounded in memory and are not saved. Embeddings/crops are absent from API responses.

## Deferred event identification

An equipment event persists its body actor roles, local track ID, identity epoch, and tracking run ID in `event_metadata`, even while member identity is pending. A later verified track fills its offender/restorer and primary member fields and records the identity score and source time. Generated reports are refreshed from the resulting event records.

Links require the same run, camera, track, and identity epoch. Ambiguous/occluded equipment actions and operator overrides cannot be reassigned by this resolver. End-of-recording unresolved links become unknown. Identity resolution does not change the compliance outcome, endorse an event, enable automatic points, or apply penalties; pilot scoring remains disabled.

## Diagnostic API

`POST /api/cv/webcam/{camera}/detect` returns local track labels, identity epochs, retained sample counts, batch status, and quality feedback. `retired_identities` includes identities resolved as a short track exits.

At natural video end, `POST /api/cv/webcam/{camera}/sessions/{uuid}/finish` finalizes remaining candidates, returns verified member summaries, and discards the session. It is idempotent. Stop uses the existing DELETE endpoint to cancel/discard work. The UI shows local track count, peak simultaneous detections, and verified members.
