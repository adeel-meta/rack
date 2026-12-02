# Face enrollment and cross-camera identity

Place these OpenCV Zoo ONNX files in `backend/models/` before enrolling faces or processing enrolled members:

- `face_detection_yunet_2023mar.onnx` from [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- `face_recognition_sface_2021dec.onnx` from [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

The API reads `FACE_DETECTOR_PATH` and `FACE_RECOGNIZER_PATH` if the files are stored elsewhere. Review the individual model licenses and pin checksums in deployment before using downloaded weights. Unit tests inject embeddings and do not need ONNX files.

Face enrollment is available when the YuNet/SFace models are ready. Operator-key authorization has been removed for now: photo validation, enrollment, replacement, and deletion do not require a key or special header. `FACE_ENROLLMENT_ENABLED` and `FACE_ENROLLMENT_ADMIN_KEY` are no longer used. Keep `FACE_AUTO_SCORE_ENABLED=false` until camera-specific pilot validation.

The Members page supports webcam capture on HTTPS/localhost and JPEG/PNG uploads. New enrollment requires separate front, slight-left, and slight-right photos of the same member. Labels guide the operator; this is not automated pose verification or a liveness check. Photos must contain exactly one clear, well-lit face, at least 80 pixels wide/high. Files are limited to approximately 6 MB and 4096 pixels on each side. `FACE_ENROLLMENT_MIN_SHARPNESS` (default `80`, Laplacian variance on the aligned face) is a provisional blur guard; tune it alongside identity thresholds using reviewed footage. Uploads are processed in memory and only embeddings are saved.

API interfaces:

- `GET /api/face/readiness`: model availability, enrollment capability, required poses, and scoring status; no secrets or vectors.
- `POST /api/face/validate-photo`: `{ "pose": "front", "image": "data:image/jpeg;base64,..." }`. Does not store the image or require an operator key.
- `POST /api/members`: existing member fields plus optional `face_photos`. Omit photos to enroll later. Omitting `member_id` generates a collision-resistant ID. Member creation and enrollment commit together.
- `PUT /api/members/{id}/face`: `{ "face_photos": [{ "pose": "front", "image": "..." }, { "pose": "left", "image": "..." }, { "pose": "right", "image": "..." }] }`. Revalidates every image and replaces enrollment atomically; a failure preserves previous templates.
- `DELETE /api/members/{id}/face`: removes all templates while retaining the member, points, and event history.

New single-photo `avatar_base64` writes return HTTP 422. Existing stored single-photo enrollments still match and are shown as upgradeable. Public member responses add `face_sample_count` and never include embeddings.

Recognition now follows [track-then-identify](track_then_identify.md): ByteTrack at 5–10 FPS, a bounded top-three face-crop collection, and one SFace batch per stable identity segment/gallery version. Each distinct frame must agree on one member at `FACE_MIN_COSINE` (default **0.60**) and `FACE_MIN_MARGIN` (default **0.08**). These are similarity scores, not accuracy percentages. New cameras confirm faces again; clothing cannot transfer member identity. Reliable body continuity preserves a verified identity through hidden faces; ambiguous reassociation or changed enrollment/eligibility invalidates it. Body-linked equipment events can receive a later member identity without enabling points or changing the compliance decision.

Camera uploads and saved job references are separate per camera. Replacing one camera's upload cancels that camera's previous jobs only; inference remains serial. Permanent member IDs and saved history survive restarts. Equipment state and timers are local to each recording; an interrupted job must be run again. The same integer track ID in separate jobs is not evidence of the same person.

`POST /api/cv/simulate-scenario` and detection-only calls to `process_detections_step` have no BGR frames. They exercise equipment tracking and state transitions, but cannot verify faces. Uploaded-video jobs and webcam/saved-video diagnostics provide the necessary frames. Apply `backend/migrations/002_face_templates.sql` followed by `backend/migrations/003_face_samples.sql` on an existing PostgreSQL deployment before using enrollment. Startup `create_all` also creates the new table without rewriting legacy templates. No model weights or existing enrollments are modified by the migration.

The existing synthetic lookalike probe in `qa/face_uat_2026-11-03.md` exceeded the provisional similarity floor. Enrollment improvements do not establish production recognition accuracy. Keep automatic scoring off and measure false matches, missed matches, and time to confirmation on reviewed recordings from the intended cameras.
