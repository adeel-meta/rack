# Webcam and saved-video recognition tests

Open `/cameras#webcam-test` in 3-Cam Studio, choose the camera context and webcam device, and click **Start webcam test**. Allow browser camera access. Webcam capture needs `localhost` or HTTPS. Stop the test before choosing another webcam device.

For recordings, change **Test source** to **Saved video**, choose a file, and click **Start video test**. H.264 MP4 and WebM are recommended; other containers/codecs depend on browser support. No webcam permission is needed. The browser plays the file at normal speed and sends sampled JPEG frames to the same session-scoped detection/recognition endpoint. The full recording is not uploaded or persisted. The panel shows progress, peak detected person count, and independently verified members. Completion drains the playback buffer and retains the summary; **Replay video test** starts a fresh identity session. Stop, source/camera changes, and leaving the page release the video object URL and all buffers.

Saved-video analysis retains source detail up to the existing API limits (1920px maximum edge and 2,073,600 pixels), while playback bitmaps remain at most 640px. Larger videos are proportionally downscaled. Faces still need sufficient detail and a usable angle; distant, small, occluded, or unenrolled faces remain unknown.

The panel shows a live preview beside a buffered recognition preview. The second preview plays camera frames on a fixed source clock with a 1.5-second delay, targeting 24 FPS. Body analysis targets 5 FPS independently; YuNet crop searches are limited to 2 FPS per unverified track and SFace runs in one selected-crop batch. Matching body-track boxes are interpolated between observations within the same identity epoch; stale boxes are hidden when inference falls behind. Video keeps playing at normal speed during slow or failed requests. The counters distinguish playback FPS from inference FPS.

People first receive ByteTrack labels such as `CAM_01_T_12`. Three quality-ranked crops from distinct frames must agree on the same active, checked-in enrolled member at score ≥0.60 and margin ≥0.08 before their name and permanent ID appear. Pending tracks show retained sample count. Quality feedback distinguishes small, sideways, blurry, multiple, and missing faces. Verified identity follows reliable body continuity; ambiguous reassociation, a changed gallery/enrollment, and checkout invalidate it. New sessions/cameras start unverified. See [track-then-identify details](track_then_identify.md).

This diagnostic uses the already-loaded YOLOv8n COCO person model on the entire webcam frame. It accepts close-up people that occupy most of the picture. CCTV rack crops, mirror masks, equipment rules, and motion fallback are not applied. Selecting CAM_01, CAM_02, or CAM_03 labels the test context; it does not connect to that camera's RTSP source.

Frames are not saved as media or video jobs. Recognition reads the enrolled roster and stores temporary track/verification state in memory; it does not change members, compliance events, or points. Sessions expire after 60 seconds of inactivity, are capped at 32, and are explicitly discarded when the browser stops or leaves the test. Frontend bitmap buffers are bounded and released on Stop.

## API and timing

`POST /api/cv/webcam/{camera_id}/detect` accepts a multipart `file` containing JPEG or PNG, optional `session_id` (UUID), and optional `timestamp_sec` (finite, non-negative source time). The browser creates a new UUID for every Start and submits strictly increasing source times. Saved-video observations use media time and skip paused or unchanged frames; replay starts a fresh session. Omitting the session ID retains single-frame diagnostics but cannot accumulate identity confirmation across requests.

Responses include `camera_id`, image dimensions, model, person count, processing time, source timestamp, and person boxes. Each person adds `track_id`, `local_track_id`, `identity_epoch`, `face_sample_count`, `face_batch_done`, `face_batch_count`, `member_id`, `member_name`, `verification_state`, `identity_source`, `identity_score`, and `identity_reason`. The `recognition` object reports model availability and eligible roster count. Embeddings are never returned.

`DELETE /api/cv/webcam/{camera_id}/sessions/{session_id}` discards temporary state and is idempotent.

`POST /api/cv/webcam/{camera_id}/sessions/{session_id}/finish` finalizes a remaining three-crop batch at natural video end, returns verified member summaries, and discards the session. It is idempotent and does not create compliance events.

- Maximum upload: 2,000,000 bytes. Dimensions: at least 32px per side, no side above 1920px, and at most 2,073,600 pixels.
- The browser captures at most 640px playback frames into a bounded local buffer and targets five analysis requests per second. Saved-video inference separately captures source-resolution frames within API limits. Only one inference request is in flight per test. Actual analysis FPS depends on load, independently of playback cadence.
- Webcam work is bounded across clients. HTTP 429 asks the browser to retry after one second. Video and webcam inference share a lock around network execution.
- HTTP 400: unknown camera; 415: unsupported content type; 413: frame too large; 422: invalid frame or dimensions; 503: person model unavailable.
- Stop, device disconnection, page departure, and camera-context changes stop webcam tracks, release bitmaps, cancel requests, and discard the session. Inference failures/timeouts retry with a visible message while buffered playback continues.

## Recognition and playback verification — 2026-11-18

- Backend suite: **110 passed**. Eleven frontend timing/interpolation/resolution tests and the production build passed.
- Regression tests cover member name/ID confirmation, session/camera isolation, checkout, replacement, missing face models, duplicate/out-of-order timestamps, and session deletion.
- Timing tests check normal-speed source-clock selection, startup delay, box interpolation, stale-box suppression, empty scenes, and withholding future identity confirmation from earlier frames.
- Actual YuNet/SFace + YOLO/ByteTrack requests against an isolated synthetic enrollment collected three crops, ran one SFace batch, and returned `Synthetic Webcam QA · MEM-QA-WEBCAM` at score 0.8608. Subsequent frames kept the same identity without another batch. The user's own enrollment was not modified.
- Browser playback measured approximately 24 FPS while inference updated independently. Automated input uses an existing fictional QA image and black frames; it is not a physical-camera identity-accuracy measurement.
- Injecting 800ms of additional network delay produced roughly 1,020ms responses while playback remained approximately 24 FPS and member verification continued. This tests independent playback timing rather than a real-camera accuracy rate.

## Verification — 2026-11-17

- Backend suite: **85 passed**; frontend production build passed; Compose configuration validated.
- Tests cover all three camera contexts, large close-up boxes, full-frame inference, RGB conversion, zero-person results, invalid/oversized inputs, unavailable models, busy responses, capacity recovery, and absence of saved frame files.
- Actual-model requests through the running frontend proxy detected one fictional QA person at confidence `0.9537`; a black image returned zero people. These are controlled examples, not an accuracy measurement.
- A separate browser with a synthetic webcam feed exercised continuous capture, real inference, positive/empty-scene status changes, annotated output, Stop, restart, and camera-context cleanup. The feed alternates an existing fictional QA image and black frames. Physical webcam permissions and recognition of the user's actual surroundings still need checking in their browser.
