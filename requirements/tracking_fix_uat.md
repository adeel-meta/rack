# Source-aligned tracking check

Date: 2026-11-06. Source: CAM_01 upload `cam_01_dce0d162b3eb.mkv`, excerpt 328–340 s. The diagnostic uses an uncalibrated run and rolls back its database session.

The pipeline applies each sampled detection to its own source frame before advancing. The tracker uses source timestamps, measures velocity between actual observations, and retains unmatched tracks internally without drawing them. Retention expires by elapsed source seconds. A conservative containment check suppresses aligned torso fragments inside another person box.

At 1 FPS, the final check processed all 12 sampled frames and retained all 360 output frames at 30 FPS. Each sample's first rendered timestamp matched its input timestamp: maximum measured source-frame lag was 0.0 s. The foreground person retained ID 1 throughout all 12 samples. The nested torso detection at excerpt second 4 was suppressed; adjacent people remained separately detected. Output: `/media/clips/annotated_cam_01_55BB0841.mp4`.

The run took 9.13 wall seconds for 12 video seconds. Earlier measurements under concurrent load took substantially longer, so this is not a universal real-time guarantee. Preview delivery can pause during a model call; old detections are no longer painted on newer video frames. Full-clip identity behavior and severe occlusions remain outside this short check.

Validation: 42 backend tests passed with application code and tests mounted into a temporary backend container; frontend production build passed. Regression cases cover timestamp-based walking velocity, occlusion reassociation, source-time expiry, hiding failed-match ghosts, and nested torso suppression while preserving adjacent people.
