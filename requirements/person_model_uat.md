# CAM_01 still-person specialist check

Date: 2026-11-06. Source: `backend/media/uploads/cam_01_d292c16671d7.mkv`, sampled at 1 FPS. This is a clip check, not an independent accuracy estimate.

The local COCO YOLOv8n model found a visible nearby person at 120 s with score 0.782. At 240 s, a visible distant person scored 0.275; the person floor is therefore 0.25. The area cap and mirror ignore zone remain active.

Across 118–123 s, the nearby person retained track ID 1. Across the nearly stationary 238–242 s window, that person still retained ID 1. The distant person appeared at 240 s and retained ID 3 through 242 s. No accepted box had its center inside the CAM_01 mirror ignore zone. One transient duplicate box appeared at 119 s; this clip check does not establish full multi-person precision.

On one warmed 240 s frame, ROI/color preprocessing took 0.007 s, the gym model forward pass 0.308 s, and the person model forward pass 0.134 s. Total detection took 0.458 s, including 0.016 s of other preparation and postprocessing. The result stayed below the approximately 0.7 s target for a 1 FPS sample. These are single-frame CPU wall times and may vary with load.
