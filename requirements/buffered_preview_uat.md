# Buffered running-preview check

2026-11-06. The running view now uses one multipart JPEG stream instead of repeatedly downloading the latest snapshot. The producer retains a bounded sequence of source-timed annotated frames, up to 30 FPS. The viewer buffers approximately two source seconds and paces frames to the measured production rate. Slow CPU inference can therefore lower preview playback speed without freezing the timestamp at every model call. The final MP4 retains the source frame rate and source-aligned detections.

The 12-second CAM_01 tracking excerpt produced 360 preview frames. A newly connected viewer began near the latest two-second buffer and received 359 frames. Production had a maximum 1.131 s frame gap; viewer delivery had a mean gap of 56 ms, p95 of 73 ms, and maximum of 83 ms. These are backend stream-delivery timings under the measured load, not browser paint timings or a guarantee for every CPU/network load. A slow connection that falls outside the bounded buffer must catch up.

Artifacts: `backend/media/analysis/verify_buffered_preview.py` and `buffered_preview_check.json`. The diagnostic rolls back its database session. Validation: 43 backend tests passed, including buffering, frame order, and pacing of burst-produced frames; frontend production build passed.
