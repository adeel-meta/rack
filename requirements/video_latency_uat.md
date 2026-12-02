# Video latency UAT: `test2.mkv`

## Test setup

- Source: 2560×1440 H.264 MKV, 682.28 seconds, reported average 28.58 FPS.
- Environment: Docker CPU backend with four visible CPUs and no CUDA device.
- Analysis: CAM_01, no saved calibration, 1 FPS model and rule sampling.
- The optional CCTV dumbbell checkpoint is unavailable: its configured mount is a directory, so only the primary model ran. Equipment accuracy cannot be certified from this run.

## Findings

| Measurement | Before | Optimized |
| --- | ---: | ---: |
| 300-frame profile wall time | 140.56 s | 11.69 s |
| Model calls in that profile | 100 | 11 |
| Model time in that profile | 130.45 s | 3.92 s |
| CPU threads | 4 | 2 |
| 30-second excerpt API run | — | 40.58 s before linear resize; 28.76 s in the final build |
| Full `test2.mkv` API run | — | 612.41 s for 682.15 s of video content |

The previous pipeline ran inference every third source frame even when 1 FPS was selected. Inference dominated its runtime. On ten representative frames, reducing the model input from 640 to 416 pixels changed the high-confidence class distribution from mostly class 0 to entirely class 2. The optimized setup retains the trained 640-pixel input.

## Applied strategy

1. Use the selected sample FPS for both inference and station rules. Keep every readable frame in the output video, with tracker predictions between model samples.
2. Set CPU inference to two threads by default, with `YOLO_CPU_THREADS` available for another host. Two threads measured about 0.4 seconds per inference; four measured about 1.3 seconds on this host.
3. Resize to 960×540 before drawing annotations. Use linear scaling for the display output; model input remains unchanged.
4. Stream the latest JPEG preview continuously and publish motion frames between inference samples. A 30-frame live stream sample had a mean interval of 0.19 seconds and a maximum interval of 0.57 seconds.
5. Use source capture timestamps for rule timing and retime the final MP4 to the decoded video span. The full UAT artifact contains all 18,913 readable frames and plays for 682.15 seconds. That artifact was retimed after the full run; the final code path was validated end to end on the excerpt.

## Limits

CPU inference still pauses the sequential preview briefly during each model call. True zero-latency detection at every source frame requires a faster validated model or hardware acceleration. The missing optional dumbbell checkpoint must be restored before judging equipment detection. The MKV has variable frame timing; the output now preserves its overall decoded duration, but the raw-video encoder uses uniform frame intervals rather than each source frame's individual time gap. No labeled ground truth was supplied, so this UAT verifies throughput and playback rather than detection accuracy.

## Further optimization

The video writer now pipes annotated frames directly to H.264 using `libx264` at the measured `veryfast`/CRF 22 setting. A stream-copy remux applies the source duration correction, avoiding the previous MP4V intermediate and second video encode. The live preview is 640×360 JPEG at quality 80; the delivered annotated MP4 remains 960×540.

| UAT check | Previous setup | Direct H.264 | Primary model in CPU channels-last layout |
| --- | ---: | ---: | ---: |
| 30-second excerpt processing | 28.76 s | 23.07 s | 19.91 s |
| Full source processing | 612.41 s | 494.28 s | Not rerun full length |
| Full annotated MP4 size | 102.14 MB | 55.83 MB | Same encoder |
| Sample live preview JPEG | 257 KB | 62 KB | Same preview format |

The direct H.264 full run kept all 18,913 frames and produced a playable 682.147-second file. On 12 frames spread across the source, CPU channels-last lowered mean model time from 0.337 to 0.292 seconds; both layouts produced the same high-confidence class counts (49 class 0 and 41 class 2). The final short API run retained the earlier 80 Person detections and 0.8096 average confidence. The backend suite passed 28 tests.
