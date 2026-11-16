#!/usr/bin/env python3
"""Inspect raw primary-model detections in short windows across a long video."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from app.cv.detector import AllRackDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--windows", default="40:50,280:290,580:590,880:890,1180:1190")
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    detector = AllRackDetector()
    if detector._yolo_model is None:
        raise RuntimeError("Primary model did not load")
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError("Could not open video")
    native_fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(native_fps / args.fps))
    start_time = time.time()
    rows = 0
    with (output / "raw_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for window_id, bounds in enumerate(args.windows.split(",")):
            start, end = [float(value) for value in bounds.split(":")]
            capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
            index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if timestamp > end:
                    break
                if index % step == 0:
                    raw = detector._run_raw_torch_yolo(
                        detector._yolo_model, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                        conf_thresh=0.35,
                    )
                    detections = [
                        {"class": detector.class_names.get(class_id, str(class_id)),
                         "confidence": round(confidence, 4),
                         "box": [round(value, 5) for value in box]}
                        for class_id, confidence, box in raw
                    ]
                    stream.write(json.dumps({"window": window_id, "timestamp_sec": round(timestamp, 2),
                                             "detections": detections}) + "\n")
                    stream.flush()
                    rows += 1
                    if rows % 20 == 0:
                        print(f"Analyzed {rows} frames; video time {timestamp:.1f}s", flush=True)
                    if index in (0, step * 10, step * 18):
                        annotated = cv2.resize(frame, (960, 540))
                        for item in detections:
                            x1, y1, x2, y2 = item["box"]
                            cv2.rectangle(annotated, (int(x1 * 960), int(y1 * 540)),
                                          (int(x2 * 960), int(y2 * 540)), (0, 255, 0), 2)
                            cv2.putText(annotated, f"{item['class']} {item['confidence']:.2f}",
                                        (int(x1 * 960), max(14, int(y1 * 540) - 4)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                        cv2.imwrite(str(output / f"raw_{window_id}_{int(timestamp)}.jpg"), annotated)
                index += 1
    capture.release()
    metadata = {"model": detector.model_path, "video": args.video, "width": width,
                "height": height, "native_fps": native_fps, "sample_step": step,
                "windows": args.windows, "frames_analyzed": rows,
                "processing_time_sec": round(time.time() - start_time, 2),
                "threshold": 0.35, "scope": "primary checkpoint only; no specialist, motion fallback, or tracker"}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
