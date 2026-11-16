#!/usr/bin/env python3
"""Create reviewable person-box proposals for an extracted video frame set."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.15)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    review_dir = args.output / "review"
    review_dir.mkdir(exist_ok=True)
    model = YOLO(str(args.model))
    images = sorted(args.images.glob("*.jpg"))
    proposals = {}
    sheet = np.full((4 * 360, 3 * 640, 3), 255, dtype=np.uint8)
    for index, path in enumerate(images):
        frame = cv2.imread(str(path))
        result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=[0], verbose=False)[0]
        height, width = frame.shape[:2]
        boxes = []
        thumbnail = cv2.resize(frame, (640, 360))
        for box, confidence in zip(result.boxes.xyxy, result.boxes.conf):
            x1, y1, x2, y2 = [float(value) for value in box]
            boxes.append({"xyxy": [round(x1 / width, 5), round(y1 / height, 5),
                                    round(x2 / width, 5), round(y2 / height, 5)],
                          "confidence": round(float(confidence), 4)})
            cv2.rectangle(thumbnail, (int(x1 * 640 / width), int(y1 * 360 / height)),
                          (int(x2 * 640 / width), int(y2 * 360 / height)), (0, 255, 0), 2)
            cv2.putText(thumbnail, f"{confidence:.2f}",
                        (int(x1 * 640 / width), max(12, int(y1 * 360 / height) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.putText(thumbnail, path.stem, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 3)
        cv2.putText(thumbnail, path.stem, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 0), 1)
        proposals[path.name] = boxes
        slot = index % 12
        sheet[(slot // 3) * 360:(slot // 3 + 1) * 360,
              (slot % 3) * 640:(slot % 3 + 1) * 640] = thumbnail
        if slot == 11 or index == len(images) - 1:
            cv2.imwrite(str(review_dir / f"sheet_{index // 12 + 1:02d}.jpg"), sheet)
            sheet[:] = 255
        print(f"{index + 1}/{len(images)} {path.name}: {len(boxes)} boxes", flush=True)
    (args.output / "person_proposals.json").write_text(json.dumps(proposals, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
