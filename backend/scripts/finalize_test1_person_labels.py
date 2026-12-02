#!/usr/bin/env python3
"""Consolidate visually reviewed person proposals into a focused YOLO validation set."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / max(1e-9, area_a + area_b - overlap)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    proposals = json.loads((root / "person_proposals.json").read_text())
    highres = json.loads((root / "highres/person_proposals.json").read_text())
    labels_dir = root / "labels/val"
    review_dir = root / "reviewed"
    labels_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(exist_ok=True)
    manual_additions = {
        "frame_0005.jpg": [(0.30, 0.27, 0.34, 0.38)],
        "frame_0225.jpg": [(0.44, 0.15, 0.47, 0.24)],
        "frame_1045.jpg": [(0.18, 0.56, 0.28, 0.83)],
    }
    manifest = {}
    sheet = np.full((4 * 360, 3 * 640, 3), 255, dtype=np.uint8)
    names = sorted(proposals)
    for index, name in enumerate(names):
        candidates = sorted(proposals[name], key=lambda item: item["confidence"], reverse=True)
        boxes = []
        for item in candidates:
            box = item["xyxy"]
            if all(iou(box, existing) < 0.50 for existing in boxes):
                boxes.append(box)
        for box in manual_additions.get(name, []):
            if all(iou(box, existing) < 0.30 for existing in boxes):
                boxes.append(list(box))
        label_lines = []
        for x1, y1, x2, y2 in boxes:
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError(f"Invalid box in {name}")
            label_lines.append(
                f"3 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
            )
        (labels_dir / name.replace(".jpg", ".txt")).write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8"
        )
        manifest[name] = {"box_count": len(boxes), "manual_additions": len(manual_additions.get(name, [])),
                          "method": "YOLOv8s proposal, overlap consolidation, contact-sheet visual review"}
        frame = cv2.imread(str(root / "images/val" / name))
        thumb = cv2.resize(frame, (640, 360))
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(thumb, (int(x1 * 640), int(y1 * 360)),
                          (int(x2 * 640), int(y2 * 360)), (0, 0, 255), 2)
        cv2.putText(thumb, name, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
        cv2.putText(thumb, name, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
        slot = index % 12
        sheet[(slot // 3) * 360:(slot // 3 + 1) * 360,
              (slot % 3) * 640:(slot % 3 + 1) * 640] = thumb
        if slot == 11 or index == len(names) - 1:
            cv2.imwrite(str(review_dir / f"sheet_{index // 12 + 1:02d}.jpg"), sheet)
            sheet[:] = 255
    (root / "annotation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(names)} frames, {sum(item['box_count'] for item in manifest.values())} person boxes")


if __name__ == "__main__":
    main()
