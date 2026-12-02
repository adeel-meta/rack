#!/usr/bin/env python3
"""ALL Rack open-vocabulary probe (Exp3, inference only, CPU).

Runs yolov8s-worldv2 on a subset of sample images with text prompts
"dumbbell", "weight plate", "barbell" (conf >= 0.25). Saves annotated
images to outputs/annotated/world/ and writes outputs/world_stats.json.

Usage:  /path/to/.venv/bin/python scripts/world_probe.py
"""
import glob
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(BASE, "data", "samples")
OUT_IMG = os.path.join(BASE, "outputs", "annotated", "world")
OUT_JSON = os.path.join(BASE, "outputs", "world_stats.json")
CONF = 0.25
PROMPTS = ["dumbbell", "weight plate", "barbell"]
N_IMAGES = 10  # subset

os.makedirs(OUT_IMG, exist_ok=True)


def main():
    import torch
    torch.set_num_threads(1)
    from ultralytics import YOLO

    print("loading yolov8s-worldv2 ...", flush=True)
    model = YOLO(os.path.join(BASE, "models", "yolov8s-worldv2.pt"))
    model.set_classes(PROMPTS)

    images = sorted(glob.glob(os.path.join(SAMPLES, "sample_*.jpg")))[:N_IMAGES]
    per_image = []
    for path in images:
        fname = os.path.basename(path)
        r = model.predict(path, conf=CONF, verbose=False)[0]
        boxes = []
        for b in r.boxes:
            cls = int(b.cls[0])
            boxes.append({
                "label": r.names[cls],
                "conf": round(float(b.conf[0]), 3),
                "xyxy": [round(float(v), 1) for v in b.xyxy[0]],
            })
        import cv2
        img = cv2.imread(path)
        colors = {"dumbbell": (255, 0, 0), "weight plate": (0, 165, 255), "barbell": (0, 0, 255)}
        for bx in boxes:
            x1, y1, x2, y2 = [int(v) for v in bx["xyxy"]]
            c = colors.get(bx["label"], (0, 255, 0))
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            cv2.putText(img, "%s %.2f" % (bx["label"], bx["conf"]), (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
        cv2.imwrite(os.path.join(OUT_IMG, fname), img)
        counts = {p: sum(1 for b in boxes if b["label"] == p) for p in PROMPTS}
        per_image.append({"file": fname, "counts": counts, "boxes": boxes})
        print("%s: %s" % (fname, counts), flush=True)

    totals = {p: sum(i["counts"][p] for i in per_image) for p in PROMPTS}
    stats = {"model": "yolov8s-worldv2.pt (open-vocabulary)", "prompts": PROMPTS,
             "conf_threshold": CONF, "n_images": len(per_image),
             "total_boxes": totals, "per_image": per_image}
    with open(OUT_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
