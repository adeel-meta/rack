#!/usr/bin/env python3
"""ALL Rack detection baseline (inference only, CPU).

For every image in data/samples/:
  (a) yolov8n (COCO-pretrained) -> keep 'person' boxes
  (b) yolov8n-oiv7 (OpenImages-pretrained) -> keep 'dumbbell' boxes (class 175)
Confidence threshold 0.25. Saves annotated images to outputs/annotated/ and
writes outputs/baseline_stats.json with per-image + aggregate stats.

Usage:  /path/to/.venv/bin/python scripts/detect_baseline.py
"""
import glob
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(BASE, "data", "samples")
OUT_IMG = os.path.join(BASE, "outputs", "annotated")
OUT_JSON = os.path.join(BASE, "outputs", "baseline_stats.json")
CONF = 0.25

os.makedirs(OUT_IMG, exist_ok=True)


def main():
    import torch
    torch.set_num_threads(1)  # keep CPU load light on this VM
    from ultralytics import YOLO

    print("loading models ...", flush=True)
    m_coco = YOLO(os.path.join(BASE, "models", "yolov8n.pt"))        # COCO-pretrained (person class)
    m_oiv7 = YOLO(os.path.join(BASE, "models", "yolov8n-oiv7.pt"))   # OpenImages-pretrained (dumbbell = class 175)

    person_name = "person"
    dumbbell_name = "Dumbbell"  # OIv7 class name

    per_image = []
    images = sorted(glob.glob(os.path.join(SAMPLES, "sample_*.jpg")))
    if not images:
        sys.exit("no sample images in %s" % SAMPLES)

    for path in images:
        fname = os.path.basename(path)
        r1 = m_coco.predict(path, conf=CONF, verbose=False)[0]
        r2 = m_oiv7.predict(path, conf=CONF, verbose=False)[0]

        persons, dumbbells = [], []
        for b in r1.boxes:
            cls = int(b.cls[0])
            if r1.names[cls] == person_name:
                persons.append({
                    "conf": round(float(b.conf[0]), 3),
                    "xyxy": [round(float(v), 1) for v in b.xyxy[0]],
                })
        for b in r2.boxes:
            cls = int(b.cls[0])
            if r2.names.get(cls, "").lower() == dumbbell_name.lower():
                dumbbells.append({
                    "conf": round(float(b.conf[0]), 3),
                    "xyxy": [round(float(v), 1) for v in b.xyxy[0]],
                })

        # annotate: draw both sets on one image
        import cv2
        img = cv2.imread(path)
        for p in persons:
            x1, y1, x2, y2 = [int(v) for v in p["xyxy"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, "person %.2f" % p["conf"], (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        for d in dumbbells:
            x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(img, "dumbbell %.2f" % d["conf"], (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        cv2.imwrite(os.path.join(OUT_IMG, fname), img)

        per_image.append({
            "file": fname,
            "person_count": len(persons),
            "dumbbell_count": len(dumbbells),
            "person_mean_conf": round(sum(p["conf"] for p in persons) / len(persons), 3) if persons else None,
            "dumbbell_mean_conf": round(sum(d["conf"] for d in dumbbells) / len(dumbbells), 3) if dumbbells else None,
            "person_boxes": persons,
            "dumbbell_boxes": dumbbells,
        })
        print("%s: persons=%d dumbbells=%d" % (fname, len(persons), len(dumbbells)), flush=True)

    n = len(per_image)
    p_imgs = [i for i in per_image if i["person_count"] > 0]
    d_imgs = [i for i in per_image if i["dumbbell_count"] > 0]
    p_confs = [p["conf"] for i in per_image for p in i["person_boxes"]]
    d_confs = [d["conf"] for i in per_image for d in i["dumbbell_boxes"]]

    stats = {
        "models": {
            "person_model": "yolov8n.pt (COCO-pretrained, class 'person')",
            "dumbbell_model": "yolov8n-oiv7.pt (OpenImages V7-pretrained, class 'Dumbbell'/175)",
        },
        "conf_threshold": CONF,
        "n_images": n,
        "aggregate": {
            "total_person_boxes": sum(i["person_count"] for i in per_image),
            "total_dumbbell_boxes": sum(i["dumbbell_count"] for i in per_image),
            "images_with_person": len(p_imgs),
            "images_with_dumbbell": len(d_imgs),
            "images_with_zero_persons": n - len(p_imgs),
            "images_with_zero_dumbbells": n - len(d_imgs),
            "mean_person_conf": round(sum(p_confs) / len(p_confs), 3) if p_confs else None,
            "mean_dumbbell_conf": round(sum(d_confs) / len(d_confs), 3) if d_confs else None,
            "max_dumbbells_in_one_image": max(i["dumbbell_count"] for i in per_image),
        },
        "per_image": per_image,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    print("wrote", OUT_JSON)


if __name__ == "__main__":
    main()
