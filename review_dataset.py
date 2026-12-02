#!/usr/bin/env python3
"""Pre-training dataset review for ALL Rack (reviewer-side tool).

The user assembles the training set himself (Roboflow dumbbell+barbell export,
merged via training_pack/merge_datasets.py or by hand). When he sends the
dataset for review, run this against the extracted directory:

    python3 review_dataset.py /path/to/dataset [--json]

Expects a YOLO-format dataset with data.yaml at the root:
    path: /abs/root        # or relative paths resolved against the data.yaml dir
    train: images/train
    val: images/val
    names: [person, dumbbell, weight_plate]

Checks (mechanical part of the pre-training review checklist):
  1. class list vs the expected [person, dumbbell, weight_plate]
     (weight_plate required for Cam 3, person for the second edge model)
  2. per-split image counts and per-class box counts (balance)
  3. images with no label file / label files with no image
  4. train/val filename overlap -> leakage flag
  5. label sanity: malformed lines, out-of-range class ids, boxes fully
     outside [0,1], zero-area or degenerate boxes, suspiciously tiny boxes
Writes a text report to stdout; --json also dumps machine-readable summary.
Exit code 0 = no blocking issues, 1 = blocking issues found, 2 = usage/data error.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

EXPECTED = ["person", "dumbbell", "weight_plate"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="Review an ALL Rack YOLO dataset before training.")
    p.add_argument("dataset", help="dataset root dir (must contain data.yaml)")
    p.add_argument("--json", action="store_true", help="also print JSON summary")
    return p.parse_args()


def load_data_yaml(root):
    dy = os.path.join(root, "data.yaml")
    if not os.path.isfile(dy):
        # Roboflow exports sometimes use data.yml
        dy = os.path.join(root, "data.yml")
    if not os.path.isfile(dy):
        return None, f"no data.yaml/data.yml found in {root}"
    if yaml is None:
        return None, "pyyaml not installed"
    with open(dy) as f:
        cfg = yaml.safe_load(f) or {}
    return cfg, None


def resolve_split(root, cfg, key):
    """Return (images_dir, labels_dir) for a split key, or (None, reason)."""
    base = cfg.get("path") or root
    if not os.path.isabs(base):
        base = os.path.join(root, base)
    rel = cfg.get(key)
    if not rel:
        return None, f"data.yaml has no '{key}' entry"
    img_dir = rel if os.path.isabs(rel) else os.path.join(base, rel)
    if not os.path.isdir(img_dir):
        return None, f"split dir missing: {img_dir}"
    # label dir mirrors images dir: replace a path component 'images' with 'labels'
    parts = os.path.normpath(img_dir).split(os.sep)
    try:
        i = parts.index("images")
        lab_dir = os.sep.join(parts[:i] + ["labels"] + parts[i + 1:])
    except ValueError:
        lab_dir = img_dir + "_labels"
    return (img_dir, lab_dir if os.path.isdir(lab_dir) else None), None


def list_images(img_dir):
    out = {}
    for fn in sorted(os.listdir(img_dir)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in IMG_EXTS:
            out[stem] = os.path.join(img_dir, fn)
    return out


def read_label(path, nc):
    """Return (boxes, problems). boxes: list of (cls, x, y, w, h)."""
    boxes, problems = [], []
    with open(path) as f:
        for ln, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            toks = line.split()
            if len(toks) != 5:
                problems.append(f"line {ln}: expected 5 fields, got {len(toks)}")
                continue
            try:
                cls = int(toks[0])
                x, y, w, h = map(float, toks[1:])
            except ValueError:
                problems.append(f"line {ln}: non-numeric value")
                continue
            if not (0 <= cls < nc):
                problems.append(f"line {ln}: class id {cls} out of range [0,{nc})")
                continue
            if w <= 0 or h <= 0:
                problems.append(f"line {ln}: degenerate box w={w} h={h}")
                continue
            if x < 0 or x > 1 or y < 0 or y > 1:
                problems.append(f"line {ln}: center outside [0,1]")
            if x - w / 2 < -0.05 or x + w / 2 > 1.05 or y - h / 2 < -0.05 or y + h / 2 > 1.05:
                problems.append(f"line {ln}: box substantially outside image bounds")
            boxes.append((cls, x, y, w, h))
    return boxes, problems


def review_split(name, img_dir, lab_dir, names):
    nc = len(names)
    images = list_images(img_dir)
    label_files = {}
    if lab_dir:
        for fn in sorted(os.listdir(lab_dir)):
            if fn.lower().endswith(".txt"):
                label_files[os.path.splitext(fn)[0]] = os.path.join(lab_dir, fn)
    per_class_boxes = Counter()
    per_class_images = Counter()
    no_label, empty_label, orphan_label = [], [], []
    label_problems = defaultdict(list)
    tiny_boxes = Counter()
    total_boxes = 0
    for stem in images:
        lp = label_files.get(stem)
        if lp is None:
            no_label.append(stem)
            continue
        boxes, probs = read_label(lp, nc)
        for pr in probs:
            label_problems[os.path.basename(lp)].append(pr)
        if not boxes and not probs:
            empty_label.append(stem)
            continue
        if not boxes:
            continue  # malformed: already recorded under label_problems
        seen = set()
        for cls, x, y, w, h in boxes:
            per_class_boxes[names[cls]] += 1
            seen.add(names[cls])
            total_boxes += 1
            if w * h < 0.0004:  # < ~2% of image edge each side
                tiny_boxes[names[cls]] += 1
        for c in seen:
            per_class_images[c] += 1
    for stem in label_files:
        if stem not in images:
            orphan_label.append(stem)
    return {
        "images_dir": img_dir,
        "labels_dir": lab_dir,
        "n_images": len(images),
        "n_labeled": len(images) - len(no_label),
        "per_class_boxes": dict(per_class_boxes),
        "per_class_images": dict(per_class_images),
        "total_boxes": total_boxes,
        "images_without_label": len(no_label),
        "empty_label_files": len(empty_label),
        "orphan_label_files": len(orphan_label),
        "files_with_label_problems": len(label_problems),
        "tiny_boxes": dict(tiny_boxes),
        "_samples": {
            "images_without_label": no_label[:5],
            "empty_label_files": empty_label[:5],
            "orphan_label_files": orphan_label[:5],
        },
        "_label_problems": {k: v[:3] for k, v in list(label_problems.items())[:5]},
    }


def main():
    args = parse_args()
    root = os.path.abspath(args.dataset)
    report_lines = []
    blocking = []

    def say(s=""):
        report_lines.append(s)

    if not os.path.isdir(root):
        print(f"ERROR: not a directory: {root}", file=sys.stderr)
        return 2

    cfg, err = load_data_yaml(root)
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2

    names = cfg.get("names")
    if isinstance(names, dict):  # ultralytics dict form {0: person, ...}
        names = [names[k] for k in sorted(names)]
    names = [str(n) for n in (names or [])]
    nc = cfg.get("nc", len(names))

    say("=== ALL Rack pre-training dataset review ===")
    say(f"dataset root : {root}")
    say(f"data.yaml    : names={names} nc={nc}")
    say("")

    # 1. class list check
    say("--- 1. class list ---")
    if names == EXPECTED:
        say(f"OK: classes exactly {EXPECTED}")
    else:
        missing = [c for c in EXPECTED if c not in names]
        extra = [c for c in names if c not in EXPECTED]
        if missing:
            msg = f"BLOCKING: missing classes {missing}"
            if "weight_plate" in missing:
                msg += " (required for Cam 3 plate-left-loaded rule)"
            if "person" in missing:
                msg += " (needed unless COCO person runs as second edge model)"
            blocking.append(msg)
            say(msg)
        if extra:
            say(f"note: extra classes vs plan {extra} (ok if intentional, e.g. barbell merged into dumbbell)")
        if not missing and names != EXPECTED:
            say(f"note: same set, different order: {names}")
    say("")

    # 2-5. per-split review
    splits = {}
    for key in ("train", "val"):
        res, err = resolve_split(root, cfg, key)
        if err:
            say(f"--- split '{key}': {err} ---")
            if key == "train":
                blocking.append(f"BLOCKING: train split unusable: {err}")
            say("")
            continue
        img_dir, lab_dir = res
        if lab_dir is None:
            say(f"--- split '{key}': labels dir not found next to {img_dir} ---")
            blocking.append(f"BLOCKING: no labels dir for split '{key}'")
            say("")
            continue
        splits[key] = review_split(key, img_dir, lab_dir, names)
        s = splits[key]
        say(f"--- 2-5. split '{key}' ---")
        say(f"images: {s['n_images']} total, {s['n_labeled']} with label files")
        say("per-class boxes : " + json.dumps(s["per_class_boxes"]))
        say("per-class images: " + json.dumps(s["per_class_images"]))
        if s["images_without_label"]:
            say(f"images without label file: {s['images_without_label']} e.g. {s['_samples']['images_without_label']}")
        if s["empty_label_files"]:
            say(f"empty label files (background imgs, ok if intentional): {s['empty_label_files']}")
        if s["orphan_label_files"]:
            say(f"label files with no image: {s['orphan_label_files']} e.g. {s['_samples']['orphan_label_files']}")
            blocking.append(f"BLOCKING: {s['orphan_label_files']} orphan label files in '{key}' (dead labels)")
        if s["files_with_label_problems"]:
            say(f"label files with problems: {s['files_with_label_problems']}")
            for fn, probs in s["_label_problems"].items():
                say(f"  {fn}: {probs[0]}")
            blocking.append(f"BLOCKING: malformed labels in '{key}' split (see above)")
        if s["tiny_boxes"]:
            say(f"suspiciously tiny boxes (<0.04% area): {json.dumps(s['tiny_boxes'])} — spot-check these")
        say("")

    # balance check on train
    if "train" in splits:
        t = splits["train"]
        say("--- balance (train) ---")
        boxes = t["per_class_boxes"]
        if boxes:
            tot = sum(boxes.values())
            for c in names:
                n = boxes.get(c, 0)
                say(f"  {c}: {n} boxes ({100.0*n/tot:.1f}%) in {t['per_class_images'].get(c,0)} images")
            vals = [boxes.get(c, 0) for c in names]
            if min(vals) == 0:
                blocking.append("BLOCKING: a class has ZERO boxes in train")
            elif max(vals) > 20 * max(min(vals), 1):
                say("  WARNING: >20x imbalance between most/least frequent class — consider sampling weights")
        say("")

    # 4. leakage
    if "train" in splits and "val" in splits:
        say("--- 4. train/val leakage ---")
        tr = set(list_images(splits["train"]["images_dir"]))
        va = set(list_images(splits["val"]["images_dir"]))
        overlap = sorted(tr & va)
        if overlap:
            blocking.append(f"BLOCKING: {len(overlap)} filenames appear in BOTH train and val (leakage), e.g. {overlap[:5]}")
            say(f"BLOCKING: {len(overlap)} overlapping filenames, e.g. {overlap[:5]}")
        else:
            say("OK: no filename overlap between train and val")
        say("")

    say("=== verdict ===")
    if blocking:
        say("BLOCKING ISSUES:")
        for b in blocking:
            say(f"  - {b}")
    else:
        say("No blocking issues found by the mechanical checks.")
    say("Manual checks still needed: 8-10 labeled samples eyeballed for box tightness,")
    say("dense-rack frames represented, Cam 3 plate scenarios covered.")

    text = "\n".join(report_lines)
    print(text)
    if args.json:
        print("\n--- JSON ---")
        print(json.dumps({"names": names, "nc": nc, "blocking": blocking, "splits": splits}, indent=2))
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
