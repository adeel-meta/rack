#!/usr/bin/env python3
"""Speed fix (2026-12-02): export + INT8-quantize the pipeline's ONNX models.

1. Export yolov8n.pt -> yolov8n.onnx (ONNX Runtime is faster than PyTorch
   on CPU for inference).
2. INT8 dynamic-quantize the three ONNX models the identity pipeline uses:
     yolov8n.onnx            -> yolov8n-int8.onnx
     weights/dumbbell-v3.onnx -> weights/dumbbell-v3-int8.onnx
     models/yolo26n-reid.onnx -> models/yolo26n-reid-int8.onnx
   The pipeline prefers the *-int8.onnx file when it exists and falls back
   to FP32 otherwise, so a bad quantize is reverted by deleting the file.

Dynamic quantization only quantizes weights (not activations), so the
speedup on conv-heavy YOLO models is modest (~1.2-1.5x). The big win is
the imgsz 960 -> 640 change in the pipeline (~2x). Combined target:
~2.5-3x total, i.e. the 3-min test.webm in ~8-10 min instead of ~22 min.

Usage (on the PC, from the project root):
  .venv/bin/python scripts/quantize_models.py
"""
import os
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

BASE = Path(__file__).resolve().parent.parent

MODELS = [
    ("yolov8n.onnx", "yolov8n-int8.onnx"),
    ("weights/dumbbell-v3.onnx", "weights/dumbbell-v3-int8.onnx"),
    ("models/yolo26n-reid.onnx", "models/yolo26n-reid-int8.onnx"),
]


def size_mb(p):
    return p.stat().st_size / 1e6


def main():
    # 1. Export yolov8n.pt -> yolov8n.onnx (skip if already exported).
    pt = BASE / "yolov8n.pt"
    onnx = BASE / "yolov8n.onnx"
    if not onnx.is_file() and pt.is_file():
        from ultralytics import YOLO
        print(f"exporting {pt.name} -> {onnx.name} ...", flush=True)
        YOLO(str(pt)).export(format="onnx", imgsz=640, dynamic=False)
        print(f"exported {onnx.name} ({size_mb(onnx):.1f} MB)", flush=True)
    elif onnx.is_file():
        print(f"{onnx.name} already exists ({size_mb(onnx):.1f} MB), "
              f"skipping export", flush=True)
    else:
        print(f"WARNING: {pt} not found, cannot export yolov8n.onnx")

    # 2. INT8 dynamic-quantize each ONNX model.
    for src_name, dst_name in MODELS:
        src = BASE / src_name
        dst = BASE / dst_name
        if not src.is_file():
            print(f"SKIP {src_name}: not found")
            continue
        if dst.is_file():
            print(f"{dst_name} already exists ({size_mb(dst):.1f} MB), "
                  f"skipping")
            continue
        print(f"quantizing {src_name} ({size_mb(src):.1f} MB) -> "
              f"{dst_name} ...", flush=True)
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
        print(f"  -> {dst_name} ({size_mb(dst):.1f} MB)", flush=True)
    print("done")


if __name__ == "__main__":
    main()
