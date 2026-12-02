#!/bin/bash
# ALL Rack — Operator Console. One command to start.
# Serves the API + frontend on http://0.0.0.0:8000
# Uses the all-rack venv (ultralytics/torch/cv2/onnxruntime + fastapi).
set -e
cd "$(dirname "$0")"
exec ../.venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000
