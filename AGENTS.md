# Repository Guidelines

## Project Structure

ALL Rack uses CAM 04 footage to detect dumbbell takes and returns and score re-racking. `scripts/calibrate_slots.py` defines the rail slots and `scripts/analyze_slots.py` detects per-slot events. `scripts/analyze_segment.py` provides total-count diagnostics. `identity/` contains tracking, check-in, and scoring logic.

`backend/app.py` serves the FastAPI API and the HTML, CSS, and JavaScript in `backend/static/`. `console/` ships a separate offline Bun console with bundled assets in `console/dist/`. Models live in `weights/` and `models/`, sample images in `data/samples/`, and training tools in `training_pack/`. Analysis and demo artifacts go in `runs/` and `outputs/`.

## Local Development

Run commands from the repository root. If rebuilding the environment, create it with `python3 -m venv .venv`. Install the API dependencies with `.venv/bin/python -m pip install -r backend/requirements.txt` and add `ultralytics`, `torch`, `opencv-python`, `onnxruntime`, and `numpy` for video analysis.

- `bash backend/start.sh` serves the FastAPI console on port 8000. Check `/api/health` for a startup smoke test.
- `sh console/start-console.sh` starts the offline console on port 8130 with Bun on your PATH. On Windows, use `console/start-console.bat` with the bundled runtime.
- Calibrate from a full-rack frame, then run `scripts/analyze_slots.py` with the resulting `--slots` JSON. See the command examples in `README.md`. Supply an authorized clip locally.

## Coding Style

Use four-space indentation, `snake_case` functions, and `UPPER_SNAKE_CASE` constants in Python. Match the two-space indentation and `camelCase` functions in `backend/static/app.js`.

## Testing

Run `.venv/bin/python scripts/test_counted_rack.py` for synthetic held-item and duplicate-box checks. Follow the `scripts/test_*.py` naming pattern for standalone checks. For scoring changes, review `events.json` and `per_frame.csv` from a short CAM 04 clip. Check that confirmed takes and returns have a carrying change within ±5 seconds of the start of the slot flip. Verify that inconclusive events leave scores unchanged, returns award the returner +1 even after grace expires, and missing items cost the taker one point after 300 seconds.

## Commits and Pull Requests

Git history is unavailable in this checkout. Use short imperative subjects such as `Fix slot calibration at alternate resolutions`. Describe the behavior change and verification, link the relevant issue when available, and include screenshots for visible console changes.
