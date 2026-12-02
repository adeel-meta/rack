"""Saved rack / mirror / rail calibration.

Native coordinates are 2560x1440. If outputs/calibration.json is missing,
the callers keep the historical hardcoded polygons.
"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
CAL_PATH = BASE / "outputs" / "calibration.json"

DEFAULTS = {
    "native": [2560, 1440],
    "rack": [[1870, 380], [2100, 370], [1950, 1440], [1570, 1440]],
    "mirror": [[0, 252], [397, 252], [397, 662], [0, 662]],
    "railNear": [1740, 1420],
    "railFar": [2040, 490],
}


def load_calibration():
    """Return the saved calibration, or the hardcoded defaults."""
    if not CAL_PATH.is_file():
        print(f"calibration: no file at {CAL_PATH} — using hardcoded defaults", flush=True)
        return json.loads(json.dumps(DEFAULTS))
    data = json.loads(CAL_PATH.read_text())
    out = json.loads(json.dumps(DEFAULTS))
    for key in ("rack", "mirror", "railNear", "railFar"):
        if key in data:
            out[key] = data[key]
    print(
        f"calibration: loaded {CAL_PATH}\n"
        f"  rack {out['rack']}\n"
        f"  mirror {out['mirror']}\n"
        f"  rail {out['railNear']} -> {out['railFar']}",
        flush=True,
    )
    return out
