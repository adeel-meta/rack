"""Pull the three trained Roboflow YOLO26m weights via the Inference SDK.

Uses the workspace API key from env RF_API_KEY (never written to disk).
Prints where each model's weights were cached so the CAM 04 integration
run can load them with ultralytics directly.
"""
import os

from inference import get_model

MODELS = {
    "dumbbell-v3": "dumbbell-2qjfy-k2alo/3",
    "plates-v1": "weightlifting-plates-tcnof/1",
    "barbell-v1": "all-gym-equo/1",
}

api_key = os.environ["RF_API_KEY"]

for name, model_id in MODELS.items():
    print(f"--- {name} ({model_id}) ---", flush=True)
    model = get_model(model_id=model_id, api_key=api_key)
    print("loaded:", type(model).__name__, flush=True)
    inner = getattr(model, "model", None)
    if inner is not None:
        print("inner:", type(inner).__name__, flush=True)
        for attr in ("ckpt_path", "model_path", "weights"):
            if hasattr(inner, attr):
                print(f"  {attr} = {getattr(inner, attr)}", flush=True)

print("--- cached .pt files ---", flush=True)
os.system("find ~/.cache -name '*.pt' -newer ~/workspace/all-rack/weights 2>/dev/null")
