"""Export the configured COCO person checkpoint as a static FP32 analysis model."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("Output exists; choose a new model path")
    import torch
    from app.config import settings
    from app.cv.detector import _prepare_ultralytics_imports
    _prepare_ultralytics_imports()
    torch.set_num_threads(max(1, args.threads))
    checkpoint = torch.load(settings.person_model_path, map_location="cpu", weights_only=False)
    model = checkpoint["model"].float().eval()
    if str(model.names[0]).lower() != "person":
        raise ValueError("Expected the configured COCO model with Person at class 0")
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    class Predictions(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, images):
            return self.network(images)[0]

    # eval() on the wrapper also prevents exporter training-mode restoration from
    # accidentally putting the underlying Detect head back into training mode.
    network = Predictions(model).eval()
    example = torch.zeros(1, 3, 640, 640)
    with torch.inference_mode():
        shape = tuple(network(example).shape)
    if shape != (1, 84, 8400):
        raise ValueError(f"Unsupported person-model output: {shape}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(network, example, str(output), input_names=["images"], output_names=["predictions"],
                      opset_version=17, dynamo=False)
    metadata = {"input_shape": [1, 3, 640, 640], "output_shape": list(shape), "precision": "FP32",
                "opset": 17, "torch_version": torch.__version__,
                "checkpoint_sha256": hashlib.sha256(Path(settings.person_model_path).read_bytes()).hexdigest(),
                "onnx_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
