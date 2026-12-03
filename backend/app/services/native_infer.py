"""Server-side ONNX Runtime for console Live Lab (no browser model download)."""
from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from app.config import BASE_DIR

_CORES = os.cpu_count() or 2
THREADS = max(1, _CORES - 1)
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
os.environ.setdefault("ORT_NUM_THREADS", str(THREADS))
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")

avail = ort.get_available_providers()
PROVIDERS = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
if not PROVIDERS:
    PROVIDERS = ["CPUExecutionProvider"]

sessions: dict[str, dict[str, Any]] = {}
sessions_lock = threading.Lock()
run_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
bundled_by_bytes: dict[int, str] = {}


def _first_existing(*paths: Path) -> Path | None:
    for p in paths:
        if p.is_file():
            return p
    return None


def _yolov8n_bytes() -> bytes | None:
    root = _first_existing(
        BASE_DIR / "models" / "yolov8n.onnx",
        BASE_DIR / "yolov8n.onnx",
    )
    if not root:
        return None
    return root.read_bytes()


def model_sources() -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    cam = _first_existing(
        BASE_DIR / "models" / "cam04cctv-v1.onnx",
        BASE_DIR / "weights" / "cam04cctv-v1.onnx",
    )
    if cam:
        out.append(("cam04cctv-v1", cam))
    if _yolov8n_bytes() is not None:
        out.append(("yolov8n", BASE_DIR / "yolov8n.onnx"))
    reid = _first_existing(
        BASE_DIR / "models" / "yolo26n-reid.onnx",
        BASE_DIR / "yolo26n-reid.onnx",
    )
    if reid:
        out.append(("yolo26n-reid", reid))
    v3 = _first_existing(BASE_DIR / "weights" / "dumbbell-v3.onnx", BASE_DIR / "models" / "dumbbell-v3.onnx")
    if v3:
        out.append(("dumbbell-v3", v3))
    return out


def make_session(model_bytes: bytes) -> dict[str, Any]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_bytes, so, providers=PROVIDERS)
    input_names = [i.name for i in sess.get_inputs()]
    output_names = [o.name for o in sess.get_outputs()]
    input_shapes = [
        [d if isinstance(d, int) else None for d in i.shape]
        for i in sess.get_inputs()
    ]
    return {
        "sess": sess,
        "lock": threading.Lock(),
        "meta": {
            "inputNames": input_names,
            "outputNames": output_names,
            "inputShapes": input_shapes,
            "provider": sess.get_providers()[0] if sess.get_providers() else PROVIDERS[0],
        },
    }


def load_or_get(model_bytes: bytes, model_id: str | None = None) -> tuple[str, dict[str, Any]]:
    digest = model_id or hashlib.sha256(model_bytes).hexdigest()
    with sessions_lock:
        if digest in sessions:
            return digest, sessions[digest]["meta"]
    entry = make_session(model_bytes)
    with sessions_lock:
        sessions[digest] = entry
    return digest, entry["meta"]


def _register_len_alias(model_bytes: bytes, digest: str) -> None:
    """Expose preloaded models under len-<byteLength> ids (browser native bridge)."""
    alias = f"len-{len(model_bytes)}"
    with sessions_lock:
        if alias not in sessions:
            sessions[alias] = sessions[digest]


def preload_models() -> None:
    global bundled_by_bytes
    by_bytes: dict[int, str] = {}
    for label, path in model_sources():
        try:
            if label == "yolov8n":
                raw = _yolov8n_bytes()
                if raw is None:
                    continue
            else:
                raw = path.read_bytes()
            digest, _meta = load_or_get(raw)
            _register_len_alias(raw, digest)
            by_bytes[len(raw)] = digest
            if label == "yolov8n":
                by_bytes[12824164] = digest
                by_bytes[12824166] = digest
            print(f"[native-infer] preloaded {label} from {path} ({len(raw) // 1024} KB)", flush=True)
        except Exception as exc:
            print(f"[native-infer] preload skip {label} ({path}): {exc}", flush=True)
    with sessions_lock:
        bundled_by_bytes = by_bytes


def health_payload() -> dict[str, Any]:
    with sessions_lock:
        by_bytes = dict(bundled_by_bytes)
        cached = len(sessions)
    stats = {
        k[:8]: {"calls": int(v[0]), "avgMs": round(v[1] / max(1, v[0]))}
        for k, v in run_stats.items()
    }
    return {
        "ok": True,
        "providers": PROVIDERS,
        "threads": THREADS,
        "cached": cached,
        "bundledByBytes": by_bytes,
        "runStats": stats,
        "sources": [str(p) for _, p in model_sources()],
    }


def session_has(model_id: str) -> dict[str, Any] | None:
    with sessions_lock:
        entry = sessions.get(model_id)
    if not entry:
        return None
    return {"found": True, "id": model_id, **entry["meta"]}


def run_inference(
    model_id: str, body: bytes, inp_name: str, shape_str: str
) -> tuple[bytes, str, str]:
    with sessions_lock:
        entry = sessions.get(model_id)
    if not entry:
        raise KeyError("session not found")
    shape = [int(x) for x in shape_str.split(",") if x]
    arr = np.frombuffer(body, dtype=np.float32).reshape(shape)
    sess = entry["sess"]
    feed_name = inp_name or entry["meta"]["inputNames"][0]
    out_name = entry["meta"]["outputNames"][0]
    t0 = time.perf_counter()
    with entry["lock"]:
        out = sess.run([out_name], {feed_name: arr})[0]
    ms = (time.perf_counter() - t0) * 1000.0
    st = run_stats[model_id]
    st[0] += 1
    st[1] += ms
    out_f32 = np.ascontiguousarray(out, dtype=np.float32)
    dims = ",".join(str(d) for d in out_f32.shape)
    return out_f32.tobytes(), out_name, dims