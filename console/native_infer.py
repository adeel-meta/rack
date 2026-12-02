#!/usr/bin/env python3
"""
Local native ONNX Runtime accelerator for the ALL Rack Operator Console.
Runs on 127.0.0.1:8131 (proxied by server.js at /api/native-infer/*).
Uses native AVX2 CPU (all cores) or CUDA/DirectML GPU when available — 3-4x faster
than single-threaded browser WASM with zero browser main-thread lag.
"""
import glob
import hashlib
import json
import os
import sys
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# Leave one core for the browser UI, and stop OpenMP from spin-waiting
# (ACTIVE wait pins every core and makes the page feel frozen).
_CORES = os.cpu_count() or 2
THREADS = max(1, _CORES - 1)
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["ORT_NUM_THREADS"] = str(THREADS)
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"

import numpy as np
import onnxruntime as ort

HOST = "127.0.0.1"
PORT = int(os.environ.get("ALLRACK_NATIVE_INFER_PORT", "8131"))
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist", "assets")

avail = ort.get_available_providers()
PROVIDERS = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
if not PROVIDERS:
    PROVIDERS = ["CPUExecutionProvider"]

sessions = {}  # id -> {"sess": InferenceSession, "lock": Lock, "meta": dict}
sessions_lock = threading.Lock()
# Per-model call stats so Live Lab slowness is measurable, not guessed:
# id -> [calls, total_ms]. Printed on /health and each 25th run.
run_stats = defaultdict(lambda: [0, 0.0])
# { sha256: byteLength } so the browser can attach native sessions without hashing 80 MB on the main thread
bundled_by_bytes = {}


def make_session(model_bytes: bytes):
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


def load_or_get(model_bytes: bytes, model_id: str | None = None):
    digest = model_id or hashlib.sha256(model_bytes).hexdigest()
    with sessions_lock:
        if digest in sessions:
            return digest, sessions[digest]["meta"]
    entry = make_session(model_bytes)
    with sessions_lock:
        sessions[digest] = entry
    return digest, entry["meta"]


def preload_bundled():
    """Preload the 3 bundled models from dist/assets so first page open is instant."""
    patterns = [
        os.path.join(ASSETS_DIR, "cam04cctv-v1.part-*.onnx"),
        os.path.join(ASSETS_DIR, "yolov8n.part-*.onnx"),
        os.path.join(ASSETS_DIR, "yolo26n-reid-*.onnx"),
    ]
    for pat in patterns:
        files = sorted(glob.glob(pat))
        if not files:
            continue
        try:
            raw = b"".join(open(f, "rb").read() for f in files)
            digest = hashlib.sha256(raw).hexdigest()
            bundled_by_bytes[len(raw)] = digest
            load_or_get(raw, digest)
            print(f"[native-infer] preloaded {os.path.basename(files[0])} ({len(raw)//1024} KB) id={digest[:12]}", flush=True)
        except Exception as e:
            print(f"[native-infer] preload skip {pat}: {e}", file=sys.stderr, flush=True)
    # dumbbell-v3 (carrying model) is identified by the browser as "len-<bytes>";
    # preload it so first use skips the 80 MB upload through the proxy.
    v3 = os.path.join(ASSETS_DIR, "dumbbell-v3.onnx")
    if os.path.exists(v3):
        try:
            raw = open(v3, "rb").read()
            load_or_get(raw, "len-" + str(len(raw)))
            print(f"[native-infer] preloaded dumbbell-v3.onnx ({len(raw)//1024} KB)", flush=True)
        except Exception as e:
            print(f"[native-infer] preload skip dumbbell-v3: {e}", file=sys.stderr, flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep console output clean

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            with sessions_lock:
                by_bytes = dict(bundled_by_bytes)
            stats = {k[:8]: {"calls": v[0], "avgMs": round(v[1] / max(1, v[0]))}
                     for k, v in run_stats.items()}
            self._send_json(200, {
                "ok": True,
                "providers": PROVIDERS,
                "threads": THREADS,
                "cached": len(sessions),
                "bundledByBytes": by_bytes,
                "runStats": stats,
            })
            return
        if parsed.path == "/has":
            qs = parse_qs(parsed.query)
            mid = (qs.get("id") or [""])[0]
            with sessions_lock:
                entry = sessions.get(mid)
            if entry:
                self._send_json(200, {"found": True, "id": mid, **entry["meta"]})
            else:
                self._send_json(200, {"found": False})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else b""

        if parsed.path == "/create":
            qs = parse_qs(parsed.query)
            mid = (qs.get("id") or [None])[0]
            try:
                digest, meta = load_or_get(body, mid)
                self._send_json(200, {"id": digest, **meta})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        if parsed.path == "/run":
            qs = parse_qs(parsed.query)
            mid = (qs.get("id") or [""])[0]
            inp_name = (qs.get("input") or [""])[0]
            shape_str = (qs.get("shape") or [""])[0]
            with sessions_lock:
                entry = sessions.get(mid)
            if not entry:
                self._send_json(404, {"error": "session not found"})
                return
            try:
                shape = [int(x) for x in shape_str.split(",") if x]
                arr = np.frombuffer(body, dtype=np.float32).reshape(shape)
                sess = entry["sess"]
                feed_name = inp_name or entry["meta"]["inputNames"][0]
                out_name = entry["meta"]["outputNames"][0]
                t0 = time.perf_counter()
                with entry["lock"]:
                    out = sess.run([out_name], {feed_name: arr})[0]
                ms = (time.perf_counter() - t0) * 1000.0
                st = run_stats[mid]
                st[0] += 1
                st[1] += ms
                if st[0] <= 3 or st[0] % 25 == 0:
                    print(
                        f"[native-infer] run {mid[:8]} {ms:.0f}ms "
                        f"(calls={st[0]} avg={st[1]/st[0]:.0f}ms)",
                        flush=True,
                    )
                out_f32 = np.ascontiguousarray(out, dtype=np.float32)
                raw_out = out_f32.tobytes()
                dims = ",".join(str(d) for d in out_f32.shape)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Output-Name", out_name)
                self.send_header("X-Output-Dims", dims)
                self.send_header("Content-Length", str(len(raw_out)))
                self.end_headers()
                self.wfile.write(raw_out)
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        self._send_json(404, {"error": "not found"})


def main():
    threading.Thread(target=preload_bundled, daemon=True).start()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[native-infer] listening on http://{HOST}:{PORT} providers={PROVIDERS} threads={THREADS}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
