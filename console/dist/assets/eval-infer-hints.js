/** Logs native ORT availability for Live Lab throughput (fast scan is a UI checkbox on Evaluation). */
(function () {
  function tip() {
  fetch("/api/native-infer/health")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      window.__allrackNativeInfer = data;
      if (data && data.ok) {
        console.info(
          "[allrack] Native ONNX active:",
          (data.providers || []).join(", "),
          "·",
          data.threads,
          "thread(s) — expect faster inference than WASM-only"
        );
      } else {
        console.warn(
          "[allrack] Native ONNX worker not reachable — start console with native_infer.py for ~3–4× faster frames"
        );
      }
    })
    .catch(() => {
      console.warn("[allrack] Could not reach /api/native-infer/health");
    });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", tip);
  } else {
    tip();
  }
})();