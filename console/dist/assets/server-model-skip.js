/**
 * When backend has ONNX models preloaded, skip downloading multi-MB .onnx parts in the browser.
 * native-ort-bridge attaches to server sessions via bundledByBytes + byteLength.
 */
(function () {
  const yolov8nParts = { "part-00": 8000000, "part-01": 4824164 };
  const camPartSize = 8000000;
  const camLastSize = 1712564;

  function sizeForAssetUrl(url) {
    if (url.includes("yolov8n.part-00")) return yolov8nParts["part-00"];
    if (url.includes("yolov8n.part-01")) return yolov8nParts["part-01"];
    if (url.includes("cam04cctv-v1.part-10")) return camLastSize;
    if (url.includes("cam04cctv-v1.part-")) return camPartSize;
    if (url.includes("yolo26n-reid")) return 9873245;
    if (url.includes("dumbbell-v3.onnx")) return 81721400;
    return null;
  }

  const origFetch = window.fetch.bind(window);
  let serverHealth = null;
  let serverChecked = false;

  async function ensureServerHealth() {
    if (serverChecked) return serverHealth;
    serverChecked = true;
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 4000);
      const resp = await origFetch("/api/native-infer/health", { signal: ctrl.signal });
      clearTimeout(timer);
      if (!resp.ok) return null;
      const data = await resp.json();
      serverHealth = data && data.ok && data.bundledByBytes ? data : null;
    } catch (_) {
      serverHealth = null;
    }
    return serverHealth;
  }

  window.fetch = async function (input, init) {
    const url = typeof input === "string" ? input : input && input.url ? input.url : "";
    if (url.includes("/assets/") && url.includes(".onnx")) {
      const health = await ensureServerHealth();
      if (health) {
        const sz = sizeForAssetUrl(url);
        if (sz) {
          return new Response(new Uint8Array(sz), {
            status: 200,
            headers: { "Content-Length": String(sz) },
          });
        }
      }
    }
    return origFetch(input, init);
  };

  window.__allrackServerModels = { ensureServerHealth };
})();