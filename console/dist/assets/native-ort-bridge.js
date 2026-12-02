/**
 * Native ONNX Runtime bridge — routes InferenceSession.create/run to local Python ORT.
 * Avoids hashing 80 MB model buffers on the main thread (that was freezing the UI).
 */
(function () {
  let nativeHealthPromise = null;

  function checkNativeHealth() {
    if (!nativeHealthPromise) {
      nativeHealthPromise = (async () => {
        try {
          const ctrl = new AbortController();
          const timer = setTimeout(() => ctrl.abort(), 2000);
          const resp = await fetch("/api/native-infer/health", { signal: ctrl.signal });
          clearTimeout(timer);
          if (!resp.ok) return null;
          const data = await resp.json();
          return data && data.ok ? data : null;
        } catch (_) {
          return null;
        }
      })();
    }
    return nativeHealthPromise;
  }

  async function resolveModelId(bytes, health) {
    if (health && health.bundledByBytes) {
      const id = health.bundledByBytes[bytes.byteLength];
      if (id) return id;
    }
    // Large models (dumbbell-v3) are identified by size and uploaded once
    // to the native runtime instead of falling back to single-thread WASM.
    if (bytes.byteLength > 12 * 1024 * 1024) {
      return "len-" + bytes.byteLength;
    }
    // Only hash small buffers on the main thread (ReID etc.)
    if (bytes.byteLength <= 12 * 1024 * 1024 && window.crypto && window.crypto.subtle) {
      const digest = await window.crypto.subtle.digest("SHA-256", bytes);
      return Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
    }
    return null;
  }

  function createNativeSession(ort, meta) {
    const id = meta.id;
    const inputNames = meta.inputNames || ["images"];
    const outputNames = meta.outputNames || ["output0"];
    const inputShapes = meta.inputShapes || [];
    const inputMetadata = inputShapes.map((shape) => ({ shape }));

    return {
      inputNames,
      outputNames,
      inputMetadata,
      handler: { inputMetadata },
      _native: true,
      async run(feeds) {
        const feedKey = Object.keys(feeds)[0] || inputNames[0];
        const tensor = feeds[feedKey];
        if (!tensor || !tensor.data || !tensor.dims) {
          throw new Error("Invalid input tensor for native ONNX run");
        }
        const shape = tensor.dims.join(",");
        const f32 =
          tensor.data instanceof Float32Array
            ? tensor.data
            : new Float32Array(tensor.data);
        const body = f32.buffer.slice(f32.byteOffset, f32.byteOffset + f32.byteLength);
        const resp = await fetch(
          `/api/native-infer/run?id=${encodeURIComponent(id)}&input=${encodeURIComponent(feedKey)}&shape=${encodeURIComponent(shape)}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body,
          }
        );
        if (!resp.ok) throw new Error(`Native ONNX run failed (${resp.status})`);
        const outBuf = await resp.arrayBuffer();
        const outName = resp.headers.get("x-output-name") || outputNames[0];
        const dimsStr = resp.headers.get("x-output-dims") || "";
        const dims = dimsStr ? dimsStr.split(",").map(Number) : [outBuf.byteLength / 4];
        return {
          [outName]: new ort.Tensor("float32", new Float32Array(outBuf), dims),
        };
      },
      async release() {},
    };
  }

  function wrapOrt(ort) {
    if (!ort || !ort.InferenceSession || ort.__allrackNativeWrapped) return ort;
    ort.__allrackNativeWrapped = true;
    const origCreate = ort.InferenceSession.create.bind(ort.InferenceSession);

    ort.InferenceSession.create = async function (modelOrPath, options) {
      const health = await checkNativeHealth();
      if (health && (modelOrPath instanceof Uint8Array || modelOrPath instanceof ArrayBuffer)) {
        try {
          const bytes =
            modelOrPath instanceof Uint8Array ? modelOrPath : new Uint8Array(modelOrPath);
          const modelId = await resolveModelId(bytes, health);

          if (modelId) {
            const hasResp = await fetch(`/api/native-infer/has?id=${encodeURIComponent(modelId)}`);
            if (hasResp.ok) {
              const hasData = await hasResp.json();
              if (hasData && hasData.found) {
                return createNativeSession(ort, hasData);
              }
            }
            const createResp = await fetch(
              `/api/native-infer/create?id=${encodeURIComponent(modelId)}`,
              {
                method: "POST",
                headers: { "Content-Type": "application/octet-stream" },
                body: bytes,
              }
            );
            if (createResp.ok) {
              const meta = await createResp.json();
              if (meta && meta.id) return createNativeSession(ort, meta);
            }
          } else if (bytes.byteLength > 12 * 1024 * 1024) {
            // Large model: must already be preloaded; never upload/hash on main thread
            return origCreate(modelOrPath, options);
          }
        } catch (err) {
          console.warn("[allrack-native] falling back to browser WASM:", err);
        }
      }
      return origCreate(modelOrPath, options);
    };

    window.__allrackNativeAccel = { checkNativeHealth };
    return ort;
  }

  let currentOrt = window.ort ? wrapOrt(window.ort) : undefined;
  Object.defineProperty(window, "ort", {
    configurable: true,
    enumerable: true,
    get() {
      return currentOrt;
    },
    set(val) {
      currentOrt = wrapOrt(val);
    },
  });

  checkNativeHealth();
})();