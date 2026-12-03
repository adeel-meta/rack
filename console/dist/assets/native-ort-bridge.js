/**
 * Native ONNX Runtime bridge — routes InferenceSession.create/run to local Python ORT.
 * Avoids hashing 80 MB model buffers on the main thread (that was freezing the UI).
 */
(function () {
  let nativeHealthPromise = null;
  const wasmOnly = new Set();
  const createAttempted = new Set();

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
    if (bytes.byteLength === 81721400) return null;
    if (health && health.bundledByBytes) {
      const id = health.bundledByBytes[bytes.byteLength];
      if (id) return id;
    }
    if (bytes.byteLength > 12 * 1024 * 1024) {
      return "len-" + bytes.byteLength;
    }
    if (bytes.byteLength <= 12 * 1024 * 1024 && window.crypto && window.crypto.subtle) {
      const digest = await window.crypto.subtle.digest("SHA-256", bytes);
      return Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
    }
    return null;
  }

  async function fetchHas(modelId) {
    const hasResp = await fetch(`/api/native-infer/has?id=${encodeURIComponent(modelId)}`);
    if (!hasResp.ok) return null;
    const hasData = await hasResp.json();
    return hasData && hasData.found ? hasData : null;
  }

  async function fetchCreateOnce(modelId, useBody) {
    if (createAttempted.has(modelId)) return null;
    createAttempted.add(modelId);

    const opts = {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
    };
    if (useBody) opts.body = useBody;

    try {
      const createResp = await fetch(
        `/api/native-infer/create?id=${encodeURIComponent(modelId)}`,
        opts
      );
      if (!createResp.ok) {
        wasmOnly.add(modelId);
        console.warn(
          `[allrack-native] POST /create failed (${createResp.status}) for ${modelId}; using browser WASM`
        );
        return null;
      }
      const meta = await createResp.json();
      if (meta && meta.id) return meta;
    } catch (err) {
      wasmOnly.add(modelId);
      console.warn(`[allrack-native] POST /create error for ${modelId}; using browser WASM`, err);
    }
    wasmOnly.add(modelId);
    return null;
  }

  function createNativeSession(ort, meta, modelId) {
    const id = meta.id || modelId;
    const inputNames = meta.inputNames || ["images"];
    const outputNames = meta.outputNames || ["output0"];
    const inputShapes = meta.inputShapes || [];
    const inputMetadata = inputShapes.map((shape) => ({ shape }));

    console.info("[allrack] Native ONNX active:", id);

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

          if (modelId && wasmOnly.has(modelId)) {
            return origCreate(modelOrPath, options);
          }

          if (modelId) {
            const hasData = await fetchHas(modelId);
            if (hasData) {
              return createNativeSession(ort, hasData, modelId);
            }

            const emptyBodyOnly =
              bytes.byteLength > 12 * 1024 * 1024 ||
              modelId.startsWith("len-") ||
              Boolean(health.bundledByBytes && health.bundledByBytes[bytes.byteLength]);

            const meta = await fetchCreateOnce(
              modelId,
              emptyBodyOnly ? undefined : bytes
            );
            if (meta) return createNativeSession(ort, meta, modelId);
            if (wasmOnly.has(modelId)) return origCreate(modelOrPath, options);
          } else if (bytes.byteLength > 12 * 1024 * 1024) {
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