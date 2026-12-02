/**
 * Evaluation Live Lab Smooth Buffer & Persistence (no bundle edits):
 * 1. Persists the uploaded test video across page navigation (in-memory RAM + IndexedDB fallback).
 * 2. YouTube-style Smooth Buffered Output Player:
 *    - Captures each model detection overlay (transparent boxes/zones) as inference runs (compressed ~15KB/frame).
 *    - Buffers ahead (default 3s cushion), then plays a dedicated RAM-backed <video> at full native 30fps
 *      with the matching model detection overlay composited on every animation frame.
 *    - Automatically pauses to buffer more frames if playback reaches the inference frontier, then resumes smoothly.
 *    - Strictly uses a position:absolute overlay canvas — never alters .live-stage height or raw box alignment.
 */
(function () {
  const DB_NAME = "allrack-eval-persist";
  const STORE = "video";
  const KEY = "last";
  const SKIP_RESTORE_KEY = "allrack-skip-video-restore";

  const INITIAL_BUFFER_FRAMES = 2; // Start smooth playback after 2 inferred overlay samples
  const RESUME_BUFFER_SEC = 3.0;   // When caught up during a run, buffer +3s ahead before resuming
  const MAX_OVERLAY_WIDTH = 960;
  const OVERLAY_CROSSFADE_MS = 150;
  const OVERLAY_RENDER_FPS = 30;
  const RUN_PREVIEW_KEY = "allrack-run-smooth-preview";
  const RUN_FRONTIER_EPS = 0.04;

  let memoryFile = null;
  let memoryFileSig = "";
  let smoothVideoUrl = null;
  let smoothVideo = null;

  // Buffered detection overlays: [{ t: number, blob: Blob }] sorted by t
  let overlayBuffer = [];
  let maxBufferedT = -1;
  let videoDuration = 0;

  // Decoded ImageBitmap cache for the active + next overlay (tiny RAM footprint)
  let activeOverlayIdx = -1;
  let activeOverlayBitmap = null;
  let decodingIdx = -1;

  // Player state
  let smoothEnabled = true;   // Auto-enable smooth buffered playback on runs
  let userChoseRaw = false;   // operator explicitly picked Raw Frame View
  let userPaused = false;
  let isBufferingWait = false;
  let playbackRate = 1;
  let rafId = 0;

  let wasRunning = false;
  let captureBusy = false;
  let boundDisplayVideo = null;
  let runVideoOnlyPreview = true;
  /** videoOnly during inference; composited after run */
  let runPlaybackMode = "composited";
  let frontierTime = 0;
  let pendingRunOverlayFrame = false;
  let lastRenderedOverlayIdx = -1;
  let crossfadeStartMs = 0;
  let crossfadePrevBitmap = null;

  // ── Persistence (RAM + IndexedDB) ───────────────────────────────────────────
  function openDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(STORE)) {
          req.result.createObjectStore(STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("IndexedDB failed"));
    });
  }

  function fileSig(f) {
    return f ? `${f.name}:${f.size}:${f.lastModified}` : "";
  }

  function initSmoothVideo(file) {
    if (smoothVideoUrl) {
      URL.revokeObjectURL(smoothVideoUrl);
      smoothVideoUrl = null;
    }
    if (!smoothVideo) {
      smoothVideo = document.createElement("video");
      smoothVideo.className = "allrack-smooth-video";
      smoothVideo.setAttribute("aria-hidden", "true");
      smoothVideo.muted = true;
      smoothVideo.playsInline = true;
      smoothVideo.preload = "auto";
      smoothVideo.style.cssText =
        "display:none;position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#000;z-index:5;pointer-events:none;";
      smoothVideo.addEventListener("loadedmetadata", () => {
        if (smoothVideo.duration && isFinite(smoothVideo.duration)) {
          videoDuration = smoothVideo.duration;
        }
      });
    }
    smoothVideoUrl = URL.createObjectURL(file);
    smoothVideo.src = smoothVideoUrl;
    smoothVideo.playbackRate = playbackRate;
    smoothVideo.load();
  }

  /**
   * Long-GOP / index-less files (typical screen-recorder .webm) make every
   * seek decode from far back, so the Lab's per-sample seeks freeze the Raw
   * Frame view. Time one seek on a throw-away element and warn once per file.
   */
  const seekCheckedSigs = new Set();
  async function warnIfSlowSeeking(file) {
    const sig = fileSig(file);
    if (!sig || seekCheckedSigs.has(sig)) return;
    seekCheckedSigs.add(sig);
    const url = URL.createObjectURL(file);
    const v = document.createElement("video");
    v.muted = true;
    v.preload = "auto";
    v.src = url;
    const cleanup = () => {
      v.removeAttribute("src");
      v.load();
      URL.revokeObjectURL(url);
    };
    try {
      await new Promise((resolve, reject) => {
        v.onloadedmetadata = resolve;
        v.onerror = reject;
        setTimeout(reject, 8000);
      });
      if (!isFinite(v.duration) || v.duration < 20) return;
      const t0 = performance.now();
      await new Promise((resolve) => {
        v.onseeked = resolve;
        setTimeout(resolve, 6000);
        v.currentTime = v.duration * 0.7;
      });
      const ms = performance.now() - t0;
      if (ms > 1200) {
        toast(
          `This video seeks slowly (${(ms / 1000).toFixed(1)}s per jump) so the preview will freeze. ` +
            "Convert it first: ffmpeg -i in.webm -an -c:v libx264 -preset ultrafast -crf 27 -g 15 -pix_fmt yuv420p -movflags +faststart out.mp4"
        );
      }
    } catch (_) {
    } finally {
      cleanup();
    }
  }

  async function saveVideoFile(file) {
    if (!file || !file.type.startsWith("video/")) return;
    warnIfSlowSeeking(file).catch(() => {});
    try {
      sessionStorage.removeItem(SKIP_RESTORE_KEY);
    } catch (_) {}
    const sig = fileSig(file);
    const isNewFile = sig !== memoryFileSig;
    try {
      const buf = await file.arrayBuffer();
      memoryFile = new File([buf], file.name, { type: file.type, lastModified: file.lastModified });
    } catch (_) {
      memoryFile = file;
    }
    memoryFileSig = sig;
    if (isNewFile) {
      clearBuffer();
    }
    initSmoothVideo(memoryFile);

    try {
      const db = await openDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, "readwrite");
        tx.objectStore(STORE).put(
          { blob: memoryFile, name: memoryFile.name, type: memoryFile.type, savedAt: Date.now() },
          KEY
        );
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      db.close();
    } catch (_) {}
  }

  async function loadVideoFile() {
    if (memoryFile) {
      if (!smoothVideoUrl) initSmoothVideo(memoryFile);
      return memoryFile;
    }
    try {
      const db = await openDb();
      const row = await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, "readonly");
        const req = tx.objectStore(STORE).get(KEY);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => reject(req.error);
      });
      db.close();
      if (!row || !row.blob) return null;
      memoryFile = new File([row.blob], row.name || "test-video.webm", {
        type: row.type || "video/webm",
      });
      memoryFileSig = fileSig(memoryFile);
      initSmoothVideo(memoryFile);
      return memoryFile;
    } catch (_) {
      return null;
    }
  }

  /** Drop RAM + IndexedDB persistence so delete/reload does not re-inject the video. */
  async function clearPersistedVideo() {
    memoryFile = null;
    memoryFileSig = "";
    clearBuffer();
    if (smoothVideoUrl) {
      URL.revokeObjectURL(smoothVideoUrl);
      smoothVideoUrl = null;
    }
    if (smoothVideo) {
      try {
        smoothVideo.removeAttribute("src");
        smoothVideo.load();
      } catch (_) {}
    }
    try {
      sessionStorage.setItem(SKIP_RESTORE_KEY, "1");
    } catch (_) {}
    try {
      const db = await openDb();
      await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, "readwrite");
        tx.objectStore(STORE).delete(KEY);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error);
      });
      db.close();
    } catch (_) {}
    document.querySelectorAll('input[type="file"][accept="video/*"]').forEach((inp) => {
      try {
        inp.value = "";
      } catch (_) {}
    });
  }

  window.__allrackClearEvalVideo = clearPersistedVideo;

  function clearBuffer() {
    stopRenderLoop();
    if (smoothVideo) {
      try {
        smoothVideo.pause();
        smoothVideo.currentTime = 0;
      } catch (_) {}
    }
    if (activeOverlayBitmap) {
      try {
        activeOverlayBitmap.close();
      } catch (_) {}
      activeOverlayBitmap = null;
    }
    overlayBuffer = [];
    maxBufferedT = -1;
    activeOverlayIdx = -1;
    decodingIdx = -1;
    isBufferingWait = false;
    userPaused = false;
    lastRenderedOverlayIdx = -1;
    if (crossfadePrevBitmap) {
      try {
        crossfadePrevBitmap.close();
      } catch (_) {}
      crossfadePrevBitmap = null;
    }
    hideSmoothCanvas();
    setDisplayVideoMasked(false);
    updateUI();
  }

  // ── Page Detection & Video Restore ──────────────────────────────────────────
  function isEvaluationVisible() {
    const active = document.querySelector("button.nav-item.on");
    if (active) {
      const label = (active.textContent || "").toLowerCase();
      if (label.includes("evaluation")) return true;
      return false;
    }
    const wrap = document.querySelector(".eval-page-persist");
    if (wrap) {
      const st = getComputedStyle(wrap);
      if (st.display === "none") return false;
    }
    const h1 = document.querySelector(".eval-page-persist h1, .content h1, section h1");
    if (!h1) return false;
    const t = (h1.textContent || "").toLowerCase();
    return t.includes("evaluation") || t.includes("live model") || t.includes("live lab");
  }

  function isInferenceRunning() {
    return !!document.querySelector(
      '.progress[role="progressbar"][aria-label="Inference progress"]'
    );
  }

  function inferenceProgressPct() {
    const bar = document.querySelector(
      '.progress[role="progressbar"][aria-label="Inference progress"] i'
    );
    if (!bar || !bar.style) return null;
    const m = String(bar.style.width || "").match(/^([\d.]+)%/);
    if (!m) return null;
    const n = parseFloat(m[1]);
    return Number.isFinite(n) ? Math.round(n) : null;
  }

  function goToEvaluationPage() {
    for (const btn of document.querySelectorAll("button.nav-item")) {
      const t = (btn.textContent || "").toLowerCase();
      if (t.includes("evaluation")) {
        btn.click();
        return;
      }
    }
  }

  let bgBanner = null;
  let bannerPctCache = null;

  function ensureBackgroundBanner() {
    const running = isInferenceRunning();
    const visible = isEvaluationVisible();
    if (!running || visible) {
      if (bgBanner) {
        bgBanner.remove();
        bgBanner = null;
      }
      bannerPctCache = null;
      return;
    }
    if (!bgBanner) {
      bgBanner = document.createElement("div");
      bgBanner.className = "allrack-bg-infer";
      bgBanner.setAttribute("role", "status");
      bgBanner.innerHTML =
        '<span class="allrack-bg-infer-dot" aria-hidden="true"></span>' +
        '<span class="allrack-bg-infer-text">Live Lab inference running in the background</span>' +
        '<span class="allrack-bg-infer-pct"></span>' +
        '<button type="button" class="allrack-bg-infer-btn">Open Evaluation</button>';
      bgBanner.querySelector(".allrack-bg-infer-btn")?.addEventListener("click", () => {
        goToEvaluationPage();
      });
      document.body.appendChild(bgBanner);
    }
    const pctEl = bgBanner.querySelector(".allrack-bg-infer-pct");
    if (pctEl) {
      const pct =
        bannerPctCache != null ? bannerPctCache : inferenceProgressPct();
      pctEl.textContent = pct != null ? `${pct}%` : "…";
    }
  }

  function updateBackgroundRunBanner() {
    ensureBackgroundBanner();
  }

  function patchBackgroundProgressPct(pct) {
    if (!Number.isFinite(pct)) return;
    bannerPctCache = Math.round(pct);
    if (bgBanner) {
      const pctEl = bgBanner.querySelector(".allrack-bg-infer-pct");
      if (pctEl) pctEl.textContent = `${bannerPctCache}%`;
    }
  }

  function isHeadlessInference() {
    return isInferenceRunning() && !isEvaluationVisible();
  }

  window.__allrackEvalHeadless = () => !isEvaluationVisible();
  window.__allrackPatchProgressPct = patchBackgroundProgressPct;

  let restorePending = false;
  let internalDispatch = false;

  async function restoreVideoIfNeeded() {
    if (!isEvaluationVisible() || restorePending) return;
    try {
      if (sessionStorage.getItem(SKIP_RESTORE_KEY) === "1") return;
    } catch (_) {}
    const input = document.querySelector('input[type="file"][accept="video/*"]');
    if (!input) return;
    const stage = document.querySelector(".live-stage");
    if (stage && stage.querySelector("video[src]")) return;

    const file = await loadVideoFile();
    if (!file) return;

    restorePending = true;
    internalDispatch = true;
    try {
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
      input.dispatchEvent(new Event("change", { bubbles: true }));
    } catch (e) {
      console.warn("[allrack] could not restore evaluation video", e);
    } finally {
      setTimeout(() => {
        internalDispatch = false;
        restorePending = false;
      }, 400);
    }
  }

  document.addEventListener(
    "change",
    (ev) => {
      if (internalDispatch) return;
      const t = ev.target;
      if (!(t instanceof HTMLInputElement)) return;
      if (t.type !== "file" || t.accept !== "video/*") return;
      const f = t.files && t.files[0];
      if (f) saveVideoFile(f).catch(() => {});
    },
    true
  );

  // ── Overlay Capture (transparent boxes/zones only, compressed WebP/PNG) ────
  function hasBufferedNear(t) {
    for (let i = overlayBuffer.length - 1; i >= 0; i--) {
      if (Math.abs(overlayBuffer[i].t - t) < 0.08) return true;
      if (overlayBuffer[i].t < t - 1) break;
    }
    return false;
  }

  async function captureOverlaySnapshot() {
    if (captureBusy) return;
    const stage = document.querySelector(".live-stage");
    if (!stage) return;
    const vid = getStageDisplayVideo(stage);
    const overlay = stage.querySelector("canvas.live-overlay");
    if (!vid || !overlay || vid.readyState < 2 || overlay.width <= 0 || overlay.height <= 0) return;

    if (vid.duration && isFinite(vid.duration)) videoDuration = vid.duration;
    const t = Math.round(vid.currentTime * 100) / 100;
    if (hasBufferedNear(t)) return;

    captureBusy = true;
    try {
      const scale = Math.min(1, MAX_OVERLAY_WIDTH / overlay.width);
      const w = Math.max(1, Math.round(overlay.width * scale));
      const h = Math.max(1, Math.round(overlay.height * scale));
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      const ctx = off.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(overlay, 0, 0, w, h);

      const blob = await new Promise((resolve) => {
        off.toBlob((b) => resolve(b), "image/webp", 0.85);
      });
      if (!blob) return;

      // Insert sorted by t
      const entry = { t, blob };
      if (overlayBuffer.length === 0 || t >= overlayBuffer[overlayBuffer.length - 1].t) {
        overlayBuffer.push(entry);
      } else {
        const idx = overlayBuffer.findIndex((e) => e.t > t);
        if (idx === -1) overlayBuffer.push(entry);
        else overlayBuffer.splice(idx, 0, entry);
      }
      if (t > maxBufferedT) maxBufferedT = t;
      frontierTime = Math.max(frontierTime, t);
      if (isInferenceRunning()) {
        pendingRunOverlayFrame = true;
      }

      // Ensure smooth player loop is active once buffering begins
      if (smoothEnabled && overlayBuffer.length >= 1) {
        ensureRenderLoop();
      }
      updateUI();
    } catch (_) {
    } finally {
      captureBusy = false;
    }
  }

  // ── Exact overlay capture ───────────────────────────────────────────────────
  // The app announces "allrack-overlay-drawn" right after it paints a sample's
  // boxes, with the sample's own video time. Capturing on that event stores
  // the right boxes at the right time. (The old 100 ms poller read the overlay
  // canvas while the Lab had already moved to the next frame, so marks were
  // stored one sample stale.)
  let overlayEventSeen = 0;
  let runStartMs = 0;
  let overlayBlobChain = Promise.resolve();

  function overlayEventsActive() {
    return performance.now() - overlayEventSeen < 8000;
  }

  window.addEventListener("allrack-overlay-drawn", (ev) => {
    const raw = ev && ev.detail ? Number(ev.detail.t) : NaN;
    if (!isFinite(raw)) return;
    const overlay = document.querySelector(".live-stage canvas.live-overlay");
    if (!overlay || overlay.width <= 0 || overlay.height <= 0) return;
    overlayEventSeen = performance.now();
    const t = Math.round(raw * 100) / 100;

    // Copy the canvas synchronously — it is repainted for the next sample soon.
    const scale = Math.min(1, MAX_OVERLAY_WIDTH / overlay.width);
    const w = Math.max(1, Math.round(overlay.width * scale));
    const h = Math.max(1, Math.round(overlay.height * scale));
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(overlay, 0, 0, w, h);

    overlayBlobChain = overlayBlobChain
      .then(async () => {
        let blob = await new Promise((r) => off.toBlob((b) => r(b), "image/webp", 0.85));
        if (!blob) blob = await new Promise((r) => off.toBlob((b) => r(b), "image/png"));
        if (!blob) return;
        const entry = { t, blob };
        // Replace an entry the fallback poller may have stored for this time.
        const dup = overlayBuffer.findIndex((e) => Math.abs(e.t - t) < 0.04);
        if (dup >= 0) {
          overlayBuffer[dup] = entry;
          if (dup === activeOverlayIdx) activeOverlayIdx = -1;
        } else if (overlayBuffer.length === 0 || t >= overlayBuffer[overlayBuffer.length - 1].t) {
          overlayBuffer.push(entry);
        } else {
          const idx = overlayBuffer.findIndex((e) => e.t > t);
          if (idx === -1) overlayBuffer.push(entry);
          else overlayBuffer.splice(idx, 0, entry);
        }
        if (t > maxBufferedT) maxBufferedT = t;
        frontierTime = Math.max(frontierTime, t);
        if (isInferenceRunning()) pendingRunOverlayFrame = true;
        if (smoothEnabled) ensureRenderLoop();
        updateUI();
      })
      .catch(() => {});
  });

  function findOverlayIndexForTime(t) {
    const n = overlayBuffer.length;
    if (n === 0) return -1;
    let lo = 0;
    let hi = n - 1;
    let best = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (overlayBuffer[mid].t <= t + 0.15) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return best;
  }

  function requestDecodeOverlay(idx) {
    if (idx < 0 || idx >= overlayBuffer.length) return;
    if (idx === activeOverlayIdx || idx === decodingIdx) return;
    decodingIdx = idx;
    const blob = overlayBuffer[idx].blob;
    createImageBitmap(blob)
      .then((bmp) => {
        if (decodingIdx !== idx) {
          bmp.close();
          return;
        }
        if (activeOverlayBitmap && activeOverlayBitmap !== crossfadePrevBitmap) {
          try {
            activeOverlayBitmap.close();
          } catch (_) {}
        }
        activeOverlayBitmap = bmp;
        activeOverlayIdx = idx;
        decodingIdx = -1;
      })
      .catch(() => {
        if (decodingIdx === idx) decodingIdx = -1;
      });
  }

  // ── Smooth Buffered Canvas & Controls ───────────────────────────────────────
  function getStageDisplayVideo(stage) {
    const root = stage || document.querySelector(".live-stage");
    if (!root) return null;
    const vids = root.querySelectorAll("video");
    for (let i = 0; i < vids.length; i++) {
      if (vids[i].getAttribute("aria-hidden") === "true") continue;
      return vids[i];
    }
    return vids[0] || null;
  }

  function getCaptureVideo(stage) {
    const root = stage || document.querySelector(".live-stage");
    if (!root) return null;
    return root.querySelector('video[aria-hidden="true"]:not(.allrack-smooth-video)');
  }

  function showSmoothVideo(stage) {
    if (!smoothVideo) return;
    if (smoothVideo.parentElement !== stage) stage.appendChild(smoothVideo);
    smoothVideo.style.display = "block";
  }

  /** Latest Lab seek position (capture + display) — frontier for smooth preview. */
  function getInferenceFrontier(stage) {
    const root = stage || document.querySelector(".live-stage");
    let t = Math.max(frontierTime, maxBufferedT);
    // With exact overlay events the analysed frontier is simply the newest
    // overlay; the capture/display videos are already seeked to the NEXT
    // sample, which has no boxes yet.
    if (overlayEventsActive()) return Math.max(0, maxBufferedT);
    if (!root) return t;
    const cap = getCaptureVideo(root);
    const disp = getStageDisplayVideo(root);
    if (cap && cap.readyState >= 2 && isFinite(cap.currentTime)) {
      t = Math.max(t, cap.currentTime);
    }
    if (disp && disp.readyState >= 2 && isFinite(disp.currentTime)) {
      t = Math.max(t, disp.currentTime);
    }
    return t;
  }

  function setDisplayVideoMasked(showCanvas) {
    const stage = document.querySelector(".live-stage");
    const v = stage ? getStageDisplayVideo(stage) : null;
    if (!v) return;
    if (showCanvas) {
      v.style.opacity = "0";
      v.style.pointerEvents = "none";
    } else {
      v.style.opacity = "";
      v.style.pointerEvents = "";
      v.style.visibility = "";
    }
  }

  function getSmoothCanvas(stage) {
    let c = stage.querySelector("canvas.allrack-smooth-canvas");
    if (!c) {
      c = document.createElement("canvas");
      c.className = "allrack-smooth-canvas";
      c.setAttribute("aria-hidden", "true");
      // Strictly absolute overlay — zero impact on .live-stage height or native overlay alignment
      c.style.cssText =
        "display:none;position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:transparent;z-index:6;pointer-events:none;";
      stage.appendChild(c);
    }
    return c;
  }

  function getStatusPill(stage) {
    let pill = stage.querySelector(".allrack-buffer-pill");
    if (!pill) {
      pill = document.createElement("div");
      pill.className = "allrack-buffer-pill";
      pill.style.cssText =
        "display:none;position:absolute;top:10px;left:10px;z-index:8;pointer-events:none;background:rgba(14,26,56,0.82);color:#fff;font-size:11.5px;font-weight:700;padding:5px 10px;border-radius:99px;backdrop-filter:blur(6px);letter-spacing:0.01em;align-items:center;gap:6px;";
      stage.appendChild(pill);
    }
    return pill;
  }

  function hideSmoothCanvas() {
    const c = document.querySelector("canvas.allrack-smooth-canvas");
    if (c) c.style.display = "none";
    if (smoothVideo) smoothVideo.style.display = "none";
    const pill = document.querySelector(".allrack-buffer-pill");
    if (pill) pill.style.display = "none";
    setDisplayVideoMasked(false);
  }

  function fmtTime(sec) {
    if (!isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  function ensureCalibrateButton() {
    if (!isEvaluationVisible()) return;
    const heads = [...document.querySelectorAll("h3")];
    const head = heads.find((n) => /Test Video/i.test(n.textContent || ""));
    if (!head) return;
    const host = head.parentElement;
    if (!host || host.querySelector(".allrack-cal-open")) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn sm allrack-cal-open";
    btn.textContent = "Calibrate";
    btn.style.marginLeft = "8px";
    btn.addEventListener("click", () => {
      if (window.__allrackOpenCalibration) window.__allrackOpenCalibration();
    });
    host.appendChild(btn);
  }

  function toast(msg) {
    window.dispatchEvent(new CustomEvent("allrack-toast", { detail: msg }));
  }

  function waitSeek(video, target) {
    if (target >= 0 && Math.abs(video.currentTime - target) < 0.04 && video.readyState >= 2 && !video.seeking) {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        video.removeEventListener("seeked", finish);
        resolve();
      };
      video.addEventListener("seeked", finish);
      setTimeout(finish, target < 0 ? 700 : 4000);
    });
  }

  async function snapshotOverlayNow() {
    const overlay = document.querySelector("canvas.live-overlay");
    const vid = document.querySelector(".live-stage video");
    if (!overlay || !vid || overlay.width <= 0) return;
    const t = Math.round(vid.currentTime * 100) / 100;
    if (hasBufferedNear(t)) return;
    const scale = Math.min(1, MAX_OVERLAY_WIDTH / overlay.width);
    const w = Math.max(1, Math.round(overlay.width * scale));
    const h = Math.max(1, Math.round(overlay.height * scale));
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(overlay, 0, 0, w, h);
    let blob = await new Promise((resolve) => off.toBlob((b) => resolve(b), "image/webp", 0.85));
    if (!blob) blob = await new Promise((resolve) => off.toBlob((b) => resolve(b), "image/png"));
    if (!blob) return;
    overlayBuffer.push({ t, blob });
    if (t > maxBufferedT) maxBufferedT = t;
  }

  function loadRunPreviewPref() {
    // Default ON: native inference is fast enough that a continuously-playing
    // preview is worth its CPU cost — the operator is here to watch the model
    // work. The checkbox remains for slow machines.
    try {
      const saved = localStorage.getItem(RUN_PREVIEW_KEY);
      runVideoOnlyPreview = saved === null ? true : saved !== "0";
    } catch (_) {
      runVideoOnlyPreview = true;
    }
  }

  function saveRunPreviewPref(on) {
    runVideoOnlyPreview = !!on;
    try {
      localStorage.setItem(RUN_PREVIEW_KEY, on ? "1" : "0");
    } catch (_) {}
  }

  async function captureOverlayBlobAtCurrentTime() {
    const overlay = document.querySelector("canvas.live-overlay");
    if (!overlay || overlay.width <= 0) return null;
    const scale = Math.min(1, MAX_OVERLAY_WIDTH / overlay.width);
    const w = Math.max(1, Math.round(overlay.width * scale));
    const h = Math.max(1, Math.round(overlay.height * scale));
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(overlay, 0, 0, w, h);
    let blob = await new Promise((resolve) => off.toBlob((b) => resolve(b), "image/webp", 0.85));
    if (!blob) blob = await new Promise((resolve) => off.toBlob((b) => resolve(b), "image/png"));
    return blob;
  }

  /** Hold nearest sample overlay at native fps for marked-video export (no re-inference). */
  async function densifyOverlaysForExport(fps, btn) {
    const range = document.querySelector('input[aria-label="Scrub sampled frames"]');
    const vid = document.querySelector(".live-stage video");
    if (!range || !vid || !vid.duration) return false;
    const max = Number(range.max);
    if (!Number.isFinite(max) || max < 0) return false;
    const duration = vid.duration;
    const dt = 1 / fps;
    const steps = Math.ceil(duration * fps);
    const newBuf = [];
    let lastSampleIdx = -1;
    let lastBlob = null;
    const savedTime = vid.currentTime;
    for (let n = 0; n <= steps; n++) {
      const t = Math.min(duration - 0.001, n * dt);
      const sampleIdx = Math.min(max, Math.max(0, Math.round(t)));
      if (sampleIdx !== lastSampleIdx) {
        if (btn) btn.textContent = `Densifying marks · sample ${sampleIdx + 1}/${max + 1}`;
        const pending = waitSeek(vid, -1);
        range.value = String(sampleIdx);
        range.dispatchEvent(new Event("input", { bubbles: true }));
        range.dispatchEvent(new Event("change", { bubbles: true }));
        await pending;
        await new Promise((r) => setTimeout(r, 35));
        lastBlob = await captureOverlayBlobAtCurrentTime();
        lastSampleIdx = sampleIdx;
      }
      if (lastBlob) newBuf.push({ t, blob: lastBlob });
    }
    try {
      vid.currentTime = savedTime;
    } catch (_) {}
    if (newBuf.length < 2) return false;
    overlayBuffer = newBuf;
    maxBufferedT = newBuf[newBuf.length - 1].t;
    activeOverlayIdx = -1;
    if (activeOverlayBitmap) {
      try {
        activeOverlayBitmap.close();
      } catch (_) {}
      activeOverlayBitmap = null;
    }
    return true;
  }

  async function detectNominalFps(video) {
    const d = video.duration;
    if (d > 0 && video.webkitDecodedFrameCount > 0) {
      const est = video.webkitDecodedFrameCount / d;
      if (est >= 8 && est <= 120) return Math.round(est);
    }
    if (typeof video.requestVideoFrameCallback !== "function") return 30;
    const saved = video.currentTime;
    return new Promise((resolve) => {
      let frames = 0;
      let t0 = 0;
      const finish = (fps) => {
        try {
          video.pause();
          video.currentTime = saved;
        } catch (_) {}
        resolve(fps);
      };
      const onFrame = (_now, meta) => {
        if (!t0) t0 = meta.mediaTime;
        frames += 1;
        const span = meta.mediaTime - t0;
        if (frames >= 20 || span >= 0.75 || video.ended) {
          const fps =
            span > 0.05
              ? Math.min(60, Math.max(24, Math.round(frames / span)))
              : 30;
          finish(fps);
          return;
        }
        video.requestVideoFrameCallback(onFrame);
      };
      video.currentTime = 0;
      video
        .play()
        .then(() => video.requestVideoFrameCallback(onFrame))
        .catch(() => finish(30));
      setTimeout(() => finish(30), 4000);
    });
  }

  function pickRecorderMime() {
    const candidates = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
    for (const m of candidates) {
      if (MediaRecorder.isTypeSupported(m)) return m;
    }
    return "video/webm";
  }

  async function rebuildOverlaysFromFrames(btn) {
    const range = document.querySelector('input[aria-label="Scrub sampled frames"]');
    const vid = document.querySelector(".live-stage video");
    if (!range || !vid) return;
    const max = Number(range.max);
    if (!Number.isFinite(max) || max < 0) return;
    overlayBuffer = [];
    maxBufferedT = -1;
    activeOverlayIdx = -1;
    if (activeOverlayBitmap) {
      try { activeOverlayBitmap.close(); } catch (_) {}
      activeOverlayBitmap = null;
    }
    for (let i = 0; i <= max; i++) {
      if (btn) btn.textContent = `Reading marks ${i + 1}/${max + 1}`;
      const pending = waitSeek(vid, -1);
      range.value = String(i);
      range.dispatchEvent(new Event("input", { bubbles: true }));
      range.dispatchEvent(new Event("change", { bubbles: true }));
      await pending;
      await new Promise((r) => setTimeout(r, 40));
      await snapshotOverlayNow();
    }
  }

  /**
   * Play a video element with retries. A detached (never-appended) video is
   * "background media" to Chrome: play() rejects with "The play() request
   * was interrupted because video-only background media was paused to save
   * power", which used to abort the whole marked-video download with no
   * file. Callers keep the element in the DOM while it plays; this helper
   * also survives a mid-playback suspension by retrying.
   */
  async function playVideoWithRetry(video, tries) {
    const n = tries || 5;
    let lastErr = null;
    for (let i = 0; i < n; i++) {
      try {
        await video.play();
        return;
      } catch (e) {
        lastErr = e;
        await new Promise((r) => setTimeout(r, 500));
      }
    }
    throw lastErr || new Error("Video playback was blocked by the browser.");
  }

  /** True when at least one captured overlay blob actually has marks drawn
   * (non-transparent pixels). Guards the export against silently producing
   * a "marked" video with no models on it. */
  async function overlayBlobsHaveMarks() {
    if (!overlayBuffer.length) return false;
    const idxs = [0, Math.floor(overlayBuffer.length / 2), overlayBuffer.length - 1];
    for (const ix of idxs) {
      try {
        const bmp = await createImageBitmap(overlayBuffer[ix].blob);
        const off = document.createElement("canvas");
        off.width = bmp.width;
        off.height = bmp.height;
        const ctx = off.getContext("2d");
        if (!ctx) continue;
        ctx.drawImage(bmp, 0, 0);
        const d = ctx.getImageData(0, 0, off.width, off.height).data;
        let painted = 0;
        for (let i = 3; i < d.length; i += 4) if (d[i] > 10) painted++;
        bmp.close();
        if (painted > 50) return true;
      } catch (_) {}
    }
    return false;
  }

  async function downloadMarkedVideo(btn) {
    if (btn.dataset.busy === "1") return;
    const display = document.querySelector(".live-stage video");
    if (!display || !display.currentSrc) {
      toast("Load a video and finish a Live Lab run first.");
      return;
    }
    if (typeof MediaRecorder === "undefined" || !HTMLCanvasElement.prototype.captureStream) {
      toast("This browser cannot record a marked video.");
      return;
    }
    const densifyCb = document.querySelector(".allrack-densify-export-cb");
    const wantDensify = densifyCb ? densifyCb.checked : false;
    btn.dataset.busy = "1";
    btn.disabled = true;
    const wasSmooth = smoothEnabled;
    smoothEnabled = false;
    if (smoothVideo && !smoothVideo.paused) smoothVideo.pause();
    hideSmoothCanvas();
    // The recording video MUST live in the DOM while it plays: a detached
    // <video> is background media to Chrome and play() gets interrupted
    // ("paused to save power"), which aborted the download with no file.
    // A 2x2 near-transparent element plays fine and is invisible.
    const recVideoHolder = document.createElement("div");
    recVideoHolder.setAttribute("aria-hidden", "true");
    recVideoHolder.style.cssText =
      "position:fixed;left:0;bottom:0;width:2px;height:2px;overflow:hidden;opacity:0.01;pointer-events:none;z-index:1;";
    let video = null;
    try {
      if (overlayBuffer.length < 2) {
        await rebuildOverlaysFromFrames(btn);
      }
      if (overlayBuffer.length < 1) {
        toast("No detection marks were captured. Stay on Evaluation while the run is going, then download again.");
        return;
      }
      if (!(await overlayBlobsHaveMarks())) {
        toast("The captured detection marks are blank — no boxes were drawn for this run. Re-run the Live Lab on Evaluation, then download again.");
        return;
      }
      video = document.createElement("video");
      video.muted = true;
      video.playsInline = true;
      video.preload = "auto";
      video.src = display.currentSrc;
      recVideoHolder.appendChild(video);
      document.body.appendChild(recVideoHolder);
      await new Promise((resolve, reject) => {
        video.onloadeddata = () => resolve();
        video.onerror = () => reject(new Error("video"));
      });
      const nominalFps = await detectNominalFps(video);
      if (wantDensify) {
        btn.textContent = `Preparing ${nominalFps}fps marks…`;
        const ok = await densifyOverlaysForExport(nominalFps, btn);
        if (!ok) toast("Using inference samples only (densify skipped).");
      }
      const bitmaps = [];
      for (const entry of overlayBuffer) {
        try {
          bitmaps.push({ t: entry.t, bmp: await createImageBitmap(entry.blob) });
        } catch (_) {}
      }
      if (!bitmaps.length) {
        toast("Could not read the detection marks.");
        return;
      }
      const w = video.videoWidth;
      const h = video.videoHeight;
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      const stream = canvas.captureStream(nominalFps);
      const mime = pickRecorderMime();
      const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 6_000_000 });
      const chunks = [];
      rec.ondataavailable = (e) => {
        if (e.data && e.data.size) chunks.push(e.data);
      };
      const stopped = new Promise((resolve) => {
        rec.onstop = () => resolve();
      });
      const sliceMs = Math.max(33, Math.round(1000 / nominalFps));
      rec.start(sliceMs);
      video.playbackRate = 1;
      video.currentTime = 0;
      // Watchdog: if Chrome suspends the recording video mid-export (the
      // same background-media pause that used to abort the download), resume
      // it; if the picture makes no progress for 30s, fail loudly instead
      // of recording a frozen/empty file forever.
      let lastT = -1;
      let lastProgressAt = Date.now();
      const watchdog = setInterval(() => {
        if (video.ended) return;
        if (video.paused) video.play().catch(() => {});
        const t = video.currentTime;
        if (Math.abs(t - lastT) > 0.01) {
          lastT = t;
          lastProgressAt = Date.now();
        }
      }, 1000);
      try {
        if (typeof video.requestVideoFrameCallback === "function") {
          await playVideoWithRetry(video);
          await new Promise((resolve, reject) => {
            const stallTimer = setInterval(() => {
              if (Date.now() - lastProgressAt > 30000) {
                clearInterval(stallTimer);
                reject(new Error("Recording stalled: the browser paused background video playback. Keep this tab in the foreground and try again."));
              }
            }, 2000);
            const onFrame = (_now, meta) => {
              const t = meta.mediaTime;
              if (video.ended || t >= (video.duration || 0) - 0.02) {
                ctx.drawImage(video, 0, 0, w, h);
                paintMarks(ctx, t, w, h, bitmaps);
                clearInterval(stallTimer);
                resolve();
                return;
              }
              ctx.drawImage(video, 0, 0, w, h);
              paintMarks(ctx, t, w, h, bitmaps);
              if (btn) {
                btn.textContent = `Recording ${fmtTime(t)} / ${fmtTime(video.duration)} @ ${nominalFps}fps`;
              }
              video.requestVideoFrameCallback(onFrame);
            };
            video.requestVideoFrameCallback(onFrame);
          });
        } else {
          await playVideoWithRetry(video);
          await new Promise((resolve, reject) => {
            const stallTimer = setInterval(() => {
              if (Date.now() - lastProgressAt > 30000) {
                clearInterval(stallTimer);
                reject(new Error("Recording stalled: the browser paused background video playback. Keep this tab in the foreground and try again."));
              }
            }, 2000);
            const draw = () => {
              if (video.ended || video.currentTime >= (video.duration || 0) - 0.05) {
                ctx.drawImage(video, 0, 0, w, h);
                paintMarks(ctx, video.currentTime, w, h, bitmaps);
                clearInterval(stallTimer);
                resolve();
                return;
              }
              ctx.drawImage(video, 0, 0, w, h);
              paintMarks(ctx, video.currentTime, w, h, bitmaps);
              if (btn) btn.textContent = `Recording ${fmtTime(video.currentTime)} / ${fmtTime(video.duration)}`;
              requestAnimationFrame(draw);
            };
            requestAnimationFrame(draw);
          });
        }
      } finally {
        clearInterval(watchdog);
      }
      video.pause();
      rec.stop();
      await stopped;
      for (const item of bitmaps) {
        try {
          item.bmp.close();
        } catch (_) {}
      }
      const blob = new Blob(chunks, { type: mime.split(";")[0] || "video/webm" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "allrack-marked.webm";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
      toast(`Marked video downloaded at ~${nominalFps} fps (${mime.includes("vp9") ? "VP9" : "VP8"}).`);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not build the marked video.");
    } finally {
      try {
        if (video) video.pause();
      } catch (_) {}
      try {
        recVideoHolder.remove();
      } catch (_) {}
      btn.dataset.busy = "0";
      btn.disabled = false;
      btn.textContent = "Download marked video";
      if (wasSmooth && overlayBuffer.length >= 1) {
        smoothEnabled = true;
        ensureRenderLoop();
      }
      updateUI();
    }
  }

  function paintMarks(ctx, t, w, h, bitmaps) {
    let best = null;
    for (let i = 0; i < bitmaps.length; i++) {
      if (bitmaps[i].t <= t + 0.15) best = bitmaps[i];
      else break;
    }
    if (best) ctx.drawImage(best.bmp, 0, 0, w, h);
  }

  function ensureControlsBar(stage) {
    const parent = stage.parentElement;
    if (!parent) return;

    // Clean up any legacy nodes from earlier version
    const legacy = stage.querySelector("canvas.live-display-buffer, canvas.allrack-buffer-player");
    if (legacy) legacy.remove();
    const legacyBar = parent.querySelector(".allrack-buffer-bar");
    if (legacyBar) legacyBar.remove();

    let bar = parent.querySelector(".allrack-smooth-bar");
    if (!bar) {
      bar = document.createElement("div");
      bar.className = "allrack-smooth-bar";
      bar.style.cssText =
        "display:none;flex-direction:column;gap:8px;margin-top:10px;padding:10px 12px;border-radius:10px;background:var(--gray-soft);border:1px solid var(--line);";

      // Scrubbable YouTube-style dual progress bar (buffered range + playback head)
      const track = document.createElement("div");
      track.className = "allrack-smooth-track";
      track.title = "Click anywhere in the buffered range to scrub smoothly";
      track.style.cssText =
        "position:relative;height:8px;border-radius:99px;background:var(--line2);cursor:pointer;overflow:hidden;";

      const bufFill = document.createElement("div");
      bufFill.className = "allrack-smooth-buf";
      bufFill.style.cssText =
        "position:absolute;left:0;top:0;bottom:0;width:0%;background:rgba(30,79,224,0.32);border-radius:99px;transition:width 0.2s;";

      const playFill = document.createElement("div");
      playFill.className = "allrack-smooth-play";
      playFill.style.cssText =
        "position:absolute;left:0;top:0;bottom:0;width:0%;background:var(--blue);border-radius:99px;";

      track.appendChild(bufFill);
      track.appendChild(playFill);

      track.addEventListener("click", (e) => {
        if (!smoothVideo || maxBufferedT <= 0) return;
        const rect = track.getBoundingClientRect();
        const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
        const total = Math.max(videoDuration, maxBufferedT, 1);
        const target = Math.min(maxBufferedT, pct * total);
        smoothEnabled = true;
        isBufferingWait = false;
        smoothVideo.currentTime = target;
        ensureRenderLoop();
        updateUI();
      });

      const row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:12px;";

      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "btn sm allrack-smooth-toggle-play";
      playBtn.textContent = "Pause";
      playBtn.addEventListener("click", () => {
        if (!smoothEnabled) {
          smoothEnabled = true;
          userPaused = false;
          isBufferingWait = false;
          ensureRenderLoop();
        } else {
          userPaused = !userPaused;
          if (!userPaused) isBufferingWait = false;
          if (userPaused && smoothVideo && !smoothVideo.paused) smoothVideo.pause();
        }
        updateUI();
      });

      const modeBtn = document.createElement("button");
      modeBtn.type = "button";
      modeBtn.className = "btn sm ghost allrack-smooth-mode";
      modeBtn.textContent = "Show Raw Frame";
      modeBtn.addEventListener("click", () => {
        smoothEnabled = !smoothEnabled;
        userChoseRaw = !smoothEnabled;
        if (!smoothEnabled) {
          if (smoothVideo && !smoothVideo.paused) smoothVideo.pause();
          hideSmoothCanvas();
        } else {
          userPaused = false;
          isBufferingWait = false;
          ensureRenderLoop();
        }
        updateUI();
      });

      const speedSel = document.createElement("select");
      speedSel.className = "allrack-smooth-speed";
      speedSel.setAttribute("aria-label", "Smooth playback speed");
      speedSel.style.cssText =
        "border:1px solid var(--line2);background:var(--card);color:var(--ink);border-radius:8px;padding:4px 8px;font-size:12px;font-weight:600;min-height:2rem;";
      for (const spd of [0.5, 1, 1.5, 2]) {
        const opt = document.createElement("option");
        opt.value = String(spd);
        opt.textContent = `${spd}×`;
        if (spd === 1) opt.selected = true;
        speedSel.appendChild(opt);
      }
      speedSel.addEventListener("change", () => {
        playbackRate = Number(speedSel.value) || 1;
        if (smoothVideo) smoothVideo.playbackRate = playbackRate;
      });

      const meta = document.createElement("span");
      meta.className = "allrack-smooth-meta";
      meta.style.cssText = "color:var(--muted);font-weight:600;margin-left:auto;";

      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "btn sm allrack-download-marked";
      dlBtn.textContent = "Download marked video";
      dlBtn.addEventListener("click", () => downloadMarkedVideo(dlBtn));

      const runPrevLbl = document.createElement("label");
      runPrevLbl.className = "allrack-run-preview-label";
      runPrevLbl.title =
        "Plays full-speed video during inference (boxes still update once per sample). On 4-core CPUs this costs ~25% of the analysis speed — leave it off for faster runs.";
      runPrevLbl.style.cssText =
        "display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:var(--ink2);cursor:pointer;user-select:none;";
      runPrevLbl.innerHTML =
        '<input type="checkbox" class="allrack-run-preview-cb" style="accent-color:var(--blue);"> Smooth preview (video only) while running';
      const runPrevCb = runPrevLbl.querySelector(".allrack-run-preview-cb");
      loadRunPreviewPref();
      if (runPrevCb) {
        runPrevCb.checked = runVideoOnlyPreview;
        runPrevCb.addEventListener("change", () => {
          saveRunPreviewPref(runPrevCb.checked);
          if (isInferenceRunning()) syncStage();
        });
      }

      const densifyLbl = document.createElement("label");
      densifyLbl.className = "allrack-densify-export-label";
      densifyLbl.title = "Export holds detection marks at native frame times (slower download prep)";
      densifyLbl.style.cssText =
        "display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:var(--ink2);cursor:pointer;user-select:none;";
      densifyLbl.innerHTML =
        '<input type="checkbox" class="allrack-densify-export-cb" style="accent-color:var(--blue);"> 30fps marks on export (slower)';

      row.appendChild(playBtn);
      row.appendChild(modeBtn);
      row.appendChild(speedSel);
      row.appendChild(runPrevLbl);
      row.appendChild(dlBtn);
      row.appendChild(densifyLbl);
      row.appendChild(meta);

      bar.appendChild(track);
      bar.appendChild(row);
      stage.insertAdjacentElement("afterend", bar);
    }
    updateUI();
  }

  function bundleBuildTag() {
    // Version of the main app bundle currently executing — proves whether a
    // fresh deploy is actually loaded (stale-cache confusion cost us a day).
    const s = [...document.scripts].map((n) => n.src).find((u) => /index-[a-z0-9]+\.js/.test(u));
    const m = s ? s.match(/[?&]v=(\d+)/) : null;
    return m ? `build v${m[1]}` : "build ?";
  }

  function updateUI() {
    const bar = document.querySelector(".allrack-smooth-bar");
    const stage = document.querySelector(".live-stage");
    const running = isInferenceRunning();

    if (!bar || !stage) return;

    if (
      !running &&
      overlayBuffer.length === 0 &&
      !document.querySelector('input[aria-label="Scrub sampled frames"]')
    ) {
      bar.style.display = "none";
      hideSmoothCanvas();
      return;
    }
    if (running && !runVideoOnlyPreview && overlayBuffer.length === 0) {
      bar.style.display = "none";
      return;
    }

    bar.style.display = "flex";
    const total = Math.max(videoDuration, maxBufferedT, 1);
    const cur = smoothVideo ? smoothVideo.currentTime : 0;
    const bufPct = Math.max(0, Math.min(100, (Math.max(0, maxBufferedT) / total) * 100));
    const playPct = Math.max(0, Math.min(100, (cur / total) * 100));

    const bufEl = bar.querySelector(".allrack-smooth-buf");
    const playEl = bar.querySelector(".allrack-smooth-play");
    if (bufEl) bufEl.style.width = `${bufPct}%`;
    if (playEl) playEl.style.width = `${playPct}%`;

    const playBtn = bar.querySelector(".allrack-smooth-toggle-play");
    const modeBtn = bar.querySelector(".allrack-smooth-mode");
    const meta = bar.querySelector(".allrack-smooth-meta");

    if (playBtn) {
      playBtn.textContent = !smoothEnabled || userPaused ? "Play Smooth" : "Pause";
    }
    if (modeBtn) {
      modeBtn.textContent = smoothEnabled ? "Raw Frame View" : "Smooth Buffered View";
    }

    const pill = getStatusPill(stage);
    if (!smoothEnabled) {
      pill.style.display = "none";
      if (meta) {
        meta.textContent = `Raw frame view · ${overlayBuffer.length} frame(s) buffered (${fmtTime(maxBufferedT)}) · ${bundleBuildTag()}`;
      }
      return;
    }

    if (running && runVideoOnlyPreview && smoothEnabled) {
      pill.style.display = "inline-flex";
      const trail = Math.max(0, cur - frontierTime);
      pill.textContent = userPaused
        ? `Live preview paused · frontier ${fmtTime(frontierTime)}`
        : `Live smooth preview 1× · marks to ${fmtTime(frontierTime)}${trail > 2 ? ` (${trail.toFixed(0)}s behind video)` : ""}`;
      if (meta) {
        const native = window.__allrackNativeInfer;
        const inferHint = native && native.ok ? "Native ONNX on" : "WASM inference — enable native worker for speed";
        meta.textContent = `${inferHint} · marks ${overlayBuffer.length} @ 1/s · video plays 1×, marks trail analysis · ${bundleBuildTag()}`;
      }
    } else if (running && overlayBuffer.length < INITIAL_BUFFER_FRAMES) {
      pill.style.display = "inline-flex";
      pill.textContent = `Buffering smooth output… ${overlayBuffer.length} / ${INITIAL_BUFFER_FRAMES} frames`;
      if (meta) {
        meta.textContent = `Pre-buffering ${overlayBuffer.length}/${INITIAL_BUFFER_FRAMES}s before smooth 30fps playback…`;
      }
    } else if (running && isBufferingWait) {
      const ahead = Math.max(0, maxBufferedT - cur).toFixed(1);
      pill.style.display = "inline-flex";
      pill.textContent = `Buffering ahead… ${ahead}s / ${RESUME_BUFFER_SEC}s`;
      if (meta) {
        meta.textContent = `Buffering next frames · ${fmtTime(cur)} / ${fmtTime(maxBufferedT)} buffered`;
      }
    } else {
      pill.style.display = "inline-flex";
      pill.textContent = userPaused
        ? `Smooth Buffered · Paused (${fmtTime(cur)})`
        : `Smooth 30fps · ${fmtTime(cur)} / ${fmtTime(Math.max(0, maxBufferedT))} buffered`;
      if (meta) {
        meta.textContent = running
          ? `Playing smooth buffer · ${fmtTime(cur)} / ${fmtTime(maxBufferedT)} ready (${overlayBuffer.length} frames)`
          : `All ${overlayBuffer.length} frames buffered · ${fmtTime(cur)} / ${fmtTime(total)}`;
      }
    }
  }

  // Debug hook: expose the smooth preview state on window so it can be
  // inspected (headless CDP / console) without digging into the closure.
  // Read-only snapshot; safe to leave in.
  window.__allrackSmoothDebug = function () {
    if (!smoothVideo) return { exists: false };
    const stage = document.querySelector(".live-stage");
    const disp = stage ? getStageDisplayVideo(stage) : null;
    const cap = stage ? getCaptureVideo(stage) : null;
    const cs = smoothVideo ? getComputedStyle(smoothVideo) : null;
    const ds = disp ? getComputedStyle(disp) : null;
    return {
      exists: true,
      paused: smoothVideo.paused,
      currentTime: smoothVideo.currentTime,
      readyState: smoothVideo.readyState,
      playbackRate: smoothVideo.playbackRate,
      duration: smoothVideo.duration,
      videoWidth: smoothVideo.videoWidth,
      hasSrc: !!smoothVideo.src,
      error: smoothVideo.error ? smoothVideo.error.code : null,
      smoothEnabled: smoothEnabled,
      runVideoOnlyPreview: runVideoOnlyPreview,
      running: isInferenceRunning(),
      overlayBuffer: overlayBuffer.length,
      overlayFirstT: overlayBuffer.length ? overlayBuffer[0].t : null,
      overlayLastT: overlayBuffer.length ? overlayBuffer[overlayBuffer.length - 1].t : null,
      maxBufferedT: maxBufferedT,
      rafId: !!rafId,
      smoothVisible: cs ? { display: cs.display, opacity: cs.opacity, zIndex: cs.zIndex } : null,
      displayVideo: disp
        ? { t: disp.currentTime, paused: disp.paused, readyState: disp.readyState, opacity: ds ? ds.opacity : null, display: ds ? ds.display : null }
        : null,
      captureVideo: cap
        ? { t: cap.currentTime, paused: cap.paused, readyState: cap.readyState }
        : null,
      // v28 diagnostics for the startup hold + render-loop health.
      overlayEventsActive: overlayEventsActive(),
      overlayEventSeenMsAgo: overlayEventSeen ? Math.round(performance.now() - overlayEventSeen) : null,
      userPaused: userPaused,
      runAgeSec: runStartMs ? Math.round((performance.now() - runStartMs) / 100) / 10 : null,
      tickCount: tickCount,
      lastTickMsAgo: lastTickMs ? Math.round(performance.now() - lastTickMs) : null,
      paintErrors: paintErrors,
    };
  };

  // Full Live Lab diagnostic for CDP verification: model load states, the
  // overlay canvas content, and whether the captured detection marks that
  // feed "Download marked video" are actually non-blank. Read-only.
  window.__allrackEvalDiag = async function () {
    const txt = document.body.textContent || "";
    const modelStatus = {};
    for (const key of ["cam04cctv-v1", "yolov8n", "yolo26n-reid", "dumbbell-v3"]) {
      const i = txt.indexOf(key);
      modelStatus[key] = i >= 0 ? txt.slice(Math.max(0, i - 40), i + 140).replace(/\s+/g, " ") : "(not on page)";
    }
    const stage = document.querySelector(".live-stage");
    const overlay = stage ? stage.querySelector("canvas.live-overlay") : null;
    let overlayCanvas = null;
    if (overlay && overlay.width > 0 && overlay.height > 0) {
      try {
        const off = document.createElement("canvas");
        off.width = overlay.width;
        off.height = overlay.height;
        const ctx = off.getContext("2d");
        ctx.drawImage(overlay, 0, 0);
        const d = ctx.getImageData(0, 0, off.width, off.height).data;
        let painted = 0;
        for (let i = 3; i < d.length; i += 4) if (d[i] > 10) painted++;
        overlayCanvas = { w: overlay.width, h: overlay.height, paintedPx: painted };
      } catch (e) {
        overlayCanvas = { error: String(e) };
      }
    }
    // Non-blank check on captured overlay blobs (the download's marks).
    async function blobPainted(blob) {
      try {
        const bmp = await createImageBitmap(blob);
        const off = document.createElement("canvas");
        off.width = bmp.width;
        off.height = bmp.height;
        const ctx = off.getContext("2d");
        ctx.drawImage(bmp, 0, 0);
        const d = ctx.getImageData(0, 0, off.width, off.height).data;
        let painted = 0;
        for (let i = 3; i < d.length; i += 4) if (d[i] > 10) painted++;
        bmp.close();
        return painted;
      } catch (_) {
        return -1;
      }
    }
    const samples = [];
    if (overlayBuffer.length) {
      const idxs = [0, Math.floor(overlayBuffer.length / 2), overlayBuffer.length - 1];
      for (const ix of idxs) {
        samples.push({ t: overlayBuffer[ix].t, paintedPx: await blobPainted(overlayBuffer[ix].blob) });
      }
    }
    const dlBtn = document.querySelector(".allrack-download-marked");
    return {
      modelStatus,
      nativeInfer: window.__allrackNativeInfer || null,
      overlayCanvas,
      overlaySamples: samples,
      overlayCount: overlayBuffer.length,
      downloadBtn: dlBtn ? { text: dlBtn.textContent, disabled: dlBtn.disabled } : null,
      runPreviewChecked: (document.querySelector(".allrack-run-preview-cb") || {}).checked ?? null,
    };
  };

  // ── Smooth 30fps Render Loop ────────────────────────────────────────────────
  function ensureRenderLoop() {
    if (rafId) return;
    rafId = requestAnimationFrame(renderTick);
  }

  function stopRenderLoop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  let uiTick = 0;
  let lastOverlayPaintMs = 0;
  // v28: render-loop health counters (exposed via __allrackSmoothDebug).
  let tickCount = 0;
  let lastTickMs = 0;
  let paintErrors = 0;

  function drawCompositedOverlay(ctx, w, h, mediaTime, idx) {
    if (idx < 0) return;
    if (idx !== lastRenderedOverlayIdx) {
      if (crossfadePrevBitmap && crossfadePrevBitmap !== activeOverlayBitmap) {
        try {
          crossfadePrevBitmap.close();
        } catch (_) {}
      }
      crossfadePrevBitmap = activeOverlayBitmap;
      crossfadeStartMs = performance.now();
      lastRenderedOverlayIdx = idx;
    }
    requestDecodeOverlay(idx);
    if (!activeOverlayBitmap && !crossfadePrevBitmap) return;
    const now = performance.now();
    const blend =
      crossfadePrevBitmap && now - crossfadeStartMs < OVERLAY_CROSSFADE_MS
        ? (now - crossfadeStartMs) / OVERLAY_CROSSFADE_MS
        : 1;
    // A bitmap may be closed by the decode path while still referenced here
    // (crossfadePrevBitmap can alias activeOverlayBitmap). A closed bitmap
    // makes drawImage throw, which used to kill the whole render loop and
    // freeze the preview with a blank overlay — so draw defensively and
    // never close a bitmap the active slot still points at.
    try {
      if (crossfadePrevBitmap && blend < 1) {
        ctx.save();
        ctx.globalAlpha = 1 - blend;
        ctx.drawImage(crossfadePrevBitmap, 0, 0, w, h);
        ctx.globalAlpha = blend;
        if (activeOverlayBitmap) ctx.drawImage(activeOverlayBitmap, 0, 0, w, h);
        ctx.restore();
      } else if (activeOverlayBitmap) {
        ctx.drawImage(activeOverlayBitmap, 0, 0, w, h);
        if (blend >= 1 && crossfadePrevBitmap && crossfadePrevBitmap !== activeOverlayBitmap) {
          try {
            crossfadePrevBitmap.close();
          } catch (_) {}
          crossfadePrevBitmap = null;
        } else if (blend >= 1 && crossfadePrevBitmap === activeOverlayBitmap) {
          crossfadePrevBitmap = null;
        }
      }
    } catch (_) {
      paintErrors++;
      // The offending bitmap is unusable — drop both references so the next
      // decoded overlay takes over instead of throwing every frame.
      crossfadePrevBitmap = null;
      activeOverlayBitmap = null;
      activeOverlayIdx = -1;
    }
    void mediaTime;
  }

  function renderTick() {
    rafId = 0;
    tickCount++;
    lastTickMs = performance.now();
    const stage = document.querySelector(".live-stage");
    if (!stage || !smoothEnabled || !smoothVideo) {
      hideSmoothCanvas();
      setDisplayVideoMasked(false);
      return;
    }

    const running = isInferenceRunning();
    const runPreview = running && runVideoOnlyPreview;
    const readyToShow =
      runPreview && smoothVideo.readyState >= 2
        ? true
        : overlayBuffer.length >= INITIAL_BUFFER_FRAMES || (!running && overlayBuffer.length >= 1);

    if (!readyToShow) {
      const c = stage.querySelector("canvas.allrack-smooth-canvas");
      if (c) c.style.display = "none";
      setDisplayVideoMasked(false);
      if (++uiTick % 8 === 0) updateUI();
      rafId = requestAnimationFrame(renderTick);
      return;
    }

    const canvas = getSmoothCanvas(stage);
    canvas.style.display = "block";
    showSmoothVideo(stage);
    setDisplayVideoMasked(true);

    const cur = smoothVideo.currentTime;
    const ahead = maxBufferedT - cur;

    if (userPaused) {
      if (!smoothVideo.paused) smoothVideo.pause();
    } else if (running && runPreview) {
      isBufferingWait = false;
      runPlaybackMode = "videoOnly";
      const limit = getInferenceFrontier(stage);
      frontierTime = Math.max(frontierTime, limit);
      // Smooth preview during a run: play the video continuously at the
      // user's rate (real-time), independent of the frontier. The frontier
      // only advances ~1s per inference sample (~1.7s), so capping the
      // video at the frontier made it crawl in start-stop bursts (~0.19x)
      // and hard-pauses froze it for seconds. Scoring is untouched — the
      // samples still land at 1/s and the overlay just shows the latest
      // sample's boxes (they lag the video by ~1 sample, which is fine
      // for a preview). Only hold at the very start before anything is
      // analysed, and never seek backwards (seeking a large WebM froze
      // the preview for seconds).
      let at = smoothVideo.currentTime;
      if (userPaused) {
        if (!smoothVideo.paused) smoothVideo.pause();
      } else if (
        (limit <= 0.1 && at <= 0.1) ||
        // Hold on the first frame until the first analysed sample exists
        // (25 s safety valve if an older bundle never announces overlays).
        (overlayEventSeen === 0 && performance.now() - runStartMs < 25000)
      ) {
        if (!smoothVideo.paused) smoothVideo.pause();
      } else if (smoothVideo.readyState >= 2) {
        // Continuous real-time preview (v27): play at the user's rate even
        // though analysis trails the video (frontier ~0.2x on slow-seeking
        // WebM). The old frontier-rate pacing made the visible preview crawl
        // at 0.15-0.5x with constant pause/play stutter (measured 0.22x over
        // 140s on test.webm) — the delay the operator reported. Boxes show
        // the latest analysed sample and the pill shows how far the marks
        // trail, so nobody is misled. Scoring is untouched: samples still
        // land at 1/s and the overlay just shows the latest sample's boxes.
        if (smoothVideo.ended) {
          try {
            smoothVideo.currentTime = 0;
          } catch (_) {}
        }
        if (Math.abs(smoothVideo.playbackRate - playbackRate) > 0.05) {
          smoothVideo.playbackRate = playbackRate;
        }
        if (smoothVideo.paused) smoothVideo.play().catch(() => {});
      }
    } else if (running) {
      runPlaybackMode = "composited";
      if (isBufferingWait) {
        if (!smoothVideo.paused) smoothVideo.pause();
        if (ahead >= RESUME_BUFFER_SEC) {
          isBufferingWait = false;
          smoothVideo.playbackRate = playbackRate;
          smoothVideo.play().catch(() => {});
        }
      } else if (ahead <= 0.12) {
        isBufferingWait = true;
        if (!smoothVideo.paused) smoothVideo.pause();
      } else if (smoothVideo.paused && smoothVideo.readyState >= 2) {
        smoothVideo.playbackRate = playbackRate;
        smoothVideo.play().catch(() => {});
      }
    } else {
      // Run finished — entire video is buffered, play smoothly end-to-end and loop
      isBufferingWait = false;
      const limit = Math.max(maxBufferedT, videoDuration > 0 ? videoDuration - 0.1 : maxBufferedT);
      if (cur >= limit && limit > 0.5) {
        smoothVideo.currentTime = 0;
      }
      if (smoothVideo.paused && smoothVideo.readyState >= 2) {
        smoothVideo.playbackRate = playbackRate;
        smoothVideo.play().catch(() => {});
      }
    }

    // The browser composites the dedicated video element directly. The canvas
    // only paints detection marks, avoiding a full native-resolution video copy
    // on every display refresh while inference is competing for CPU.
    // Guarded: a paint failure must never kill the render loop (it used to
    // freeze the preview with a blank overlay).
    try {
      if (smoothVideo.readyState >= 2 && smoothVideo.videoWidth > 0) {
        const now = performance.now();
        if (now - lastOverlayPaintMs >= 1000 / OVERLAY_RENDER_FPS) {
          lastOverlayPaintMs = now;
          const scale = Math.min(1, MAX_OVERLAY_WIDTH / smoothVideo.videoWidth);
          const w = Math.max(1, Math.round(smoothVideo.videoWidth * scale));
          const h = Math.max(1, Math.round(smoothVideo.videoHeight * scale));
          if (canvas.width !== w) canvas.width = w;
          if (canvas.height !== h) canvas.height = h;
          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.clearRect(0, 0, w, h);
            // Hold the most recently analysed boxes when playback is ahead of
            // inference. They update once per model sample instead of flashing.
            const idx = findOverlayIndexForTime(smoothVideo.currentTime);
            if (idx >= 0) {
              drawCompositedOverlay(ctx, w, h, smoothVideo.currentTime, idx);
            }
          }
          if (pendingRunOverlayFrame) pendingRunOverlayFrame = false;
        }
      }
    } catch (_) {
      paintErrors++;
    }

    if (!running) runPlaybackMode = "composited";
    if (++uiTick % 6 === 0) updateUI();
    rafId = requestAnimationFrame(renderTick);
  }

  // ── Lifecycle Binding ───────────────────────────────────────────────────────
  function syncStage() {
    if (isHeadlessInference()) {
      stopRenderLoop();
      if (smoothVideo && !smoothVideo.paused) smoothVideo.pause();
      return;
    }
    const stage = document.querySelector(".live-stage");
    const running = isInferenceRunning();

    if (running && !wasRunning) {
      userChoseRaw = false;
      overlayEventSeen = 0;
      runStartMs = performance.now();
      clearBuffer();
      frontierTime = 0;
      pendingRunOverlayFrame = false;
      runPlaybackMode = "videoOnly";
      lastRenderedOverlayIdx = -1;
      loadRunPreviewPref();
      if (memoryFile && !smoothVideoUrl) initSmoothVideo(memoryFile);
      if (runVideoOnlyPreview && !isHeadlessInference()) {
        smoothEnabled = true;
        userPaused = false;
        isBufferingWait = false;
        if (smoothVideo) {
          try {
            smoothVideo.pause();
            smoothVideo.currentTime = 0;
          } catch (_) {}
          smoothVideo.playbackRate = playbackRate;
        }
        ensureRenderLoop();
      } else {
        smoothEnabled = false;
        userPaused = true;
        stopRenderLoop();
      }
    }
    if (!running && wasRunning && overlayBuffer.length >= 1) {
      runPlaybackMode = "composited";
      smoothEnabled = true;
      userPaused = false;
      isBufferingWait = false;
      ensureRenderLoop();
    }
    wasRunning = running;

    if (!stage) {
      if (smoothVideo && !smoothVideo.paused) smoothVideo.pause();
      stopRenderLoop();
      boundDisplayVideo = null;
      return;
    }

    const displayVid = getStageDisplayVideo(stage);
    const videos = stage.querySelectorAll("video");
    if (displayVid) {
      displayVid.style.visibility = "";
      if (displayVid.preload !== "auto") displayVid.preload = "auto";
      if (boundDisplayVideo !== displayVid) {
        boundDisplayVideo = displayVid;
        displayVid.addEventListener("seeked", () => {
          if (isInferenceRunning()) {
            return;
          } else if (smoothEnabled) {
            // Operator clicked a frame/event to inspect after run finished — show raw frame
            smoothEnabled = false;
            if (smoothVideo && !smoothVideo.paused) smoothVideo.pause();
            hideSmoothCanvas();
            updateUI();
          }
        });
      }
    }
    if (videos[1] && videos[1].preload !== "auto") {
      videos[1].preload = "auto";
    }

    ensureControlsBar(stage);
    if (running) {
      // Self-heal: during a run the preview must be live unless the operator
      // explicitly chose Raw view (a stray seek event or a late checkbox tick
      // used to leave it stuck on a frozen raw frame for the whole run).
      if (runVideoOnlyPreview && !smoothEnabled && !userChoseRaw) {
        smoothEnabled = true;
        userPaused = false;
        isBufferingWait = false;
        updateUI();
      }
      if (runVideoOnlyPreview && smoothEnabled) ensureRenderLoop();
      else stopRenderLoop();
    } else if (smoothEnabled && overlayBuffer.length >= 1) {
      ensureRenderLoop();
    }
  }

  let lastWatchT = -1;
  setInterval(() => {
    if (!isInferenceRunning() || isHeadlessInference()) return;
    // Exact event capture is in charge. The poller only reads a canvas the Lab
    // may already have moved past, so it stays off unless an older bundle never
    // announces overlays (no event 25 s into the run).
    if (overlayEventsActive()) return;
    if (overlayEventSeen === 0 && performance.now() - runStartMs < 25000) return;
    const stage = document.querySelector(".live-stage");
    const vid = getStageDisplayVideo(stage);
    if (!vid || vid.readyState < 2) return;
    const cap = getCaptureVideo(stage);
    let t = vid.currentTime;
    if (cap && cap.readyState >= 2) t = Math.max(t, cap.currentTime);
    t = Math.round(t * 100) / 100;
    if (Math.abs(t - lastWatchT) < 0.03) return;
    lastWatchT = t;
    frontierTime = Math.max(frontierTime, t);
    setTimeout(() => captureOverlaySnapshot(), 90);
  }, 100);

  let observerTimer = 0;
  function onDomChange() {
    if (observerTimer) return;
    observerTimer = setTimeout(() => {
      observerTimer = 0;
      if (isHeadlessInference()) {
        ensureBackgroundBanner();
        return;
      }
      ensureBackgroundBanner();
      if (isInferenceRunning()) {
        syncStage();
        return;
      }
      restoreVideoIfNeeded();
      syncStage();
    }, 200);
  }

  const obs = new MutationObserver(onDomChange);
  obs.observe(document.documentElement, { childList: true, subtree: true });

  setInterval(() => {
    if (isHeadlessInference()) {
      ensureBackgroundBanner();
      const pct = inferenceProgressPct();
      if (pct != null) bannerPctCache = pct;
      return;
    }
    ensureBackgroundBanner();
    syncStage();
    ensureCalibrateButton();
    if (isInferenceRunning()) return;
    if (!isEvaluationVisible()) return;
    restoreVideoIfNeeded();
  }, 1000);

  document.addEventListener(
    "click",
    (ev) => {
      const btn = ev.target instanceof Element ? ev.target.closest("button.nav-item") : null;
      if (!btn) return;
      if (isHeadlessInference()) stopRenderLoop();
    },
    true
  );

  loadRunPreviewPref();
  restoreVideoIfNeeded();
  syncStage();
  ensureBackgroundBanner();
})();
