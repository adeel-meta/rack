/* ALL Rack console: Live Lab capture fix v2.
 * The Lab captures frames from a hidden video element (ref uA) that is
 * styled opacity:0 + zIndex:-1. A fully-transparent video is skipped by
 * the browser compositor, so requestVideoFrameCallback (which the Lab's
 * seek helper Bn() waits on) does not fire reliably: Bn() falls back to
 * its 500ms timeout and drawImage() captures a STALE frame. The frame
 * fingerprint then matches the previous one, so the fast-scan skip reuses
 * the previous detections — which is why whole runs report identical
 * per-second values (det 36, cnt 35, slots 32) and 0 events while the
 * Python pipeline on the same file finds 8 events.
 *
 * v1 (opacity 0.01 only) did NOT fix it: the capture video sits BEHIND
 * the visible player (zIndex -1), so even at 0.01 opacity it is fully
 * occluded and the compositor can still skip it. v2 also brings it to
 * the FRONT (zIndex 9999) so it is never occluded, with pointerEvents
 * none so it never blocks clicks. At 0.01 opacity it is imperceptible.
 * A 2s interval re-applies the fix in case the Lab re-creates the video
 * or resets its style mid-run.
 * Defensive: only touches the hidden capture video
 * (video[aria-hidden="true"]); if it is not found, does nothing.
 * Loaded via dist/index.html like theme-toggle.js / member-photos.js.
 */
(function () {
  function fixCaptureVideo() {
    var cap = document.querySelector('video[aria-hidden="true"]');
    if (!cap) return false;
    cap.style.opacity = "0.01";
    cap.style.zIndex = "9999";
    cap.style.pointerEvents = "none";
    // Keep it composited even if the page re-renders it.
    cap.style.willChange = "transform";
    return true;
  }

  function schedule() {
    fixCaptureVideo();
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", schedule);
  } else {
    schedule();
  }
  // The Lab page mounts the capture video when it opens; re-check on any
  // DOM change and every 2s in case the Lab re-creates or re-styles it.
  new MutationObserver(schedule).observe(document.documentElement, {
    childList: true, subtree: true
  });
  setInterval(schedule, 2000);
})();
