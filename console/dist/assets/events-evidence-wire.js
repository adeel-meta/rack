/**
 * ALL Rack console — Events evidence wire (v1).
 *
 * WHY: events-evidence.js defines window.__allrackStampEvidence, which
 * captures the real CAM 04 frame at an event's time and stamps
 * ev.evidence / ev.equip ("Slot N · Dumbbell/Barbell", never a weight)
 * — but NOTHING ever calls it. The Lab's Push-to-Console mutation reads
 * p.evidence from the run result (null), so pushLiveEvents stored
 * img:"" and the Events page fell back to its stock-photo placeholder
 * ("Demo event — no video evidence"). The server and the Events page
 * already handle a data:image evidence frame correctly; only the call
 * was missing.
 *
 * HOW (extension pattern, no bundle/server edits): wrap window.fetch.
 * The console client posts every action to ./actions as
 * {action, args, actionCallId}. When the action is pushLiveEvents we
 * stamp each evidence-less event with the real frame BEFORE the request
 * goes out, by reusing __allrackStampEvidence against the Lab video
 * element still in the page (capture video first, else any ready video).
 * Everything else passes through byte-identical. Any failure stamps
 * nothing and forwards the original request unchanged — the push can
 * never break because of this file.
 *
 * HONESTY RULES (do not weaken): frame = the video frame at ev.t;
 * equip comes from the slot only ("Slot N · Dumbbell" when the
 * equipment class is unknown — the server defaults the same way);
 * no invented weight, no invented confidence (conf stays as the Lab
 * reported it; null stays null, the server stores 0 and the Events
 * page hides a 0 confidence); attribution stays the Lab's BoT-SORT+ReID
 * trackId/identity — this file never invents a member name.
 * Loaded via dist/index.html like events-evidence.js (defer).
 */
(function () {
  if (window.__allrackEvidenceWire) return;
  var state = (window.__allrackEvidenceWire = {
    installed: true,
    version: 1,
    stamped: 0,
    failed: 0,
    lastPushAt: null,
    lastError: null,
  });

  var origFetch = window.fetch.bind(window);

  function findVideo() {
    var vids = Array.prototype.slice.call(document.querySelectorAll("video"));
    if (!vids.length) return null;
    var ready = function (v) {
      return v && v.readyState >= 2 && v.videoWidth > 0 && isFinite(v.duration) && v.duration > 0;
    };
    // 1. The Lab's capture video (aria-hidden) — seeking it never moves
    //    the visible player. lab-capture-fix.js keeps it composited so
    //    requestVideoFrameCallback fires.
    for (var i = 0; i < vids.length; i++) {
      if (vids[i].getAttribute("aria-hidden") === "true" && ready(vids[i])) return vids[i];
    }
    // 2. Any other ready video (visible player).
    for (var j = 0; j < vids.length; j++) {
      if (ready(vids[j])) return vids[j];
    }
    return vids[0] || null;
  }

  // Stamp evidence onto the push payload's events in place.
  // events: the parsed args.events array (t/kind/trackId/slot/...).
  async function stampEvents(events) {
    var stamp = window.__allrackStampEvidence;
    var video = findVideo();
    if (typeof stamp !== "function" || !video) {
      state.lastError = !video ? "no video element" : "stamp function missing";
      return;
    }
    var w = video.videoWidth || 2560;
    var h = video.videoHeight || 1440;
    var before = video.currentTime;
    try {
      for (var i = 0; i < events.length; i++) {
        var e = events[i];
        if (!e || e.evidence) continue;
        if (e.kind !== "RETURN" && e.kind !== "MISSING") continue;
        // __allrackStampEvidence only needs {t, kind, slot, durationSec};
        // pass a copy so it cannot disturb the payload's other fields,
        // then copy back exactly the two fields it is allowed to add.
        var probe = { t: e.t, kind: e.kind, slot: typeof e.slot === "number" ? e.slot : null, durationSec: e.durationSec };
        try {
          await stamp(video, { events: [probe], frames: [] }, w, h);
        } catch (err) {
          state.failed += 1;
          state.lastError = String((err && err.message) || err);
          continue;
        }
        if (probe.evidence && String(probe.evidence).indexOf("data:image/") === 0) {
          e.evidence = probe.evidence;
          state.stamped += 1;
        } else {
          state.failed += 1;
        }
        // Equip: only from the slot, never a weight. The server applies
        // the same default, but set it here so the payload is explicit.
        if (!e.equip && typeof e.slot === "number") e.equip = "Slot " + e.slot + " · Dumbbell";
        else if (typeof e.equip === "string" && /kg/i.test(e.equip)) e.equip = null;
      }
    } finally {
      // Best effort: put the video back where it was.
      try {
        if (video && isFinite(before) && Math.abs(video.currentTime - before) > 0.05) video.currentTime = before;
      } catch (err) {}
    }
  }

  window.fetch = function (input, init) {
    var url = typeof input === "string" ? input : (input && input.url) || "";
    var method = (init && init.method) || (input && input.method) || "GET";
    var bodyText = init && init.body;
    if (method !== "POST" || url.indexOf("/actions") === -1 || typeof bodyText !== "string") {
      return origFetch.apply(window, arguments);
    }
    var parsed;
    try {
      parsed = JSON.parse(bodyText);
    } catch (err) {
      return origFetch.apply(window, arguments);
    }
    if (!parsed || parsed.action !== "pushLiveEvents" || !parsed.args || !Array.isArray(parsed.args.events)) {
      return origFetch.apply(window, arguments);
    }
    var events = parsed.args.events;
    var need = events.some(function (e) { return e && !e.evidence; });
    if (!need) return origFetch.apply(window, arguments);
    state.lastPushAt = new Date().toISOString();
    // Stamp first (bounded by the stamp function's own 8s/seek timeouts),
    // then forward the same request with the stamped body. On ANY error
    // forward the original body unchanged.
    return stampEvents(events)
      .catch(function (err) {
        state.lastError = String((err && err.message) || err);
      })
      .then(function () {
        var newInit = {};
        for (var k in init) newInit[k] = init[k];
        newInit.body = JSON.stringify(parsed);
        return origFetch(url, newInit);
      });
  };

  // Never break the page if anything above throws during setup.
  try {
    console.log("[allrack] events-evidence-wire v1 installed (pushLiveEvents stamping)");
  } catch (err) {}
})();
