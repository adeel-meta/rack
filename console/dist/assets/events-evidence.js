/**
 * Stamps Live Lab scored events with the CAM 04 frame the model saw,
 * the slot label, and the detection confidence. Scoring is untouched:
 * this runs after the run result exists and only adds fields the
 * Events page and pushLiveEvents already know how to store.
 */
(function () {
  var RACK = [[1870, 380], [2100, 370], [1950, 1440], [1570, 1440]];
  var RAIL_A = [1740, 1420];
  var RAIL_B = [2040, 490];
  var BANDS = [[0, 0.0896], [0.0896, 0.1413], [0.1413, 0.1902], [0.1902, 0.231], [0.231, 0.2678], [0.2678, 0.4552], [0.4552, 0.6399], [0.6399, 0.6696], [0.6696, 0.6924], [0.6924, 0.7165], [0.7165, 0.7296], [0.7296, 0.7383], [0.7383, 0.7467], [0.7467, 0.755], [0.755, 0.7638], [0.7638, 0.7713], [0.7713, 0.7807], [0.7807, 0.7876], [0.7876, 0.795], [0.795, 0.8031], [0.8031, 0.8098], [0.8098, 0.8174], [0.8174, 0.8255], [0.8255, 0.8335], [0.8335, 0.8462], [0.8462, 0.8597], [0.8597, 0.8739], [0.8739, 0.8865], [0.8865, 0.8985], [0.8985, 0.9097], [0.9097, 0.9192], [0.9192, 1]];

  function scale(pt, w, h) {
    return [pt[0] * w / 2560, pt[1] * h / 1440];
  }

  function inside(x, y, poly) {
    var hit = false;
    for (var i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      var a = poly[i], b = poly[j];
      if (!a || !b) continue;
      if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) hit = !hit;
    }
    return hit;
  }

  function slotOf(x, y, w, h) {
    var poly = RACK.map(function (p) { return scale(p, w, h); });
    if (!inside(x, y, poly)) return null;
    var a = scale(RAIL_A, w, h), b = scale(RAIL_B, w, h);
    var dx = b[0] - a[0], dy = b[1] - a[1], n = dx * dx + dy * dy;
    if (!n) return null;
    var t = ((x - a[0]) * dx + (y - a[1]) * dy) / n;
    for (var i = 0; i < BANDS.length; i++) {
      var band = BANDS[i];
      if (t >= band[0] && t < band[1]) return i;
    }
    return null;
  }

  function held(x, y, persons) {
    for (var i = 0; i < persons.length; i++) {
      var box = persons[i] && persons[i].box;
      if (!box || box.length < 4) continue;
      if (x >= box[0] && x <= box[2] && y >= box[1] && y <= box[3]) return true;
    }
    return false;
  }

  function bestDet(frames, ev, w, h) {
    if (typeof ev.slot !== "number") return null;
    var anchors = [ev.t];
    if (ev.kind === "MISSING" && typeof ev.durationSec === "number") anchors.push(ev.t - ev.durationSec);
    var best = null;
    for (var i = 0; i < frames.length; i++) {
      var frame = frames[i];
      var near = false;
      for (var a = 0; a < anchors.length; a++) {
        if (Math.abs(frame.t - anchors[a]) <= 12) near = true;
      }
      if (!near) continue;
      var persons = frame.persons || [];
      var dets = [].concat(frame.dumbbells || [], frame.barbellDets || []);
      for (var d = 0; d < dets.length; d++) {
        var det = dets[d];
        if (!det || typeof det.conf !== "number" || typeof det.x0 !== "number") continue;
        var cx = (det.x0 + det.x1) / 2, cy = (det.y0 + det.y1) / 2;
        if (held(cx, cy, persons)) continue;
        if (slotOf(cx, cy, w, h) !== ev.slot) continue;
        if (!best || det.conf > best.conf) best = det;
      }
    }
    return best;
  }

  function seekTo(video, t) {
    var dur = video.duration;
    var target = t;
    if (Number.isFinite(dur) && dur > 0) target = Math.min(Math.max(0, t), Math.max(0, dur - 0.04));
    if (Math.abs(video.currentTime - target) < 0.045 && video.readyState >= 2 && !video.seeking) {
      return Promise.resolve();
    }
    return new Promise(function (resolve) {
      var done = false;
      var finish = function () {
        if (done) return;
        done = true;
        video.removeEventListener("seeked", onSeeked);
        resolve();
      };
      var onSeeked = function () {
        if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(function () { finish(); });
        else finish();
      };
      video.addEventListener("seeked", onSeeked);
      try { video.pause(); video.currentTime = target; } catch (err) { finish(); return; }
      setTimeout(finish, 8000);
    });
  }

  function frameUrl(video) {
    var w = video.videoWidth || 0, h = video.videoHeight || 0;
    if (!w || !h) return null;
    var scale = Math.min(1, 1280 / w);
    var canvas = document.createElement("canvas");
    canvas.width = Math.max(2, Math.round(w * scale));
    canvas.height = Math.max(2, Math.round(h * scale));
    var ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    var url = canvas.toDataURL("image/jpeg", 0.82);
    if (url.length > 1800000) url = canvas.toDataURL("image/jpeg", 0.6);
    return url.length > 1800000 ? null : url;
  }

  window.__allrackStampEvidence = async function (video, result, w, h) {
    if (!result || !Array.isArray(result.events)) return;
    var frames = result.frames || [];
    var width = w || (video && video.videoWidth) || 2560;
    var height = h || (video && video.videoHeight) || 1440;
    for (var i = 0; i < result.events.length; i++) {
      var ev = result.events[i];
      if (!ev || (ev.kind !== "RETURN" && ev.kind !== "MISSING")) continue;
      if (typeof ev.slot === "number") {
        var det = bestDet(frames, ev, width, height);
        var kind = det && det.cls === "barbell" ? "Barbell" : "Dumbbell";
        ev.equip = "Slot " + ev.slot + " \u00B7 " + kind;
        ev.conf = det && typeof det.conf === "number" ? Math.round(det.conf * 1000) / 1000 : null;
      }
      if (!video) continue;
      try {
        await seekTo(video, ev.t);
        var url = frameUrl(video);
        if (url && url.indexOf("data:image/") === 0) ev.evidence = url;
      } catch (err) {}
    }
  };
})();
