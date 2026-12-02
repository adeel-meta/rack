/**
 * Calibration control for the Live Lab test video.
 * Rack polygon, mirror polygon, and rail endpoints, stored in native 2560x1440.
 */
(function () {
  var NW = 2560, NH = 1440;
  var DEFAULTS = {
    rack: [[1870, 380], [2100, 370], [1950, 1440], [1570, 1440]],
    mirror: [[0, 252], [397, 252], [397, 662], [0, 662]],
    railNear: [1740, 1420],
    railFar: [2040, 490]
  };

  var state = null;
  var undo = null;
  var savedSnap = "";
  var active = "rack";
  var selected = null;
  var drag = null;
  var frame = null;
  var root = null;

  function clone(v) { return JSON.parse(JSON.stringify(v)); }
  function snap() { return JSON.stringify({ rack: state.rack, mirror: state.mirror, railNear: state.railNear, railFar: state.railFar }); }
  function remember() { undo = clone(state); }

  function toast(msg) {
    window.dispatchEvent(new CustomEvent("allrack-toast", { detail: msg }));
  }

  function inFrame(p) {
    return p && p[0] >= 0 && p[0] <= NW && p[1] >= 0 && p[1] <= NH;
  }

  function inside(x, y, poly) {
    var hit = false;
    for (var i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      var a = poly[i], b = poly[j];
      if ((a[1] > y) !== (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / ((b[1] - a[1]) || 1e-9) + a[0]) hit = !hit;
    }
    return hit;
  }

  function segsCross(a, b, c, d) {
    function side(p, q, r) { return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]); }
    return side(a, b, c) * side(a, b, d) < 0 && side(c, d, a) * side(c, d, b) < 0;
  }

  function overlaps(a, b) {
    if (a.length < 3 || b.length < 3) return false;
    for (var i = 0; i < a.length; i++) if (inside(a[i][0], a[i][1], b)) return true;
    for (var k = 0; k < b.length; k++) if (inside(b[k][0], b[k][1], a)) return true;
    for (var i2 = 0; i2 < a.length; i2++) {
      var a2 = a[(i2 + 1) % a.length];
      for (var j2 = 0; j2 < b.length; j2++) {
        if (segsCross(a[i2], a2, b[j2], b[(j2 + 1) % b.length])) return true;
      }
    }
    return false;
  }

  function videoEl() {
    return document.querySelector(".live-stage video");
  }

  function grabFrame(video, t) {
    return new Promise(function (resolve, reject) {
      var v = document.createElement("video");
      v.muted = true;
      v.playsInline = true;
      v.preload = "auto";
      v.src = video.currentSrc || video.src;
      v.onloadeddata = function () {
        var target = Math.min(Math.max(0, t), Math.max(0, (v.duration || t) - 0.04));
        var draw = function () {
          var c = document.createElement("canvas");
          c.width = v.videoWidth;
          c.height = v.videoHeight;
          c.getContext("2d").drawImage(v, 0, 0);
          frame = { canvas: c, w: c.width, h: c.height, t: target };
          resolve(frame);
        };
        if (Math.abs(v.currentTime - target) < 0.05) draw();
        else {
          v.addEventListener("seeked", draw, { once: true });
          v.currentTime = target;
        }
      };
      v.onerror = function () { reject(new Error("Could not read the test video frame")); };
    });
  }

  function layout() {
    var canvas = root.querySelector("canvas");
    var rect = canvas.getBoundingClientRect();
    var vw = frame ? frame.w : NW;
    var vh = frame ? frame.h : NH;
    var scale = Math.min(canvas.width / vw, canvas.height / vh);
    var dw = vw * scale, dh = vh * scale;
    var ox = (canvas.width - dw) / 2, oy = (canvas.height - dh) / 2;
    return { scale: scale, ox: ox, oy: oy, dw: dw, dh: dh, vw: vw, vh: vh, rect: rect };
  }

  function toNative(ev) {
    var L = layout();
    var canvas = root.querySelector("canvas");
    var r = canvas.getBoundingClientRect();
    var x = (ev.clientX - r.left) * (canvas.width / r.width);
    var y = (ev.clientY - r.top) * (canvas.height / r.height);
    var px = (x - L.ox) / L.scale;
    var py = (y - L.oy) / L.scale;
    if (px < 0 || py < 0 || px > L.vw || py > L.vh) return null;
    return [Math.round(px / L.vw * NW), Math.round(py / L.vh * NH)];
  }

  function toCanvas(p, L) {
    var px = p[0] / NW * L.vw;
    var py = p[1] / NH * L.vh;
    return [L.ox + px * L.scale, L.oy + py * L.scale];
  }

  function hitPoint(native) {
    var L = layout();
    var shapes = [["rack", state.rack], ["mirror", state.mirror], ["railNear", [state.railNear]], ["railFar", [state.railFar]]];
    var best = null, bestD = 14;
    for (var s = 0; s < shapes.length; s++) {
      var pts = shapes[s][1];
      for (var i = 0; i < pts.length; i++) {
        var c = toCanvas(pts[i], L);
        var n = toCanvas(native, L);
        var d = Math.hypot(c[0] - n[0], c[1] - n[1]);
        if (d < bestD) { bestD = d; best = { shape: shapes[s][0], index: i }; }
      }
    }
    return best;
  }

  function draw() {
    if (!root) return;
    var canvas = root.querySelector("canvas");
    var ctx = canvas.getContext("2d");
    var L = layout();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#070b14";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (frame) ctx.drawImage(frame.canvas, L.ox, L.oy, L.dw, L.dh);
    else {
      ctx.fillStyle = "#9aa6c0";
      ctx.font = "16px sans-serif";
      ctx.fillText("Load the test video, then grab a frame.", 24, 40);
    }
    function poly(pts, stroke, fill) {
      if (!pts.length) return;
      ctx.beginPath();
      pts.forEach(function (p, i) {
        var c = toCanvas(p, L);
        if (i === 0) ctx.moveTo(c[0], c[1]); else ctx.lineTo(c[0], c[1]);
      });
      if (pts.length > 2) ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2;
      ctx.stroke();
      pts.forEach(function (p, i) {
        var c = toCanvas(p, L);
        var on = selected && ((selected.shape === "rack" && stroke === "#f5a300") || (selected.shape === "mirror" && stroke === "#3ec6ff")) && selected.index === i;
        ctx.beginPath();
        ctx.arc(c[0], c[1], on ? 7 : 5, 0, Math.PI * 2);
        ctx.fillStyle = on ? "#fff" : stroke;
        ctx.fill();
        ctx.strokeStyle = "#041018";
        ctx.stroke();
        ctx.fillStyle = "#fff";
        ctx.font = "12px sans-serif";
        ctx.fillText(String(i + 1) + " " + p[0] + "," + p[1], c[0] + 8, c[1] - 8);
      });
    }
    poly(state.mirror, "#3ec6ff", "rgba(62,198,255,0.18)");
    poly(state.rack, "#f5a300", "rgba(245,163,0,0.16)");
    var a = toCanvas(state.railNear, L), b = toCanvas(state.railFar, L);
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.strokeStyle = "#7CFF6B";
    ctx.lineWidth = 2;
    ctx.stroke();
    [["near", state.railNear, a], ["far", state.railFar, b]].forEach(function (item) {
      ctx.beginPath();
      ctx.arc(item[2][0], item[2][1], 6, 0, Math.PI * 2);
      ctx.fillStyle = "#7CFF6B";
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "12px sans-serif";
      ctx.fillText(item[0] + " " + item[1][0] + "," + item[1][1], item[2][0] + 8, item[2][1] + 16);
    });
    paintList();
    var status = root.querySelector(".cal-status");
    if (status) status.textContent = snap() === savedSnap ? "Saved" : "Unsaved changes";
  }

  function paintList() {
    var list = root.querySelector(".cal-list");
    if (!list) return;
    list.innerHTML = "";
    function row(shape, index, p, label) {
      var li = document.createElement("div");
      li.style.cssText = "display:grid;grid-template-columns:72px 1fr 1fr auto auto;gap:6px;align-items:center;font-size:12px;";
      var name = document.createElement("b");
      name.textContent = label;
      var x = document.createElement("input");
      var y = document.createElement("input");
      x.type = y.type = "number";
      x.value = p[0];
      y.value = p[1];
      x.style.width = y.style.width = "100%";
      var apply = document.createElement("button");
      apply.textContent = "Apply";
      apply.className = "btn sm ghost";
      apply.onclick = function () {
        var nx = Number(x.value), ny = Number(y.value);
        if (!inFrame([nx, ny])) { toast("Point must be inside 0–2560 x and 0–1440 y."); return; }
        remember();
        if (shape === "railNear") state.railNear = [nx, ny];
        else if (shape === "railFar") state.railFar = [nx, ny];
        else state[shape][index] = [nx, ny];
        draw();
      };
      var del = document.createElement("button");
      del.textContent = "Delete";
      del.className = "btn sm ghost";
      del.disabled = shape === "railNear" || shape === "railFar";
      del.onclick = function () {
        remember();
        state[shape].splice(index, 1);
        selected = null;
        draw();
      };
      li.appendChild(name); li.appendChild(x); li.appendChild(y); li.appendChild(apply); li.appendChild(del);
      list.appendChild(li);
    }
    state.rack.forEach(function (p, i) { row("rack", i, p, "Rack " + (i + 1)); });
    state.mirror.forEach(function (p, i) { row("mirror", i, p, "Mirror " + (i + 1)); });
    row("railNear", 0, state.railNear, "Rail near");
    row("railFar", 0, state.railFar, "Rail far");
  }

  async function loadSaved() {
    var res = await fetch("/api/calibration");
    var data = await res.json();
    state = {
      rack: clone(data.rack || DEFAULTS.rack),
      mirror: clone(data.mirror || DEFAULTS.mirror),
      railNear: clone(data.railNear || DEFAULTS.railNear),
      railFar: clone(data.railFar || DEFAULTS.railFar)
    };
    savedSnap = snap();
    undo = null;
  }

  function build() {
    root = document.createElement("div");
    root.className = "allrack-cal";
    root.style.cssText = "position:fixed;inset:0;z-index:80;background:rgba(5,8,16,0.72);display:grid;place-items:center;padding:18px;";
    var panel = document.createElement("div");
    panel.style.cssText = "width:min(1200px,100%);height:min(860px,100%);background:var(--card,#121826);color:var(--ink,#e8eefc);border-radius:14px;display:grid;grid-template-columns:1fr 340px;overflow:hidden;border:1px solid var(--line,#2a3550);";
    var stage = document.createElement("div");
    stage.style.cssText = "display:flex;flex-direction:column;min-width:0;";
    var bar = document.createElement("div");
    bar.style.cssText = "display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:10px 12px;";
    function modeBtn(id, label) {
      var b = document.createElement("button");
      b.className = "btn sm" + (active === id ? "" : " ghost");
      b.textContent = label;
      b.dataset.mode = id;
      b.onclick = function () { active = id; selected = null; syncModes(); };
      return b;
    }
    bar.appendChild(modeBtn("rack", "Rack zone"));
    bar.appendChild(modeBtn("mirror", "Mirror"));
    bar.appendChild(modeBtn("rail", "Rail ends"));
    var time = document.createElement("input");
    time.type = "number";
    time.min = "0";
    time.step = "0.1";
    time.value = "0";
    time.style.width = "80px";
    time.title = "Timestamp in the test video";
    var grab = document.createElement("button");
    grab.className = "btn sm";
    grab.textContent = "Grab frame";
    grab.onclick = async function () {
      var v = videoEl();
      if (!v || !v.currentSrc) { toast("Load the test video first."); return; }
      try { await grabFrame(v, Number(time.value) || 0); draw(); }
      catch (e) { toast(e.message || "Could not grab the frame"); }
    };
    var file = document.createElement("input");
    file.type = "file";
    file.accept = "image/*,video/*";
    file.style.maxWidth = "180px";
    file.onchange = function () {
      var f = file.files && file.files[0];
      if (!f) return;
      if (f.type.indexOf("image/") === 0) {
        var img = new Image();
        img.onload = function () {
          var c = document.createElement("canvas");
          c.width = img.naturalWidth; c.height = img.naturalHeight;
          c.getContext("2d").drawImage(img, 0, 0);
          frame = { canvas: c, w: c.width, h: c.height, t: 0 };
          draw();
        };
        img.src = URL.createObjectURL(f);
      } else {
        var v = document.createElement("video");
        v.muted = true; v.preload = "auto"; v.src = URL.createObjectURL(f);
        v.onloadeddata = function () { time.max = String(v.duration || 0); grabFrame(v, Number(time.value) || 0).then(draw); };
      }
    };
    bar.appendChild(time);
    bar.appendChild(grab);
    bar.appendChild(file);
    var canvas = document.createElement("canvas");
    canvas.width = 900; canvas.height = 620;
    canvas.style.cssText = "width:100%;height:100%;background:#070b14;cursor:crosshair;";
    canvas.onpointerdown = function (ev) {
      var native = toNative(ev);
      if (!native) return;
      var hit = hitPoint(native);
      if (hit) {
        selected = hit;
        if (hit.shape === "railNear" || hit.shape === "railFar") active = "rail";
        else active = hit.shape;
        syncModes();
        drag = { shape: hit.shape, index: hit.index, moved: false };
        remember();
        canvas.setPointerCapture(ev.pointerId);
        draw();
        return;
      }
      if (active === "rail") {
        toast("Click a rail endpoint (near or far) to move it, or type its coordinates.");
        return;
      }
      remember();
      state[active].push(native);
      selected = { shape: active, index: state[active].length - 1 };
      draw();
    };
    canvas.onpointermove = function (ev) {
      if (!drag) return;
      var native = toNative(ev);
      if (!native) return;
      drag.moved = true;
      if (drag.shape === "railNear") state.railNear = native;
      else if (drag.shape === "railFar") state.railFar = native;
      else state[drag.shape][drag.index] = native;
      draw();
    };
    canvas.onpointerup = function () { drag = null; };
    stage.appendChild(bar);
    stage.appendChild(canvas);
    var side = document.createElement("div");
    side.style.cssText = "display:flex;flex-direction:column;gap:8px;padding:12px;overflow:auto;border-left:1px solid var(--line,#2a3550);";
    var title = document.createElement("b");
    title.textContent = "Calibration";
    var help = document.createElement("p");
    help.style.cssText = "margin:0;font-size:12px;color:var(--muted,#9aa6c0);line-height:1.45;";
    help.textContent = "Click the test-video frame to add a point to the selected polygon. Coordinates are native 2560×1440. Drag a point or type X/Y and Apply.";
    var status = document.createElement("div");
    status.className = "cal-status";
    status.style.fontWeight = "700";
    var list = document.createElement("div");
    list.className = "cal-list";
    list.style.cssText = "display:flex;flex-direction:column;gap:6px;";
    function action(label, fn, ghost) {
      var b = document.createElement("button");
      b.className = "btn sm" + (ghost ? " ghost" : "");
      b.textContent = label;
      b.onclick = fn;
      return b;
    }
    var actions = document.createElement("div");
    actions.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;margin-top:auto;";
    actions.appendChild(action("Undo", function () {
      if (!undo) { toast("Nothing to undo."); return; }
      state = undo; undo = null; selected = null; draw();
    }, true));
    actions.appendChild(action("Delete polygon", function () {
      if (active === "rail") { toast("Select Rack zone or Mirror to delete a polygon."); return; }
      if (!window.confirm("Delete the whole " + active + " polygon?")) return;
      remember();
      state[active] = [];
      selected = null;
      draw();
    }, true));
    actions.appendChild(action("Clear points", function () {
      if (!window.confirm("Clear every rack and mirror point?")) return;
      remember();
      state.rack = []; state.mirror = []; selected = null; draw();
    }, true));
    actions.appendChild(action("Reset to defaults", function () {
      if (!window.confirm("Restore the hardcoded rack, mirror, and rail?")) return;
      remember();
      state = clone(DEFAULTS); selected = null; draw();
    }, true));
    actions.appendChild(action("Save", save, false));
    actions.appendChild(action("Close", function () { root.remove(); root = null; }, true));
    side.appendChild(title);
    side.appendChild(help);
    side.appendChild(status);
    side.appendChild(list);
    side.appendChild(actions);
    panel.appendChild(stage);
    panel.appendChild(side);
    root.appendChild(panel);
    document.body.appendChild(root);
    function syncModes() {
      bar.querySelectorAll("button[data-mode]").forEach(function (b) {
        b.className = "btn sm" + (b.dataset.mode === active ? "" : " ghost");
      });
    }
    root.syncModes = syncModes;
  }

  async function save() {
    if (state.rack.length < 3 || state.mirror.length < 3) {
      toast("Rack and mirror each need at least 3 points before saving.");
      return;
    }
    var all = state.rack.concat(state.mirror, [state.railNear, state.railFar]);
    if (!all.every(inFrame)) { toast("A point is outside 0–2560 x 0–1440 y."); return; }
    var lines = ["Save this calibration?", "", "Rack:"].concat(state.rack.map(function (p, i) { return "  " + (i + 1) + "  " + p[0] + ", " + p[1]; }));
    lines.push("", "Mirror:");
    state.mirror.forEach(function (p, i) { lines.push("  " + (i + 1) + "  " + p[0] + ", " + p[1]); });
    lines.push("", "Rail near: " + state.railNear.join(", "), "Rail far: " + state.railFar.join(", "));
    if (overlaps(state.rack, state.mirror)) lines.push("", "Warning: the rack and mirror polygons overlap.");
    if (!window.confirm(lines.join("\n"))) return;
    var res = await fetch("/api/calibration", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(state)
    });
    var data = await res.json();
    if (!res.ok) { toast(data.error || "Save failed"); return; }
    savedSnap = snap();
    draw();
    window.__allrackCal = data.calibration;
    toast("Saved " + data.path + (data.backup ? " (backup " + data.backup + ")" : "") + ". Reloading so the Live Lab uses the new polygons...");
    // The Lab reads the calibration once at page load (calibration-boot.js)
    // and caches it in React state, so a save alone never reached the Lab
    // — that is why a saved calibration looked like it "did not save".
    // Reload so the new polygons are actually used on the next run.
    setTimeout(function () { location.reload(); }, 1500);
  }

  window.__allrackOpenCalibration = async function () {
    if (root) { root.remove(); root = null; }
    await loadSaved();
    build();
    var v = videoEl();
    if (v && v.currentSrc && v.videoWidth) {
      var time = root.querySelector('input[type="number"]');
      if (time) time.value = String(Math.round((v.currentTime || 0) * 10) / 10);
      try { await grabFrame(v, v.currentTime || 0); } catch (_) {}
    }
    draw();
  };
})();
