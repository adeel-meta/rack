/* ALL Rack — Operator Console frontend */
const $ = (s, r) => (r || document).querySelector(s);
const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
const API = "";
let token = localStorage.getItem("allrack_token") || "";
let currentPage = "dashboard";
let evalJobId = null, evalTimer = null, selectedEvent = null;

function headers() {
  return token ? { "Authorization": "Bearer " + token, "Content-Type": "application/json" } : { "Content-Type": "application/json" };
}
async function api(path, opts) {
  const res = await fetch(API + path, Object.assign({ headers: headers() }, opts || {}));
  if (res.status === 401) { logout(); throw new Error("Not authenticated"); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || ("HTTP " + res.status));
  return data;
}
function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function fmtT(t) { const m = Math.floor(t / 60), s = Math.round(t % 60); return m + ":" + String(s).padStart(2, "0"); }
function toast(msg) { const el = $("#toast"); el.textContent = msg; el.classList.remove("hidden"); setTimeout(() => el.classList.add("hidden"), 3200); }

/* ---------- theme ---------- */
function setTheme(t) { document.documentElement.setAttribute("data-theme", t); localStorage.setItem("allrack_theme", t); const b = $("#themeBtn"); if (b) b.textContent = t === "dark" ? "☀ Light" : "☾ Dark"; }
setTheme(localStorage.getItem("allrack_theme") || "light");

/* ---------- auth ---------- */
async function login(e) {
  e.preventDefault();
  const email = $("#loginEmail").value.trim(), pw = $("#loginPw").value;
  $("#loginError").textContent = "";
  try {
    const d = await api("/api/login", { method: "POST", body: JSON.stringify({ email, password: pw }) });
    token = d.token; localStorage.setItem("allrack_token", token);
    showApp();
  } catch (err) { $("#loginError").textContent = "Invalid credentials — check email / password."; }
}
function logout() { token = ""; localStorage.removeItem("allrack_token"); $("#app").classList.add("hidden"); $("#login").classList.remove("hidden"); }
function showApp() { $("#login").classList.add("hidden"); $("#app").classList.remove("hidden"); route(); }

/* ---------- router ---------- */
const PAGES = ["dashboard", "history", "events", "members", "settings", "roi", "evaluation", "led"];
function route() {
  const h = (location.hash || "#/dashboard").replace("#/", "");
  currentPage = PAGES.includes(h) ? h : "dashboard";
  $$(".nav button").forEach(b => b.classList.toggle("active", b.dataset.page === currentPage));
  $$(".page").forEach(p => p.classList.add("hidden"));
  const pg = $("#page-" + currentPage);
  if (pg) pg.classList.remove("hidden");
  if (currentPage === "led") { $("#ledWrap").classList.remove("hidden"); } else { $("#ledWrap").classList.add("hidden"); }
  loadPage(currentPage);
}
window.addEventListener("hashchange", route);

async function loadPage(p) {
  try {
    if (p === "dashboard") return renderDashboard();
    if (p === "history") return renderHistory();
    if (p === "events") return renderEvents();
    if (p === "members") return renderMembers();
    if (p === "settings") return renderSettings();
    if (p === "roi") return renderRoi();
    if (p === "led") return renderLed();
    if (p === "evaluation") return renderEvaluation();
  } catch (e) { console.error(e); }
}

/* ---------- Dashboard ---------- */
async function renderDashboard() {
  const d = await api("/api/dashboard");
  const s = d.sample, r = d.real;
  $("#dashKpis").innerHTML = [
    ["Total Events", s.kpis.total_events, "Yesterday"],
    ["Restorations", s.kpis.restorations, "<b>" + Math.round(s.kpis.restoration_rate * 100) + "%</b> of events"],
    ["Non-Compliance", s.kpis.non_compliance, "<b class='bad'>" + s.kpis.non_compliance + "</b> missing / late"],
    ["Inconclusive", s.kpis.inconclusive, "Needs review"],
  ].map(k => `<div class="card kpi-card"><div class="label">${k[0]} <span class="badge sample">SAMPLE</span></div><div class="value">${k[1]}</div><div class="sub">${k[2]}</div></div>`).join("");
  $("#dashZones").innerHTML = s.zones.map(z => `<div class="bar-row"><div class="bar-top"><span>${z.zone}</span><span>${Math.round(z.rate * 100)}%</span></div><div class="bar"><i style="width:${Math.round(z.rate * 100)}%"></i></div></div>`).join("") +
    `<div class="hint">Zone compliance — Figma sample. Real zone rates come from Evaluation runs.</div>`;
  $("#dashLedger").innerHTML = s.audit_ledger.map(row => `<tr><td class="mono">${row.id}</td><td>${esc(row.member)}</td><td>${esc(row.zone)}</td><td>${row.time}</td><td><span class="pill ${row.status === "Restored" ? "green" : row.status === "Missing" ? "red" : "amber"}">${row.status}</span></td><td><b>${row.points}</b></td></tr>`).join("");
  $("#dashPage").textContent = "Page " + s.pagination.page + " / " + s.pagination.pages + "  •  SAMPLE";
  const seg = r.segment_18_20_26min;
  $("#dashReal").innerHTML =
    `<div class="kv"><span>Integration check (2-min clip, all 4 classes)</span><span><b>${r.integration.mean_per_frame ? r.integration.mean_per_frame.dumbbell : "—"} dumbbells / frame</b> • ${r.integration.mean_per_frame ? r.integration.mean_per_frame.person : "—"} persons • ${r.integration.mean_per_frame ? r.integration.mean_per_frame.weight_plate : "—"} plates • ${r.integration.mean_per_frame ? r.integration.mean_per_frame.barbell : "—"} barbells</span></div>` +
    `<div class="kv"><span>Segment 18_ (20–26 min) — events detected</span><span><b>${seg.events_detected}</b> • ${seg.applied_plus1} × +1 • ${seg.inconclusive} inconclusive • ${seg.pending_takes} pending</span></div>` +
    `<div class="kv"><span>2-min clip — events</span><span><b>${r.clip_2min.events_detected}</b> (rack ${r.clip_2min.rack ? r.clip_2min.rack.min + "–" + r.clip_2min.rack.max : "—"}, quiet window)</span></div>` +
    `<div class="hint" style="margin-top:8px">${esc(seg.note)}</div>`;
}

/* ---------- History ---------- */
function donut(pct) {
  const r = 54, c = 2 * Math.PI * r, off = c * (1 - pct);
  return `<svg width="140" height="140" viewBox="0 0 140 140"><circle cx="70" cy="70" r="${r}" fill="none" stroke="var(--card-2)" stroke-width="14"/><circle cx="70" cy="70" r="${r}" fill="none" stroke="#10B981" stroke-width="14" stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${off}" transform="rotate(-90 70 70)"/><text x="70" y="66" text-anchor="middle" font-size="22" font-weight="800" fill="var(--text)">${Math.round(pct * 100)}%</text><text x="70" y="86" text-anchor="middle" font-size="11" fill="var(--text-2)">compliance</text></svg>`;
}
async function renderHistory() {
  const d = await api("/api/history");
  const s = d.sample;
  $("#histKpis").innerHTML = [
    ["Total Events", s.kpis.total_events], ["Restorations", s.kpis.restorations],
    ["Non-Compliance", s.kpis.non_compliance], ["Inconclusive", s.kpis.inconclusive],
  ].map(k => `<div class="card kpi-card"><div class="label">${k[0]} <span class="badge sample">SAMPLE</span></div><div class="value">${k[1]}</div></div>`).join("");
  const max = Math.max.apply(null, s.trend.map(t => t.events));
  $("#histTrend").innerHTML = `<div style="display:flex;align-items:flex-end;gap:14px;height:150px;padding-top:10px">` +
    s.trend.map(t => `<div style="flex:1;text-align:center"><div title="${t.events} events" style="height:${Math.round(t.events / max * 110)}px;background:var(--blue);border-radius:6px 6px 0 0"></div><div title="${t.restorations} restored" style="height:${Math.round(t.restorations / max * 110)}px;background:var(--teal);border-radius:6px 6px 0 0;margin-top:3px"></div><div class="small" style="margin-top:6px">${t.day}</div></div>`).join("") + `</div>` +
    `<div class="hint"><span style="color:var(--blue)">■</span> Events &nbsp; <span style="color:var(--teal)">■</span> Restorations — Oct 18–24 (sample)</div>`;
  $("#histLogs").innerHTML = s.daily_logs.map(l => `<tr><td>${l.date}</td><td>${l.events}</td><td>${l.restorations}</td><td>${l.non_compliance}</td><td>${l.inconclusive}</td><td><b>${Math.round(l.rate * 100)}%</b></td></tr>`).join("");
  $("#histDetail").innerHTML = `<div style="display:flex;gap:16px;align-items:center">${donut(s.detail.compliance)}<div><div style="font-weight:800;font-size:17px">${s.detail.date}</div><div class="hint">Compliance ${(s.detail.compliance * 100).toFixed(1)}% — Figma sample.</div><div class="hint">Real per-video rack activity is in the table below.</div></div></div>`;
  $("#histReal").innerHTML = (d.real.rack_scan_videos || []).map(v =>
    `<tr><td class="mono" style="max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(v.video)}</td><td>${v.duration_min} min</td><td>${v.rack_min}–${v.rack_max}</td><td><b>${v.rack_changes}</b></td></tr>`).join("");
}

/* ---------- Events ---------- */
let eventsCache = [];
async function renderEvents() {
  const d = await api("/api/events?limit=100");
  const r = d.real;
  eventsCache = r.events || [];
  $("#evSummary").innerHTML =
    `<span class="badge real">REAL</span> <b>${r.events_detected}</b> events detected in the segment • <b>${r.applied_plus1}</b> × +1 applied • <b>${r.applied_minus1}</b> × −1 • <b>${(r.inconclusive || []).length}</b> inconclusive • <b>${(r.pending_takes || []).length}</b> pending takes` +
    `<div class="hint" style="margin-top:6px">${esc(r.source)} — unfixed run: most events are rack-count flicker. Use the Evaluation page (hold 10s, clamp 32) for clean events.</div>`;
  renderEventRows(eventsCache);
  if (eventsCache.length) selectEvent(eventsCache[0]);
}
function renderEventRows(rows) {
  const f = ($("#evStatus").value || "").toUpperCase();
  const list = f ? rows.filter(e => (f === "APPLIED" ? true : e.type === f)) : rows;
  $("#evRows").innerHTML = list.map((e, i) => `<tr data-i="${rows.indexOf(e)}" style="cursor:pointer"><td class="mono">${fmtT(e.t)}</td><td><span class="pill ${e.type === "TAKE" ? "amber" : "green"}">${e.type}</span></td><td>${e.from} → ${e.to}</td><td>${e.track_id == null ? "—" : "Track " + Math.round(e.track_id)}</td><td>${(e.carrying || []).length ? (e.carrying || []).join(", ") : "—"}</td></tr>`).join("") ||
    `<tr><td colspan="5" class="hint">No events match this filter.</td></tr>`;
  $$("#evRows tr[data-i]").forEach(tr => tr.addEventListener("click", () => {
    $$("#evRows tr").forEach(x => x.classList.remove("sel")); tr.classList.add("sel");
    selectEvent(rows[+tr.dataset.i]);
  }));
}
function selectEvent(e) {
  selectedEvent = e;
  const applied = e.type === "RETURN";
  $("#evDetail").innerHTML =
    `<img src="/static/still.jpg" alt="CAM 04 video still — rack at t=30s">` +
    `<div class="big">${e.type === "TAKE" ? "Dumbbell taken" : "Dumbbell returned"} <span class="pill ${e.type === "TAKE" ? "amber" : "green"}">${e.type}</span></div>` +
    `<div class="kv"><span>Time</span><span><b>${fmtT(e.t)}</b> (${e.t}s)</span></div>` +
    `<div class="kv"><span>Rack count</span><span><b>${e.from} → ${e.to}</b></span></div>` +
    `<div class="kv"><span>Attributed track</span><span><b>${e.track_id == null ? "Unattributed — INCONCLUSIVE" : "Track " + Math.round(e.track_id)}</b></span></div>` +
    `<div class="kv"><span>Carrying (v3)</span><span>${(e.carrying || []).length ? (e.carrying || []).join(", ") : "—"}</span></div>` +
    `<div class="kv"><span>Points</span><span><b style="color:${applied ? "var(--teal)" : "var(--amber)"}">${applied ? "+1 Point Awarded" : "Take — scored on return"}</b></span></div>` +
    `<div class="hint" style="margin-top:8px">Still: CAM 04 annotated frame (t=30s), cam04cctv-v1 detections. Real event from seg-18 analysis.</div>` +
    `<button class="btn btn-primary mt" id="endorseBtn">Confirm &amp; Endorse</button>`;
  $("#endorseBtn").addEventListener("click", () => toast("Event endorsed ✓ (demo — recorded locally)"));
}

/* ---------- Members ---------- */
async function renderMembers() {
  const d = await api("/api/members");
  $("#memberList").innerHTML = (d.sample_members || []).map(m =>
    `<tr><td class="mono">${m.id}</td><td>${esc(m.name)}</td><td>${esc(m.tier)}</td><td>${esc(m.price)}</td><td><span class="pill ${m.status === "Active" ? "green" : "red"}">${m.status}</span></td></tr>`).join("");
  $("#memberReal").innerHTML = (d.real.track_scores || []).slice(0, 10).map(t =>
    `<tr><td>Track ${t.track}</td><td><b>${t.points > 0 ? "+" : ""}${t.points}</b></td></tr>`).join("") ||
    `<tr><td colspan="2" class="hint">No real track scores yet — run an Evaluation.</td></tr>`;
}
async function addMember(e) {
  e.preventDefault();
  const payload = { name: $("#mName").value.trim(), tier: $("#mTier").value, price: $("#mPrice").value.trim(), status: $("#mStatus").value };
  try {
    const d = await api("/api/members", { method: "POST", body: JSON.stringify(payload) });
    toast("Member added: " + d.member.id + " — " + d.member.name);
    $("#mName").value = ""; renderMembers();
  } catch (err) { toast("Could not add member: " + err.message); }
}

/* ---------- Settings ---------- */
async function renderSettings() {
  const s = await api("/api/settings");
  $("#setGrace").value = s.grace_seconds;
  $("#setBorrow").value = s.borrow_window_seconds;
  $("#setMode").value = s.scoring_mode;
  $("#setDigestTime").value = s.digest_time;
  $("#setDigestEmail").value = s.digest_email;
  $("#setPoints").textContent = "+" + s.points_return + " return / " + s.points_missing + " missing";
  $("#setNote").textContent = s.figma_note || "";
}
async function saveSettings(e) {
  e.preventDefault();
  const payload = {
    grace_seconds: +$("#setGrace").value, borrow_window_seconds: +$("#setBorrow").value,
    scoring_mode: $("#setMode").value, digest_time: $("#setDigestTime").value,
    digest_email: $("#setDigestEmail").value.trim(),
  };
  try { const s = await api("/api/settings", { method: "POST", body: JSON.stringify(payload) }); toast("Settings saved ✓ (grace " + s.grace_seconds + "s)"); renderSettings(); }
  catch (err) { toast("Could not save: " + err.message); }
}

/* ---------- ROI ---------- */
async function renderRoi() {
  const d = await api("/api/roi");
  const s = d.sample;
  $("#roiKpis").innerHTML = [
    ["Monthly Savings", "$" + s.kpis.monthly_savings], ["Hours Saved", s.kpis.hours_saved + " hrs"],
    ["Restorations", s.kpis.restorations], ["Compliance Rate", Math.round(s.kpis.compliance_rate * 100) + "%"],
  ].map(k => `<div class="card kpi-card"><div class="label">${k[0]} <span class="badge sample">SAMPLE</span></div><div class="value">${k[1]}</div></div>`).join("");
  const max = Math.max.apply(null, s.monthly.map(m => m.savings));
  $("#roiMonthly").innerHTML = s.monthly.map(m =>
    `<div class="bar-row"><div class="bar-top"><span>${m.month}</span><span>$${m.savings}</span></div><div class="bar"><i class="blue" style="width:${Math.round(m.savings / max * 100)}%"></i></div></div>`).join("");
  $("#roiSplit").innerHTML = s.station_split.map(x =>
    `<div class="bar-row"><div class="bar-top"><span>${x.station}</span><span>${Math.round(x.share * 100)}%</span></div><div class="bar"><i style="width:${Math.round(x.share * 100)}%"></i></div></div>`).join("");
  $("#roiAssump").textContent = s.assumptions.minutes_saved_per_event + " min saved per restoration • $" + s.assumptions.staff_cost_per_hour + "/hr staff cost";
}

/* ---------- LED ---------- */
async function renderLed() {
  const d = await api("/api/led");
  const medal = { gold: "🥇", silver: "🥈", bronze: "🥉" };
  $("#ledRows").innerHTML = d.sample_leaderboard.map(r =>
    `<div class="led-row ${r.rank === 1 ? "top1" : r.rank === 2 ? "top2" : r.rank === 3 ? "top3" : ""}"><div class="rank">${r.medal ? medal[r.medal] : r.rank}</div><div class="name">${esc(r.name)}</div><div class="pts">${r.points} PTS</div></div>`).join("");
  $("#ledReal").innerHTML = (d.real.track_scores_top10 || []).map(t =>
    `<div class="led-row"><div class="rank">#</div><div class="name">Track ${t.track} (CAM 04, real)</div><div class="pts">${t.points > 0 ? "+" : ""}${t.points} PTS</div></div>`).join("");
}

/* ---------- Evaluation ---------- */
let evalVideos = [];
async function renderEvaluation() {
  try {
    const v = await api("/api/videos");
    evalVideos = v.videos || [];
    $("#evalSource").innerHTML = `<option value="">— pick an existing video —</option>` +
      evalVideos.map(x => `<option value="${esc(x.path)}">${esc(x.name)} — ${(x.size_mb / 1000).toFixed(2)} GB${x.duration_s ? " • " + Math.round(x.duration_s / 60) + " min" : ""}</option>`).join("");
  } catch (e) { $("#evalSource").innerHTML = `<option value="">Could not list videos</option>`; }
  refreshJobList();
}
async function refreshJobList() {
  try {
    const d = await api("/api/evaluate");
    $("#jobList").innerHTML = (d.jobs || []).map(j =>
      `<div class="job ${j.id === evalJobId ? "active" : ""}" data-job="${j.id}"><div class="row"><b>${esc(j.source || j.id)}</b><span class="pill ${j.status === "done" ? "green" : j.status === "running" ? "blue" : j.status === "interrupted" ? "amber" : "red"}">${j.status.toUpperCase()}</span></div><div class="small">${j.params ? j.params.start_min + "–" + j.params.end_min + " min" : ""} • ${j.created_at || ""} • ${j.sampled_frames || 0} frames</div></div>`).join("") ||
      `<div class="hint">No evaluation jobs yet.</div>`;
    $$("#jobList .job").forEach(el => el.addEventListener("click", () => { evalJobId = el.dataset.job; pollJob(true); refreshJobList(); }));
  } catch (e) { /* ignore */ }
}
async function submitEval(e) {
  e.preventDefault();
  const fd = new FormData();
  const f = $("#evalFile").files[0];
  if (f) fd.append("file", f);
  else if ($("#evalSource").value) fd.append("source", $("#evalSource").value);
  else { toast("Pick an existing video or upload one."); return; }
  fd.append("start_min", $("#evalStart").value);
  fd.append("end_min", $("#evalEnd").value);
  fd.append("hold_seconds", $("#evalHold").value);
  fd.append("rack_full", $("#evalRackFull").value);
  fd.append("grace_seconds", $("#evalGrace").value);
  fd.append("calib_seconds", $("#evalCalib").value);
  $("#evalRunBtn").disabled = true; $("#evalRunBtn").textContent = "Starting…";
  try {
    const res = await fetch("/api/evaluate", { method: "POST", headers: token ? { "Authorization": "Bearer " + token } : {}, body: fd });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail || ("HTTP " + res.status));
    evalJobId = d.job_id; toast("Evaluation started — job " + d.job_id);
    refreshJobList(); pollJob(true);
  } catch (err) { toast("Could not start: " + err.message); }
  finally { $("#evalRunBtn").disabled = false; $("#evalRunBtn").textContent = "▶ Run Evaluation"; }
}
async function pollJob(once) {
  if (!evalJobId) return;
  try {
    const j = await api("/api/evaluate/" + evalJobId);
    const r = j.result;
    const total = j.params ? Math.round((j.params.end_min - j.params.start_min) * 60 * (28.58 / (j.params.process_every || 12))) : 0;
    const pct = total ? Math.min(100, Math.round((j.per_frame_rows || j.sampled_frames || 0) / total * 100)) : 0;
    $("#evalStatus").innerHTML =
      `<span class="pill ${j.status === "done" ? "green" : j.status === "running" ? "blue" : j.status === "interrupted" ? "amber" : "red"}">${j.status.toUpperCase()}</span> ` +
      `<b>${esc(j.source || "")}</b> • ${j.params ? j.params.start_min + "–" + j.params.end_min + " min" : ""} • hold ${j.params ? j.params.hold_seconds : ""}s • ${j.params && j.params.n_slots ? "slots " + j.params.n_slots : "rack-full " + (j.params ? j.params.rack_full : "")} • grace ${j.params ? j.params.grace_seconds : ""}s` +
      (j.last_rack ? ` • last ${j.last_rack}` : "");
    $("#evalProgress").style.width = (j.status === "done" ? 100 : pct) + "%";
    $("#evalProgressText").textContent = j.status === "running"
      ? `${j.per_frame_rows || j.sampled_frames || 0} frames processed${j.last_progress ? " • " + j.last_progress : ""}`
      : j.status === "done" ? "Complete ✓" : j.status === "interrupted" ? "Interrupted by a VM restart — partial per-frame data saved; re-run to complete." : j.status;
    if (r) renderEvalResult(r, j);
    else if (j.status === "interrupted" || j.status === "failed") {
      $("#evalResult").innerHTML = `<div class="note red">Job ${j.status}. Partial per-frame rows saved: <b>${j.per_frame_rows || 0}</b>. The rack timeline below is from the partial data.</div>` + `<div id="evalChart"></div>`;
      drawTimeline(evalJobId);
    }
    if (j.status === "running" && !once) { /* keep polling */ }
    else if (j.status === "running") { clearInterval(evalTimer); evalTimer = setInterval(() => pollJob(false), 8000); }
    else { clearInterval(evalTimer); refreshJobList(); }
  } catch (e) { console.error(e); }
}
function renderEvalResult(r, j) {
  const applied = r.applied_scoring_events || [];
  const plus = applied.filter(a => a.delta > 0).length, minus = applied.filter(a => a.delta < 0).length;
  $("#evalResult").innerHTML =
    `<div class="grid kpi"><div class="card kpi-card"><div class="label">Events detected</div><div class="value">${r.events_detected}</div><div class="sub">TAKE / RETURN (sustained)</div></div>` +
    `<div class="card kpi-card"><div class="label">+1 Returns</div><div class="value" style="color:var(--teal)">${plus}</div><div class="sub">within ${r.flicker_filter ? r.flicker_filter.grace_seconds : 300}s grace</div></div>` +
    `<div class="card kpi-card"><div class="label">−1 Missing</div><div class="value" style="color:var(--red)">${minus}</div><div class="sub">not re-racked in grace</div></div>` +
    `<div class="card kpi-card"><div class="label">Pending / Inconclusive</div><div class="value">${(r.pending_takes || []).length} / ${(r.inconclusive || []).length}</div><div class="sub">open takes / unattributed</div></div></div>` +
    `<div class="card mt"><h3>Events <span class="badge real">REAL</span></h3><div style="overflow-x:auto"><table><thead><tr><th>Time</th><th>Type</th><th>Slot</th><th>Rack</th><th>Track</th><th>Carrying</th></tr></thead><tbody>` +
    (r.events || []).map(e => `<tr><td class="mono">${fmtT(e.t)}</td><td><span class="pill ${e.type === "TAKE" ? "amber" : "green"}">${e.type}</span></td><td>${e.slot == null ? "—" : "Slot " + e.slot}</td><td>${e.from} → ${e.to}</td><td>${e.track_id == null ? "—" : "Track " + Math.round(e.track_id)}</td><td>${(e.carrying || []).join(", ") || "—"}</td></tr>`).join("") + `</tbody></table></div></div>` +
    `<div class="grid two mt"><div class="card"><h3>Applied scores</h3>` +
    (applied.length ? applied.map(a => `<div class="kv"><span>Take #${a.take_id} → Track ${Math.round(a.track_id)}</span><span><b style="color:${a.delta > 0 ? "var(--teal)" : "var(--red)"}">${a.delta > 0 ? "+1" : "−1"}</b> (${fmtT(a.take_t || a.t)}${a.return_t ? " → " + fmtT(a.return_t) : ""})</span></div>`).join("") : `<div class="hint">No scores applied in this segment.</div>`) + `</div>` +
    `<div class="card"><h3>Pending takes &amp; inconclusive</h3>` +
    ((r.pending_takes || []).map(p => `<div class="kv"><span>Take #${p.take_id} at ${fmtT(p.t)}</span><span>Track ${p.track_id == null ? "—" : Math.round(p.track_id)} — PENDING</span></div>`).join("") || "") +
    ((r.inconclusive || []).map(i => `<div class="kv"><span>${i.type} at ${fmtT(i.t)}</span><span>${i.reason || ""}</span></div>`).join("") || "") +
    ((!r.pending_takes?.length && !r.inconclusive?.length) ? `<div class="hint">None.</div>` : "") + `</div></div>` +
    `<div class="card mt"><h3>Slot occupancy timeline <span class="badge real">REAL</span></h3><div id="evalChart" class="chart-wrap"></div><div class="hint">Occupied slots out of ${r.slot_occupancy ? r.slot_occupancy.max : (j.params && j.params.n_slots ? j.params.n_slots : 32)} (per-slot, calibrated from a full-rack frame). A drop = TAKE, a rise = RETURN.</div></div>`;
  drawTimeline(evalJobId);
}
async function drawTimeline(jobId) {
  try {
    const res = await fetch("/api/evaluate/" + jobId + "/per_frame", { headers: token ? { "Authorization": "Bearer " + token } : {} });
    if (!res.ok) return;
    const text = await res.text();
    const lines = text.trim().split("\n");
    const header = lines[0].split(",");
    // Per-slot CSV: t,occupied_slots,persons,carrying -> column 1.
    // Old total-count CSV: t,rack,rack_smooth,persons,carrying -> column 2.
    const col = header.indexOf("occupied_slots") >= 0 ? header.indexOf("occupied_slots")
      : (header.indexOf("rack_smooth") >= 0 ? header.indexOf("rack_smooth") : 1);
    const isSlots = header.indexOf("occupied_slots") >= 0;
    const pts = lines.slice(1).map(l => { const c = l.split(","); return { t: +c[0], rack: +c[col] }; }).filter(p => !isNaN(p.t));
    if (!pts.length) return;
    const step = Math.max(1, Math.floor(pts.length / 220));
    const dp = pts.filter((_, i) => i % step === 0);
    const W = 720, H = 150, pad = 8;
    const t0 = dp[0].t, t1 = dp[dp.length - 1].t;
    const rmin = Math.min.apply(null, dp.map(p => p.rack)) - 1, rmax = Math.max.apply(null, dp.map(p => p.rack)) + 1;
    const X = t => pad + (t - t0) / Math.max(1, t1 - t0) * (W - pad * 2);
    const Y = r => pad + (1 - (r - rmin) / Math.max(1, rmax - rmin)) * (H - pad * 2);
    const path = dp.map((p, i) => (i ? "L" : "M") + X(p.t).toFixed(1) + "," + Y(p.rack).toFixed(1)).join(" ");
    const el = $("#evalChart");
    if (el) el.innerHTML = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="max-width:100%"><path d="${path}" fill="none" stroke="#2563EB" stroke-width="2"/><text x="${pad}" y="${H - 2}" font-size="11" fill="var(--text-2)">${fmtT(t0)}</text><text x="${W - pad}" y="${H - 2}" font-size="11" text-anchor="end" fill="var(--text-2)">${fmtT(t1)}</text><text x="${pad}" y="14" font-size="11" fill="var(--text-2)">${isSlots ? "slots" : "rack"} ${rmax}</text><text x="${pad}" y="${H - 18}" font-size="11" fill="var(--text-2)">${isSlots ? "slots" : "rack"} ${rmin}</text></svg><div class="small">${pts.length} sampled frames • ${isSlots ? "slots" : "rack"} ${rmin + 1}–${rmax - 1}</div>`;
  } catch (e) { /* ignore */ }
}

/* ---------- boot ---------- */
document.addEventListener("DOMContentLoaded", () => {
  $("#loginForm").addEventListener("submit", login);
  $("#logoutBtn").addEventListener("click", logout);
  $("#themeBtn").addEventListener("click", () => setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark"));
  $("#addMemberBtn").addEventListener("click", () => { location.hash = "#/members"; });
  $("#memberForm").addEventListener("submit", addMember);
  $("#settingsForm").addEventListener("submit", saveSettings);
  $("#evalForm").addEventListener("submit", submitEval);
  $("#evStatus").addEventListener("change", () => renderEventRows(eventsCache));
  $("#refreshJobs").addEventListener("click", refreshJobList);
  if (token) { showApp(); } else { $("#login").classList.remove("hidden"); }
});
