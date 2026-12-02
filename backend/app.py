"""ALL Rack — Operator Console backend (FastAPI).

One deployable unit: serves the API + the static frontend.
- Real data is loaded from the analysis outputs in outputs/ where it exists.
- Figma design numbers are served as SAMPLE data, clearly flagged, where no
  real data exists yet.
- Scoring rule (user rule 2026-11-30): +1 to whoever re-racks the dumbbell
  (no time limit), -1 to the taker if not re-racked within 300 s grace.
  GRACE_SECONDS = 300 (identity/scoring.py). The Figma design
  shows +5 / 180s as sample labels only; the backend uses the user's rule.
- /api/evaluate calibrates the 32 rail slots from a full-rack frame
  (scripts/calibrate_slots.py), then runs scripts/analyze_slots.py
  (per-slot occupancy) as a detached subprocess and tracks it by job-id,
  so a VM restart does not lose the request record. Total-count
  (scripts/analyze_segment.py) is kept only as a diagnostic.
"""
import csv
import json
import os
import secrets
import subprocess
import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent.parent  # ~/workspace/all-rack
BACKEND = Path(__file__).resolve().parent
STATIC = BACKEND / "static"
SETTINGS_PATH = BACKEND / "settings.json"
JOBS_DIR = BASE / "outputs" / "eval-jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# --- Demo login (Figma sample credentials, demo only) -----------------------
# These are the sample credentials shown in the Figma design for the demo
# console. They are NOT real production credentials.
DEMO_EMAIL = "admin@apexfitness.com"
DEMO_PASSWORD = "ApexFleet2025!"
TOKENS: dict[str, float] = {}  # token -> issued epoch

# --- Settings (user-confirmed rule; Figma showed 180s / +5 as sample) ------
DEFAULT_SETTINGS = {
    "grace_seconds": 300,
    "borrow_window_seconds": 300,
    "scoring_mode": "Incentive-Only",
    "points_return": 1,
    "points_missing": -1,
    "digest_time": "06:00",
    "digest_email": "ops@apexfitness.com",
    "figma_note": "Figma design showed grace 180s and +5 pts/restoration as "
                  "sample labels. Live rule is +1/-1 with 300s grace.",
}


def load_settings() -> dict:
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text())
            merged = {**DEFAULT_SETTINGS, **data}
            return merged
        except Exception:
            pass
    return dict(DEFAULT_SETTINGS)


def save_settings(patch: dict) -> dict:
    cur = load_settings()
    cur.update({k: v for k, v in patch.items() if k in DEFAULT_SETTINGS})
    SETTINGS_PATH.write_text(json.dumps(cur, indent=2))
    return cur


# --- Real data loaders ------------------------------------------------------
def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def load_real() -> dict:
    """Load every real analysis output that exists on disk."""
    seg18 = _read_json(BASE / "outputs" / "scoring-events" /
                       "seg_18_CAM 04(19_20-26min" / "events.json")
    clip2 = _read_json(BASE / "outputs" / "scoring-events" / "events.json")
    integ = _read_json(BASE / "outputs" / "cam04-integration-v1" / "summary.json")
    rackscan = _read_json(BASE / "outputs" / "scoring-events" /
                          "rack_scan_all_videos.json")
    fixed_partial = None
    pf = (BASE / "outputs" / "scoring-events" /
          "seg_18_CAM04_23-24min_FIXED" / "per_frame.csv")
    if pf.exists():
        try:
            rows = list(csv.DictReader(open(pf)))
            fixed_partial = {"rows": len(rows),
                             "last": rows[-1] if rows else None,
                             "note": "partial — run was killed by a VM restart"}
        except Exception:
            fixed_partial = None
    return {
        "seg18": seg18,
        "clip2min": clip2,
        "integration": integ,
        "rackscan": rackscan,
        "fixed_partial": fixed_partial,
    }


REAL = load_real()

# --- Figma sample data (clearly flagged) ------------------------------------
SAMPLE_DASHBOARD = {
    "title": "Yesterday's Compliance Report",
    "kpis": {"total_events": 184, "restorations": 142, "restoration_rate": 0.77,
             "non_compliance": 29, "inconclusive": 13},
    "zones": [
        {"zone": "Dumbbell Rack", "rate": 0.92},
        {"zone": "Secondary Dumbbells", "rate": 0.88},
        {"zone": "Leg Press", "rate": 0.95},
    ],
    "audit_ledger": [
        {"id": "EVT-9041", "member": "Alex Morgan", "zone": "Dumbbell Rack",
         "time": "18:42", "status": "Restored", "points": "+1"},
        {"id": "EVT-9040", "member": "Jordan Kim", "zone": "Leg Press",
         "time": "18:31", "status": "Restored", "points": "+1"},
        {"id": "EVT-9039", "member": "Taylor Brooks", "zone": "Dumbbell Rack",
         "time": "18:12", "status": "Missing", "points": "-1"},
        {"id": "EVT-9038", "member": "Sam Rivera", "zone": "Secondary Dumbbells",
         "time": "17:58", "status": "Restored", "points": "+1"},
        {"id": "EVT-9037", "member": "Alex Morgan", "zone": "Leg Press",
         "time": "17:40", "status": "Inconclusive", "points": "0"},
        {"id": "EVT-9036", "member": "Jordan Kim", "zone": "Dumbbell Rack",
         "time": "17:22", "status": "Restored", "points": "+1"},
    ],
    "pagination": {"page": 1, "pages": 31},
}
SAMPLE_HISTORY = {
    "kpis": {"total_events": 3842, "restorations": 2980,
             "non_compliance": 584, "inconclusive": 278},
    "trend": [
        {"day": "Oct 18", "events": 142, "restorations": 110},
        {"day": "Oct 19", "events": 168, "restorations": 132},
        {"day": "Oct 20", "events": 155, "restorations": 118},
        {"day": "Oct 21", "events": 190, "restorations": 148},
        {"day": "Oct 22", "events": 176, "restorations": 139},
        {"day": "Oct 23", "events": 201, "restorations": 158},
        {"day": "Oct 24", "events": 184, "restorations": 142},
    ],
    "detail": {"date": "Oct 24", "compliance": 0.789},
    "daily_logs": [
        {"date": "Oct 24", "events": 184, "restorations": 142,
         "non_compliance": 29, "inconclusive": 13, "rate": 0.772},
        {"date": "Oct 23", "events": 201, "restorations": 158,
         "non_compliance": 31, "inconclusive": 12, "rate": 0.786},
        {"date": "Oct 22", "events": 176, "restorations": 139,
         "non_compliance": 26, "inconclusive": 11, "rate": 0.790},
        {"date": "Oct 21", "events": 190, "restorations": 148,
         "non_compliance": 30, "inconclusive": 12, "rate": 0.779},
        {"date": "Oct 20", "events": 155, "restorations": 118,
         "non_compliance": 25, "inconclusive": 12, "rate": 0.761},
    ],
}
SAMPLE_LEADERBOARD = [
    {"rank": 1, "name": "Alex M.", "points": 120, "medal": "gold"},
    {"rank": 2, "name": "Jordan K.", "points": 105, "medal": "silver"},
    {"rank": 3, "name": "Taylor B.", "points": 95, "medal": "bronze"},
    {"rank": 4, "name": "Sam R.", "points": 88, "medal": None},
    {"rank": 5, "name": "Casey L.", "points": 81, "medal": None},
    {"rank": 6, "name": "Morgan D.", "points": 76, "medal": None},
    {"rank": 7, "name": "Riley P.", "points": 70, "medal": None},
    {"rank": 8, "name": "Jamie W.", "points": 64, "medal": None},
    {"rank": 9, "name": "Avery S.", "points": 58, "medal": None},
    {"rank": 10, "name": "Quinn H.", "points": 52, "medal": None},
]
SAMPLE_ROI = {
    "assumptions": {"minutes_saved_per_event": 3.5, "staff_cost_per_hour": 22},
    "kpis": {"monthly_savings": 300, "hours_saved": 173.8,
             "restorations": 2980, "compliance_rate": 0.776},
    "monthly": [
        {"month": "Aug", "savings": 1940},
        {"month": "Sep", "savings": 2810},
        {"month": "Oct", "savings": 3824},
    ],
    "station_split": [
        {"station": "Dumbbell Rack", "share": 0.58},
        {"station": "Other Stations", "share": 0.42},
    ],
}
SAMPLE_MEMBERS = [
    {"id": "MEM-8492", "name": "Jordan Miller", "tier": "Annual Pro Tier",
     "price": "$799/yr", "status": "Active"},
    {"id": "MEM-8491", "name": "Alex Morgan", "tier": "Annual Pro Tier",
     "price": "$799/yr", "status": "Active"},
    {"id": "MEM-8490", "name": "Taylor Brooks", "tier": "Monthly",
     "price": "$49/mo", "status": "Active"},
    {"id": "MEM-8489", "name": "Sam Rivera", "tier": "Annual Pro Tier",
     "price": "$799/yr", "status": "Suspended"},
]

app = FastAPI(title="ALL Rack — Operator Console", version="1.4.2")


def _auth(request: Request) -> bool:
    tok = request.headers.get("Authorization", "")
    if tok.startswith("Bearer "):
        tok = tok[7:]
        return tok in TOKENS
    return False


def _require_auth(request: Request):
    if not _auth(request):
        raise HTTPException(status_code=401, detail="Not authenticated")


@app.get("/api/health")
def health():
    return {"ok": True, "service": "ALL Rack Operator Console", "version": "1.4.2"}


@app.post("/api/login")
def login(payload: dict):
    email = (payload.get("email") or "").strip()
    password = payload.get("password") or ""
    if email == DEMO_EMAIL and password == DEMO_PASSWORD:
        tok = secrets.token_hex(16)
        TOKENS[tok] = time.time()
        return {"ok": True, "token": tok, "user": {"email": email, "role": "Admin"}}
    raise HTTPException(status_code=401, detail="Invalid credentials")


@app.get("/api/auth/check")
def auth_check(request: Request):
    return {"authenticated": _auth(request)}


# --- Dashboard / History / Events / Members / ROI ---------------------------
@app.get("/api/dashboard")
def dashboard(request: Request):
    _require_auth(request)
    seg18 = REAL.get("seg18") or {}
    integ = REAL.get("integration") or {}
    clip2 = REAL.get("clip2min") or {}
    real = {
        "source": "CAM 04 real analysis",
        "integration": {
            "clip": "allrack-cam04-dumbbell-rack-2min.mp4",
            "sampled_frames": integ.get("sampled_frames"),
            "frames_with_detections": integ.get("frames_with_detections"),
            "mean_per_frame": integ.get("mean_per_frame"),
            "model": integ.get("model"),
        },
        "segment_18_20_26min": {
            "events_detected": seg18.get("events_detected"),
            "applied_plus1": len(seg18.get("applied_scoring_events") or []),
            "applied_minus1": 0,
            "inconclusive": len(seg18.get("inconclusive") or []),
            "pending_takes": len(seg18.get("pending_takes") or []),
            "note": "Unfixed run — most events are rack-count flicker; "
                    "fixed run (hold 10s, clamp 32) is in progress. "
                    "Do not quote these as real events.",
        },
        "clip_2min": {
            "events_detected": clip2.get("events_detected"),
            "rack": clip2.get("rack_count"),
            "note": "Quiet window — rack stayed at 32, no take/return.",
        },
    }
    return {"sample": SAMPLE_DASHBOARD, "sample_note":
            "Figma design numbers — no full-day real data yet.",
            "real": real}


@app.get("/api/history")
def history(request: Request):
    _require_auth(request)
    rackscan = REAL.get("rackscan") or {}
    real_videos = []
    for name, tl in rackscan.items():
        racks = [x["rack"] for x in tl]
        changes = sum(1 for i in range(1, len(racks)) if racks[i] != racks[i - 1])
        real_videos.append({
            "video": name, "duration_min": round(tl[-1]["t"] / 60, 1) if tl else None,
            "samples": len(tl), "rack_min": min(racks) if racks else None,
            "rack_max": max(racks) if racks else None,
            "rack_changes": changes,
        })
    return {"sample": SAMPLE_HISTORY, "sample_note":
            "Figma design numbers — daily trend/logs are samples.",
            "real": {"rack_scan_videos": real_videos,
                     "source": "outputs/scoring-events/rack_scan_all_videos.json "
                               "(1 frame every 30s, cam04cctv-v1)"}}


def _real_events():
    """Real scoring events from the seg-18 analysis (unfixed run)."""
    seg18 = REAL.get("seg18") or {}
    events = list(seg18.get("events") or [])
    applied = list(seg18.get("applied_scoring_events") or [])
    return seg18, events, applied


@app.get("/api/events")
def events(request: Request, status: str = "", limit: int = 50, offset: int = 0):
    _require_auth(request)
    seg18, evs, applied = _real_events()
    # status filter: TAKE / RETURN / APPLIED(+1) / PENDING / INCONCLUSIVE
    filt = (status or "").upper()
    if filt in ("TAKE", "RETURN"):
        evs = [e for e in evs if e.get("type") == filt]
    total = len(evs)
    page = evs[offset:offset + limit]
    return {
        "real": {
            "source": "18_CAM 04 (3 Nov 17:02-18:22), minutes 20-26, "
                      "unfixed run — flicker warning applies",
            "events_detected": seg18.get("events_detected"),
            "applied_plus1": len(applied),
            "applied_minus1": 0,
            "inconclusive": seg18.get("inconclusive") or [],
            "pending_takes": seg18.get("pending_takes") or [],
            "scores": seg18.get("scores") or {},
            "total": total, "limit": limit, "offset": offset,
            "events": page,
        },
        "sample_note": "Figma design showed 5 sample rows; replaced by the "
                       "real seg-18 events above.",
    }


@app.get("/api/members")
def members(request: Request):
    _require_auth(request)
    seg18 = REAL.get("seg18") or {}
    scores = seg18.get("scores") or {}
    real_tracks = sorted(
        ({"track": k, "points": v} for k, v in scores.items()),
        key=lambda r: -r["points"])
    return {
        "sample_leaderboard": SAMPLE_LEADERBOARD,
        "sample_members": SAMPLE_MEMBERS,
        "sample_note": "Figma design names/points — sample data.",
        "real": {
            "source": "seg-18 (20-26 min) track scores — unfixed run, "
                      "flicker warning applies; track IDs are BoT-SORT IDs, "
                      "not member names",
            "track_scores": real_tracks,
        },
    }


@app.get("/api/led")
def led(request: Request):
    _require_auth(request)
    seg18 = REAL.get("seg18") or {}
    scores = seg18.get("scores") or {}
    real_tracks = sorted(
        ({"track": k, "points": v} for k, v in scores.items()),
        key=lambda r: -r["points"])[:10]
    return {
        "sample_leaderboard": SAMPLE_LEADERBOARD,
        "sample_note": "Figma design leaderboard — sample data.",
        "real": {"track_scores_top10": real_tracks,
                 "source": "seg-18 track scores (unfixed run)"},
    }


@app.get("/api/roi")
def roi(request: Request):
    _require_auth(request)
    return {"sample": SAMPLE_ROI,
            "sample_note": "Figma design numbers — no real ROI data yet."}


@app.get("/api/settings")
def get_settings(request: Request):
    _require_auth(request)
    return load_settings()


MEMBERS_PATH = BACKEND / "members.json"


def _load_members():
    if MEMBERS_PATH.exists():
        try:
            return json.loads(MEMBERS_PATH.read_text())
        except Exception:
            pass
    return list(SAMPLE_MEMBERS)


@app.post("/api/members")
def add_member(request: Request, payload: dict):
    _require_auth(request)
    members = _load_members()
    name = (payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required")
    new_id = f"MEM-{8492 + len(members)}"
    member = {
        "id": payload.get("id") or new_id,
        "name": name,
        "tier": payload.get("tier") or "Monthly",
        "price": payload.get("price") or "",
        "status": payload.get("status") or "Active",
    }
    members.append(member)
    MEMBERS_PATH.write_text(json.dumps(members, indent=2))
    return {"ok": True, "member": member, "members": members}


@app.post("/api/settings")
def post_settings(request: Request, payload: dict):
    _require_auth(request)
    return save_settings(payload)


# --- Videos + Evaluation jobs ------------------------------------------------
VIDEO_DIRS = [
    (BASE.parent / "shuraim-downloads", "*.mkv"),
    (BASE / "test-clips", "*.mp4"),
]


def _ffprobe_duration(path: Path):
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=20)
        return round(float(r.stdout.strip()), 1) if r.stdout.strip() else None
    except Exception:
        return None


@app.get("/api/videos")
def videos(request: Request):
    _require_auth(request)
    out = []
    for d, pat in VIDEO_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob(pat)):
            out.append({
                "name": p.name,
                "path": str(p),
                "size_mb": round(p.stat().st_size / 1e6, 1),
                "duration_s": _ffprobe_duration(p),
            })
    return {"videos": out}


def _job_path(job_id: str) -> Path:
    return JOBS_DIR / job_id


def _read_job(job_id: str):
    p = _job_path(job_id) / "job.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, PermissionError, ValueError, TypeError):
        return False
    # confirm it is really our analysis (PID reuse guard)
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode(errors="ignore")
        return "analyze_segment" in cmd or "analyze_slots" in cmd
    except Exception:
        return False


def _job_status(job: dict) -> dict:
    jid = job["id"]
    jdir = _job_path(jid)
    odir = Path(job.get("out_dir") or str(jdir / "out"))
    ev_path = odir / "events.json"
    pf_path = odir / "per_frame.csv"
    log_path = jdir / "run.log"
    sampled = 0
    last_rack = None
    last_t = None
    if log_path.exists():
        try:
            for line in log_path.read_text(errors="ignore").splitlines():
                if "sampled frames" in line and ("rack=" in line or "slots " in line):
                    # total-count: "  ... 150 sampled frames, t=23.0 min, rack=32"
                    # per-slot:    "  ... 150 sampled frames, t=23.0 min, slots 29/32"
                    parts = line.replace("...", "").split(",")
                    try:
                        sampled = int(parts[0].split()[0])
                        last_t = parts[1].strip()
                        last_rack = parts[2].strip()
                    except Exception:
                        pass
        except Exception:
            pass
    pf_rows = 0
    if pf_path.exists():
        try:
            pf_rows = sum(1 for _ in open(pf_path)) - 1  # minus header
            pf_rows = max(pf_rows, 0)
        except Exception:
            pf_rows = 0
    status = job.get("status", "pending")
    if ev_path.exists():
        status = "done"
    elif _pid_alive(job.get("pid")):
        status = "running"
    elif pf_rows > 0:
        status = "interrupted"
    elif log_path.exists():
        status = "failed"
    result = None
    if ev_path.exists():
        try:
            result = json.loads(ev_path.read_text())
        except Exception:
            result = None
    return {
        "id": jid, "status": status,
        "source": job.get("source"), "params": job.get("params"),
        "created_at": job.get("created_at"),
        "sampled_frames": sampled, "per_frame_rows": pf_rows,
        "last_progress": last_t, "last_rack": last_rack,
        "result": result,
        "log": ("run.log" if log_path.exists() else None),
    }


@app.get("/api/evaluate")
def list_jobs(request: Request):
    _require_auth(request)
    jobs = []
    for d in sorted(JOBS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        job = _read_job(d.name)
        if job:
            jobs.append(_job_status(job))
    return {"jobs": jobs}


@app.get("/api/evaluate/{job_id}")
def job_status(request: Request, job_id: str):
    _require_auth(request)
    job = _read_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_status(job)


@app.get("/api/evaluate/{job_id}/per_frame")
def job_per_frame(request: Request, job_id: str):
    _require_auth(request)
    job = _read_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    pf = Path(job.get("out_dir") or str(_job_path(job_id) / "out")) / "per_frame.csv"
    if not pf.exists():
        raise HTTPException(status_code=404, detail="No per-frame data yet")
    return FileResponse(str(pf), media_type="text/csv",
                        filename=f"{job_id}_per_frame.csv")


@app.post("/api/evaluate")
async def submit_evaluate(
    request: Request,
    file: UploadFile = File(None),
    source: str = Form(""),
    start_min: float = Form(0.0),
    end_min: float = Form(2.0),
    hold_seconds: float = Form(10.0),
    rack_full: int = Form(32),
    grace_seconds: float = Form(300.0),
    process_every: int = Form(12),
    calib_seconds: float = Form(10.0),
):
    _require_auth(request)
    if end_min <= start_min:
        raise HTTPException(status_code=400, detail="end_min must be > start_min")
    if hold_seconds < 0 or rack_full < 1 or grace_seconds < 0:
        raise HTTPException(status_code=400, detail="Invalid parameters")
    job_id = uuid.uuid4().hex[:12]
    jdir = _job_path(job_id)
    jdir.mkdir(parents=True, exist_ok=True)
    video_path = None
    src_label = ""
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in (".mp4", ".mkv", ".mov", ".avi"):
            raise HTTPException(status_code=400,
                                detail="Upload must be .mp4 / .mkv / .mov / .avi")
        video_path = jdir / f"upload{ext}"
        with open(video_path, "wb") as f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        src_label = f"upload:{file.filename}"
    elif source:
        # only allow videos from the known dirs (no arbitrary paths)
        allowed = []
        for d, pat in VIDEO_DIRS:
            if d.exists():
                allowed += [str(p) for p in d.glob(pat)]
        if source not in allowed:
            raise HTTPException(status_code=400,
                                detail="source must be one of /api/videos")
        video_path = Path(source)
        src_label = Path(source).name
    else:
        raise HTTPException(status_code=400,
                            detail="Provide a video file or a source video")
    params = {"start_min": start_min, "end_min": end_min,
              "hold_seconds": hold_seconds, "rack_full": rack_full,
              "grace_seconds": grace_seconds, "process_every": process_every,
              "method": "per-slot", "calib_seconds": calib_seconds}
    out_dir = jdir / "out"
    out_dir.mkdir(exist_ok=True)
    log_path = jdir / "run.log"
    # Per-slot (30 Nov 2026): calibrate the rail slots from a full-rack
    # frame first (fast, one frame), then run the per-slot analysis.
    # Total-count is kept only as a diagnostic in analyze_segment.py.
    slots_path = jdir / "slots.json"
    calib = subprocess.run(
        [sys.executable, str(BASE / "scripts" / "calibrate_slots.py"),
         str(video_path), "--t-seconds", str(calib_seconds),
         "--out", str(slots_path)],
        cwd=str(BASE), capture_output=True, text=True, timeout=600)
    if calib.returncode != 0:
        detail = (calib.stderr or calib.stdout or "unknown error").strip()
        raise HTTPException(
            status_code=400,
            detail="Slot calibration failed (rack not full at "
                   f"{calib_seconds}s?): {detail[-300:]}")
    try:
        n_slots = len(json.loads(slots_path.read_text())["slots"])
    except Exception:
        n_slots = rack_full
    params["n_slots"] = n_slots
    cmd = [sys.executable, str(BASE / "scripts" / "analyze_slots.py"),
           str(video_path),
           "--slots", str(slots_path),
           "--start-min", str(start_min), "--end-min", str(end_min),
           "--process-every", str(process_every),
           "--hold-seconds", str(hold_seconds),
           "--grace-seconds", str(grace_seconds),
           "--carry-window", "5.0",
           "--carry-hold-seconds", "3.0",
           "--out-dir", str(out_dir)]
    logf = open(log_path, "wb")
    proc = subprocess.Popen(cmd, cwd=str(BASE), stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    logf.close()
    job = {"id": job_id, "status": "running", "source": src_label,
           "video": str(video_path), "params": params,
           "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "pid": proc.pid, "out_dir": str(out_dir)}
    (jdir / "job.json").write_text(json.dumps(job, indent=2))
    return {"job_id": job_id, "status": "running", "pid": proc.pid}


# --- Static frontend --------------------------------------------------------
@app.get("/")
def root():
    index = STATIC / "index.html"
    if index.exists():
        return FileResponse(str(index), media_type="text/html")
    return JSONResponse({"detail": "Frontend not built yet — see /api/health"})


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
