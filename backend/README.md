# ALL Rack — Operator Console

Figma UI + working FastAPI backend + Evaluation/Testing page. One deployable unit.

## Run

```bash
cd ~/workspace/all-rack/backend
bash start.sh        # or: ../.venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** (or `http://<vm-ip>:8000`).

Demo login (Figma sample credentials): `admin@apexfitness.com` / `ApexFleet2025!`

## Pages (sidebar)

| Page | What it shows |
|---|---|
| Dashboard | "Yesterday's Compliance Report" — KPIs + zone bars + audit ledger (Figma sample, badged) + a **Live — Real CAM 04 Analysis** card (real integration + segment numbers). |
| History | KPIs, daily trend Oct 18–24, daily logs, Oct 24 donut (sample) + **Real rack-scan** table for all 5 CAM 04 videos. |
| Events & Evidence | **Real** seg-18 events (81 detected, 38 × +1) with filters; click a row for the detail card (annotated CAM 04 still, points, Confirm & Endorse). |
| Add Member | Form (MEM-8492, Jordan Miller, Annual Pro Tier $799/yr…) — saves to `members.json`. Member list + real track scores. |
| Settings | Grace 120s, borrow window 300s, scoring +1/−1, digest 06:00 → ops@apexfitness.com. Editable, saved to `settings.json`. Note: Figma showed 180s / +5 as sample; live rule is 120s / +1/−1. |
| ROI | $300 / 173.8 hrs / 2980 / 77.6% + monthly bars + station split (Figma sample). |
| **Evaluation** | **(new)** Upload a video or pick an existing CAM 04 video, set segment + hold/rack-full/grace, run the analysis, watch live progress, see events, +1/−1 scores, pending, inconclusive and the rack-count timeline. |
| LED Display | Full-screen leaderboard (Alex M. 120 gold … 10th) + real CAM 04 track scores. |
| Theme | Light `#F8F9FF` / dark `#0D1320` toggle in the top bar. |

## API (all under `/api`, Bearer token after login)

- `POST /api/login`, `GET /api/auth/check`, `GET /api/health`
- `GET /api/dashboard`, `/api/history`, `/api/events`, `/api/members`, `/api/led`, `/api/roi`
- `GET/POST /api/settings`, `POST /api/members`
- `GET /api/videos` — the 5× ~2 GB CAM 04 .mkv + test clips (size + duration)
- `POST /api/evaluate` — multipart: `file` (upload) **or** `source` (a path from `/api/videos`), plus `start_min`, `end_min`, `hold_seconds` (default 10), `rack_full` (32), `grace_seconds` (300), `process_every` (12), `calib_seconds` (10). Calibrates the 32 rail slots from a full-rack frame, then runs the per-slot analysis (`analyze_slots.py`). Returns a `job_id`.
- `GET /api/evaluate/{job_id}` — status (`running`/`done`/`interrupted`/`failed`), progress (sampled frames, last rack), and the full result when done.
- `GET /api/evaluate` — list jobs. `GET /api/evaluate/{job_id}/per_frame` — the incremental `per_frame.csv`.

## How Evaluation works

`POST /api/evaluate` launches `scripts/analyze_segment.py` as a detached
subprocess (venv python, cwd `~/workspace/all-rack`) with the chosen
parameters. It writes `per_frame.csv` incrementally and `events.json` on
completion into `outputs/eval-jobs/<job_id>/out/`. The job record
(`job.json`, pid, params) persists on disk, so a VM restart shows the job as
`interrupted` (partial rows kept) instead of losing it — re-run the segment
to complete it.

Scoring (user-confirmed): **+1** return within grace, **−1** if not re-racked
within grace (default 120 s). Flicker filter: rack count clamped to
rack-full (32) and a level must hold `hold_seconds` (default 10 s).

## Real vs sample data

- **Real:** integration check (all 4 classes, 121 frames), seg-18 events (81 detected / 38 +1), rack-scan of all 5 videos, 2-min clip (0 events, rack 32 constant), Evaluation results. Badged **REAL**.
- **Sample (Figma):** dashboard/history KPIs, audit ledger, leaderboard names/points, ROI numbers, daily trend/logs. Badged **SAMPLE** in the UI and flagged in API responses.

## Files

- `app.py` — FastAPI app (API + static serving)
- `static/` — `index.html`, `styles.css`, `app.js`, `still.jpg` (annotated CAM 04 frame t=30s)
- `settings.json`, `members.json` — persisted settings / members
- `requirements.txt`, `start.sh`, `server.log`
