# ALL Rack Operator Console — local copy (runs on your PC)

This is the **same Operator Console** you use on muse.ai
(`all-rack-operator-console-2`) — all 8 pages, the same rules, the same
Live Model Lab — running on your own PC, with no internet needed after
this download. The Live Lab (rack model, person model, ReID) loads from
the files in this folder, so it works fully offline.

## What you need

- Windows 10 or newer, and Chrome or Edge.
- Nothing to install: the Bun runtime is bundled in `runtime\bun.exe`.

## How to run it (Windows)

1. Extract the project zip (this folder is `all-rack\console` inside it).
2. Open the `console` folder and **double-click `start-console.bat`**.
   A black window opens and stays open while the console runs. It prints:
   `ALL Rack Operator Console running at http://localhost:8130`
3. Open **http://localhost:8130** in Chrome or Edge.
4. Sign in with any email and any password (demo login — the same as the
   hosted console; any password signs in).
5. The console seeds itself on first load: 10 members, 8 events, 7 daily
   rows, grace 300s (5 min). You are on the Dashboard.

To stop: close the black window (or press Ctrl+C in it).

## The 8 pages

Dashboard, History, Events, Add Member, Settings, ROI, LED Display,
Evaluation — the same pages as the hosted console.

- **Evaluation** is the Live Model Lab: upload a CAM 04 video and the
  real rack/person/ReID models run in your browser. The models load
  automatically from this folder — the first load takes a few seconds.
  Scoring is the same as the hosted console: grace 300s, −1 MISSING to
  the taker when grace expires, +1 RETURN to whoever re-racks it (no
  time limit), counted-set exclusions (held-in-hand items and double
  boxes are not counted), per-slot occupancy.
- **Settings** saves the rules the Evaluation page runs with.
- Events you confirm on the **Events** page move the Dashboard KPIs and
  the LED leaderboard, same as before.

## Your data

Everything is stored in `console\data\console.db` (created on first
run). Keep that file to keep your members, events and runs — it is
your console's database. If you delete it, the console seeds itself
fresh again on the next start.

**Note:** this fresh local console starts with the 10 seed members.
The 7 members you registered on the hosted console are not in it —
re-add them on the **Add Member** page (all Standard, zone
"Dumbbell Rack Area"): D. Rakowsku, E. Goncalves, B. Marcellus,
K. Montoya, C. Quintero, C. Miremont, F. Manunta.

## Notes

- The console runs on port **8130**, so it does not clash with the
  Python backend (`backend\start.sh`, http://localhost:8000). The
  Python backend is separate and unchanged.
- The console only listens on your own PC (`localhost`) — nobody on
  the network can reach it.
- No internet is needed while it runs. The models, the runtime and the
  app are all in this folder.
- If the black window says the port is already in use, another copy
  of the console is already running — close that window and try again.
- If the page will not load, check the black window is still open
  and showing `running at http://localhost:8130`.

## Files in this folder

- `start-console.bat` — Windows launcher (double-click this).
- `start-console.sh` — launcher for Linux / macOS / Git Bash.
- `server.js` — the local server: the console's own actions, scoring
  engine and database code, bundled.
- `dist/` — the console app itself (pages + the three models + the
  ONNX runtime, all local).
- `runtime/bun.exe` — the Bun runtime for Windows (v1.4.4), bundled
  so nothing needs installing.
- `data/` — created on first run; holds `console.db`.
