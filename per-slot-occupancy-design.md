# Per-Slot Occupancy Design — ALL Rack (CAM 04)

**Date:** 2026-11-29 (draft, for review — not yet implemented)
**Status:** **IMPLEMENTED + VERIFIED 2026-11-30** (`scripts/analyze_slots.py` + `scripts/calibrate_slots.py`; console Live Lab ported, v19). test.webm: 6 confirmed events where total counting gave 0. This design doc is now the spec for the implemented system.
**Measured on:** frame t=1500 s (25:00), 3 Nov video, rack at 31/32.

## 1. What the data says (measured 2026-11-29)

Running cam04cctv-v1 (conf 0.25) on the t=1500 s frame:

- **RACK_MAIN: 31 dumbbells. RACK_CENTER: 0. Outside the rack: 1** (a carried dumbbell at (1624, 535)).
- So the "32" baseline lives **entirely on the main rack**; the centre rack (barbell/EZ-curl rack) contributes **0 dumbbells**. Its bars are not counted as dumbbells.
- Main-rack centres form a receding diagonal band from near **(1744, 1417)** to far **(2030, 499)** — 3 tiers, densely packed. In the far section adjacent centres are only **~10–20 px apart**.

## 2. Finding: 32 individual 2D slot polygons are NOT viable

Drawing 32 separate slot ROIs on this oblique view would produce tiny overlapping slivers. A detection centre jittering a few pixels would fall into the wrong slot, and occlusion makes it worse. The design must use the geometry the camera actually gives us: **slots are positions ALONG the rail, i.e. a 1-D problem, not 32 2-D boxes.**

## 3. Design: 1-D rail projection

### 3.1 Rail axis
Define the main rack's dumbbell line as a segment from the near end **≈ (1740, 1420)** to the far end **≈ (2040, 490)** (native 2560×1440). Every detected dumbbell centre is projected onto this axis to a scalar `t ∈ [0, 1]` (0 = near end, 1 = far end).

### 3.2 Slot calibration (one-time, from a full-rack frame)
1. Take a frame where the rack is full (count = 32).
2. Take the 32 dumbbell centres, project them onto the rail, sort by `t`.
3. Slot `i` is centred on the `i`-th centre; slot boundaries sit at the **midpoints between adjacent centres**.
4. This gives 32 calibrated slots that match the real dumbbell positions — including the perspective compression (far slots are narrower in pixels than near ones). Equal pixel intervals would be wrong; calibrated midpoints are right.

### 3.3 Per-slot state (per SOW §5.5 slot states)
Each slot holds one state, with the same 120 s grace the user confirmed:

| State | Meaning |
|---|---|
| OCCUPIED | a dumbbell projects into the slot |
| EMPTY | no dumbbell in the slot; timer running |
| IN_USE | slot EMPTY **and** a person is carrying a dumbbell (carrying signal active) |
| RESTORED | dumbbell back within grace → **+1** to the returner |
| MISSING | still empty after 120 s grace → **−1** to the taker |

Transitions use the existing 10 s hold (a slot must stay empty for 10 s before it counts as EMPTY) so detection flicker does not flip slots.

### 3.4 Attribution — reuse the carrying logic, per slot
The carrying-confirmation logic (approved 27 Nov, verified 29 Nov) already links a rack change to the track whose carrying STARTED/STOPPED within ±5 s. Per-slot keeps that, but scoped:
- Slot goes EMPTY → find the carrying START near that time → that track is the taker.
- Slot refills → find the carrying STOP near that time → that track is the returner.
- No carrying change → the slot change is noise (same rule as today), not scored.

### 3.5 Occlusion guard
A person standing in front of the rack hides dumbbells and would fake EMPTY slots. Guard: if a tracked person's box overlaps the rack polygon, suppress slot-empty transitions for the occluded rail section while they are there.

## 4. What this gives the operator

Instead of "31/32", the console can show: **"Slot 14 (tier 2) empty 3 min — taken by Track 871"**, and the score is attached to the right person and the right slot. That is the actual compliance signal the SOW asks for.

## 5. What it does NOT cover

- **Centre rack barbells.** The centre rack holds barbells/EZ-curl bars, counted as 0 dumbbells. Tracking those needs the `barbell` class and a separate slot set — a different design, and a scope question for Leonardo/Daruco (SOW scope is the dumbbell rack).
- **Weight identity.** Slots are positions, not weights. The system knows slot 14 is empty, not that "the 20 kg dumbbell" is missing. Weight labels would need a separate classifier or a manual slot→weight map from the gym.

## 6. Implementation steps (when approved)

1. Add `RAIL_START / RAIL_END` + a `project_to_rail(cx, cy)` helper to `scripts/analyze_segment.py`.
2. Add a one-time calibration step: run the detector on a full-rack frame, save the 32 slot boundaries to `slots.json`.
3. Replace the single `level` tracker with 32 per-slot states (same hold/grace constants).
4. Keep the total-count events.json fields for backward compatibility; add a `slots` section with per-slot state + history.
5. Verify on the 25–26 min segment (known 0 real events) then on a peak slice: slot states must stay OCCUPIED except for genuine takes.
6. Surface slots in the Operator Console (Evaluation page) — slot grid with state colours.

## 7. Open questions (for the user / client)

- Confirm the rail really holds **32** dumbbell positions (calibration will prove it — if the full frame shows a different count, N changes).
- Should the centre-rack barbells be tracked too (scope + barbell class), or is the dumbbell rack the whole job?
- Slot→weight labels: does the gym have a fixed weight order on the rail we can map once, or is that out of scope?
