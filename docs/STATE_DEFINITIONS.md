# ALL Rack — State Definitions (Phase 0 / Discovery draft)

Status: **DRAFT — needs client/PM confirmation in Discovery.**
Grounded in SOW §5 pipeline: Detect → State → Transition → Attribution → Event → Rule/Score.
Static snapshot rules are NOT used — compliance is decided on state transitions
over time, with a grace period, per SOW §5.5 (temporary placement ≠ violation).

---

## Cam 1 & Cam 2 — Dumbbell Rack Areas

Unit of state: **each rack slot** (fixed polygon, defined at calibration — never detected).

| Slot state | Meaning |
|---|---|
| `OCCUPIED` | Dumbbell present in slot |
| `IN_USE` | Dumbbell removed; an attributed person is in/near the zone or grace period is running |
| `MISSING` | Grace period expired, dumbbell not restored, no active user attributed |
| `RESTORED` | Dumbbell returned (by anyone) → back to `OCCUPIED`, event closed |

Events:
- `DUMBBELL_REMOVED` — slot OCCUPIED → empty, person attributed if reliable
- `DUMBBELL_NOT_RETURNED` — slot reaches `MISSING` → demerit candidate
- `DUMBBELL_RESTORED` — slot empty → OCCUPIED
- `INCONCLUSIVE` — removal/restoration seen but person attribution unreliable → **no auto merit/demerit** (SOW §5.8), goes to review queue

**CORRECTION to the pasted plan:** "1–2 slots empty = non-compliant" is WRONG as a
static rule. An empty slot while a member is mid-set is normal use. Non-compliance
exists only after the grace period (Discovery value, e.g. configurable minutes)
expires without restoration.

## Cam 3 — Leg Press + Guided Squat Machine Area

Unit of state: **each machine zone** (fixed polygon — the machine itself is never detected).

Working definition (from plan — **client confirmation required**, this was the open
Discovery question):
- Compliant: after use, the sled/machine is left **unloaded** (plates removed)
- Non-compliant: **plates left loaded** on the machine after the user leaves the zone
  and the grace period expires → `PLATES_NOT_REMOVED` event
- What we detect: `weight_plate` objects inside the machine zone + person presence.
  Plates stored on the machine's own storage pegs = NOT a violation (zone design must exclude storage pegs).

## Cross-cutting rules

- Temporary track IDs only (ByteTrack) — never permanent dumbbell serial IDs
- Grace period is a configured value per camera/rule, settled in Discovery
- Every event stores evidence: timestamped frame crops (+ clip ref in S3)
- `INCONCLUSIVE` never auto-scores — manual review queue in the dashboard
