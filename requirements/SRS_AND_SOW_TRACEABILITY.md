# ALL Rack AI-Powered Gym Compliance & Reward Platform — Software Requirements Specification (SRS) & SOW Traceability Matrix

**Document Version:** 1.0 (MVP Baseline)  
**Source SOW:** `ALL Rack - SOW - Blitz Mobile Apps - Ver 1.0 (2).docx` (Dated October 2, 2026)  
**Trained CV Baseline:** `ALL_Rack_YOLOv8s_baselineB.pt` (Ultralytics YOLOv8s, `nc=5`, `imgsz=640`)  
**UI Design Specification:** Figma `node-id=29-4752` (9 Operator & Facility Display Screens)

---

## 1. Executive Summary & Core MVP Validation Workflow (SOW Sections 1–2, 26)

The ALL Rack Web MVP is a bounded validation release designed to verify automated gym equipment compliance tracking, member attribution, configurable scoring, and operational ROI reporting across three fixed camera views:

```
Detect Equipment/Person -> Determine Equipment State -> Detect State Transition/Restoration -> Associate Person -> Generate Event -> Apply Configured Rule/Score
```

Where visual evidence or identity attribution falls below configured confidence thresholds, the system records the event as `INCONCLUSIVE` and withholds automated points/penalties unless explicitly permitted by an active rule.

---

## 2. Fixed MVP Scope Boundary & Camera/Equipment Mapping (SOW Sections 3–4, 8, 15)

### 2.1 Three-Camera Fixed Boundary
| Camera ID | SOW Camera View Name | Monitored Equipment & Stations | Model Classes Used |
| :--- | :--- | :--- | :--- |
| `CAM_01` | **Camera View 1 — Dumbbell Rack Area** | Primary Dumbbell Rack (`Station Area A1`) & adjacent workout floor | `Dumbbell` (`cls 1`), `Person` (`cls 3`) |
| `CAM_02` | **Camera View 2 — Secondary Dumbbell Rack Area / Secondary View** | Secondary Dumbbell Rack (`Station Area A2`), floor drop zones & cross-camera person handoff | `Dumbbell` (`cls 1`), `Person` (`cls 3`) |
| `CAM_03` | **Camera View 3 — Leg Press + Guided Squat Machine Area** | Leg Press (`Station Area B1`) & Guided Squat / Smith Machine (`Station Area B2`) + Barbell/Plate bays | `Barbell` (`cls 0`), `Leg Press` (`cls 2`), `Person` (`cls 3`), `Smith Machine` (`cls 4`) |

### 2.2 Explicit Out-of-Scope Exclusions (SOW Section 15)
- **No Additional Cameras/Equipment:** Strictly bounded to the 3 camera views and equipment classes above.
- **No Member Mobile App / Full CRM / Payment Marketplace:** No iOS/Android app, payment gateway, or reward fulfillment marketplace.
- **No Continuous CCTV Archival:** Event-based evidence capture only (rolling pre/post-event `.mp4` clips and annotated `.jpg` keyframes).

---

## 3. Trained Computer Vision Model Specification (`ALL_Rack_YOLOv8s_baselineB.pt`)

### 3.1 Model Metadata & Architecture
- **Weights Path:** `models/ALL_Rack_YOLOv8s_baselineB.pt`
- **Framework:** Ultralytics YOLOv8s (`v8.4.193`)
- **Input Resolution:** `640x640` (`stride=32`, `channels=3`)
- **Trained Classes (`nc=5`):**
  - `0`: `Barbell`
  - `1`: `Dumbbell`
  - `2`: `Leg Press`
  - `3`: `Person`
  - `4`: `Smith Machine` (SOW: Guided Squat Machine)

### 3.2 Baseline Validation Metrics (80-Epoch Training Run)
| Metric | Value | SOW Alignment |
| :--- | :--- | :--- |
| **Box Precision (`metrics/precision(B)`)** | `96.71%` (`0.96707`) | Exceeds pilot detection precision baseline |
| **Box Recall (`metrics/recall(B)`)** | `93.08%` (`0.93079`) | Exceeds pilot detection recall baseline |
| **mAP@50 (`metrics/mAP50(B)`)** | `97.44%` (`0.97436`) | High localization accuracy on 5 target classes |
| **mAP@50-95 (`metrics/mAP50-95(B)`)** | `90.22%` (`0.90223`) | Tight bounding-box alignment for zone IoU checks |

---

## 4. Functional Requirements Specification

### FR-01: Person & Equipment Detection and Multi-Object Tracking (SOW Sections 5.1–5.2)
- **FR-01.1:** Execute `ALL_Rack_YOLOv8s_baselineB.pt` on frames ingested from RTSP camera feeds or uploaded pilot videos.
- **FR-01.2:** Track `Person` (`cls 3`), `Dumbbell` (`cls 1`), and `Barbell` (`cls 0`) instances across frames using ByteTrack-compatible IoU + Kalman velocity + HSV appearance similarity matching.
- **FR-01.3:** Anchor station geometry using static/detected `Leg Press` (`cls 2`) and `Smith Machine` (`cls 4`) bounding boxes combined with configurable polygon zones (`rack_home_polygon`, `active_use_polygon`, `floor_drop_polygon`, `walk_away_boundary`).

### FR-02: Equipment State Machine & Between-Set Grace Period (SOW Sections 5.3–5.5)
Each monitored station maintains an independent Finite State Machine (FSM):
1. `COMPLIANT`: Equipment is inside `rack_home_polygon` (or no displaced weights in `floor_drop_polygon`).
2. `IN_USE`: Equipment is displaced from `rack_home_polygon` while a tracked `Person` is actively inside `active_use_polygon`.
3. `BETWEEN_SETS_GRACE`: Equipment is temporarily placed on the floor or rack edge while the member rests between sets. No violation is triggered during the configured `Equipment Grace Timer` (default `180s` per Figma Screen 7 `SEC 01`) or `Borrow / Displacement Window` (`300s`).
4. `NON_COMPLIANT`: Triggered when the grace timer expires OR the interacting `Person` exits `walk_away_boundary` while equipment remains displaced (`Rack Abandonment` / `Displaced`).
5. `RESTORED`: Triggered when displaced equipment is returned to `rack_home_polygon` (or unloaded from `Leg Press` / `Smith Machine`) and remains stable for `N` confirmation frames (`Rerack Restoration` / `Plate Removal` / `Pin Standardization`).

### FR-03: Person & Responsibility Attribution (SOW Sections 5.6–5.7)
- **FR-03.1 (Check-In Roster & Face Identity):** Use YuNet/SFace observations to verify tracked `Person` instances against active, checked-in, enrolled members. HSV appearance supports body-track continuity only. Face scoring remains disabled until pilot thresholds are validated.
- **FR-03.2 (Cross-Camera Continuity):** Resolve each camera's tracks independently against persistent enrolled member IDs. New camera observations require face confirmation; body appearance never transfers member identity. Three guided enrollment photos support multiple angles. Weak or absent faces retain identity only within reliable body association; ambiguous reassociation, contradictory face observations, and changed enrollment/eligibility clear identity. Member history persists across recordings; equipment sessions start fresh.
- **FR-03.2a (Webcam and Video Diagnostics):** 3-Cam Studio uses full-frame YOLOv8n → ByteTrack → top-three face crops → one SFace batch for webcams and locally selected recordings. Confirmed boxes show enrolled member names and IDs. Camera-local track labels and identity epochs prevent uncertain reassociation from retaining identity. Buffered video plays independently of inference. Saved recordings retain source detail for analysis and show progress, local track counts, peak detections, and verified members. Persistent equipment events support later identity resolution without automatic scoring. See `requirements/track_then_identify.md` and `requirements/webcam_testing.md`.
- **FR-03.3 (Creator vs. Restorer Distinction):** Record both:
  - `offender_member_id` (`creator_track_id`): The person who un-racked or left the equipment in a non-compliant state.
  - `restorer_member_id` (`restorer_track_id`): The person who performed the qualifying restoration action (supporting both self-restoration and third-party restoration).

### FR-04: Deterministic `INCONCLUSIVE` Gating (SOW Section 5.8)
- **FR-04.1:** An event MUST be classified as `INCONCLUSIVE` (`points_delta = 0`, no automatic credit or penalty) when:
  - State transition visual confidence `< min_state_confidence` (default `0.70`), OR
  - Camera occlusion obscures the rack/machine zone (`Occluded Interaction`), OR
  - The acting track's best-versus-second SFace identity score gap is below `FACE_MIN_MARGIN` (provisional default `0.08`), OR
  - Several people are equally close to the equipment action, or multiple nearby people lack verified identities, OR
  - The interacting track cannot be linked to a verified checked-in member when the active rule requires verified attribution, OR
  - `FACE_AUTO_SCORE_ENABLED` remains disabled pending pilot validation.
- **FR-04.2:** Operators can inspect `INCONCLUSIVE` events in **Screen 4 — Events and Evidence** and either `Confirm & Endorse` or override attribution with full audit logging.

### FR-05: Configurable Scoring, Rules & Policies (SOW Section 6 & Figma Screen 7)
- **FR-05.1:** Support configurable grace timers (`Equipment Grace Timer` default `180s`, `Borrow / Displacement Window` default `300s`).
- **FR-05.2:** Support configurable scoring modes:
  - `Incentive-Only` (Figma Screen 7 default: `+5 Pts` / `+2 Pts` for restorations, `0` negative deductions), or
  - `Balanced Compliance` (`+5 Pts` for restorations, `-3 Pts` demerit for confirmed `Non-Compliant` abandonment, `0 Pts` for `Inconclusive` / `Occluded`).
- **FR-05.3:** Configure per-station state criteria and return definitions across Station Areas A, B, and C.

### FR-06: Event Evidence Capture & Storage (SOW Section 10)
- **FR-06.1:** Maintain an in-memory rolling frame ring buffer per camera stream.
- **FR-06.2:** On every state transition event (`RESTORED`, `NON_COMPLIANT`, `INCONCLUSIVE`), export an annotated keyframe `.jpg` snapshot and an event evidence `.mp4` video clip with bounding boxes, track IDs, and confidence overlays.

### FR-07: Admin Dashboard, ROI Calculator & Gym LED Display (SOW Section 7 & Figma `29-4752`)
The web application implements all 9 Figma screens:
1. **Screen 1 — Admin Login (`29:7068`)**: Operator console authentication (`admin@apexfitness.com`, edge verification badge `v1.4.2 MVP`).
2. **Screen 2 — Dashboard / Yesterday's Report (`29:6781`)**: `Yesterday's Compliance Report`, `Audited` badge, `Sign Off` action, 4 KPI cards (`Total Events`, `Restorations`, `Non-Compliance`, `Inconclusive`), `Equipment Zones` compliance progress bars (`Dumbbell Rack Area`, `Secondary Dumbbells`, `Leg Press & Guided Squat`), and `Audit Ledger` table.
3. **Screen 3 — History (`29:6428`)**: `Compliance History` KPIs (`3,842` total, `2,980` restored `77.6%`, `584` non-compliant `15.2%`, `278` inconclusive `7.2%`), `Daily Activity Trend` stacked/grouped bar chart (`Oct 18`–`Oct 24`), `Inspection Keyframe` card (`99.1% Confidence`), `Daily Logs` table, and right-side Day Inspection panel.
4. **Screen 4 — Events and Evidence (`29:6149`)**: Filterable `Station ID #04 Events` table (`Restoration +5 Pts`, `Non-Compliant -3 Pts`, `Occluded 0 Pts`) paired with the right-hand Video Evidence Player (`CAM-01 East`, `Displaced -> Restored`, member badge, `Secondary Review`, `Confirm & Endorse`), plus interactive **3-Camera Live / Video Upload YOLOv8s Inference Runner**.
5. **Screen 5 — Add Gym Member (`29:5905`)**: Manual member entry with optional three-photo webcam/upload enrollment and roster actions to enroll, replace, upgrade, or delete face templates. Enrollment currently requires no operator key. A member can be saved without enrollment. The same member ID appears across camera recordings after independent face confirmation.
6. **Screen 7 — Settings (`29:5440`)**: `Equipment Rules & Policies` with `SEC 01 Grace Timers & Thresholds`, `SEC 03 Scoring Mode & Daily Digest`, and `SEC 02 Station State Criteria & Return Definitions`.
7. **Screen 10 — ROI (`29:5119`)**: `Operational ROI & Labor Reclamation` with interactive `Staff Intervention Time` slider (`1.0`–`8.0 min`, baseline `3.5 min`), `Hourly Wage` input (`$22.00/hr`), `Update Projection`, `Dumbbell Matrix` & `Heavy Plate Bays` compliance cards, 4 ROI KPIs (`Estimated Labor Cost Avoided`, `Staff Hours Saved`, `Restorations`, `Self-Restoration Rate`), `Labor Reclamation Progression` bar chart, and `Station Breakdown`.
8. **Screen 11 — Gym LED Display (`29:4988` & Full Screen `29:4753`)**: Live member standings display with `#01 GOLD LEADER / CHAMPION`, `#02 SILVER PODIUM`, `#03 BRONZE PODIUM`, and `CONTENDERS` leaderboard, switchable between standard and full-screen facility TV mode.

### FR-08: Pilot Acceptance & Ground-Truth Performance Validation (SOW Sections 11–12)
- Compute and expose via API and UI:
  - `Event Precision` = \( \frac{TP}{TP + FP} \)
  - `Event Recall` = \( \frac{TP}{TP + FN} \)
  - `Attribution Accuracy` = \( \frac{\text{Correctly Attributed Events}}{\text{Total Attributed Events}} \)
  - `False Attribution Rate` = \( \frac{\text{Wrongly Attributed Events}}{\text{Total Events}} \)
  - `INCONCLUSIVE Rate` = \( \frac{\text{INCONCLUSIVE Events}}{\text{Total Events}} \)

---

## 5. SOW Section-by-Section Traceability Matrix

| SOW Section | Title | Requirement Summary | Implemented Module / Artifact |
| :--- | :--- | :--- | :--- |
| **1–2** | Purpose & Project Overview | Validate `Detect -> State -> Transition -> Associate -> Event -> Score` workflow | `backend/app/cv/pipeline.py`, `backend/app/services/rule_engine.py` |
| **3** | MVP Scope Fixed Boundary | Strictly 3 camera views (`CAM_01`, `CAM_02`, `CAM_03`) and defined stations | `backend/app/db/seed.py`, `backend/app/api/routes/cameras.py` |
| **4** | From-Scratch Implementation | Clean-room FastAPI + PostgreSQL/SQLAlchemy + Next.js implementation | Entire repository `/home/waisf/Desktop/Allrack` |
| **5.1–5.2** | Person & Equipment Detection | Detect & track `Person`, `Dumbbell`, `Barbell`, `Leg Press`, `Smith Machine` | `backend/app/cv/detector.py`, `backend/app/cv/tracker.py` |
| **5.3–5.5** | State, Transitions & Restoration | Compliant/non-compliant states, between-set grace timer, restoration confirmation | `backend/app/cv/zones.py`, `backend/app/cv/state_machine.py` |
| **5.6–5.7** | Person & Responsibility Attribution | Use YuNet/SFace for enrolled member identity; retain HSV for body and camera continuity; distinguish offender from restorer | `backend/app/cv/face_service.py`, `backend/app/cv/attribution.py` |
| **5.8** | `INCONCLUSIVE` Handling | Zero automatic points/penalties when occluded or low attribution confidence | `backend/app/cv/attribution.py`, `backend/app/services/rule_engine.py` |
| **5.9** | Event Generation | Structured event records with timestamps, station, member, confidence, evidence | `backend/app/db/models.py`, `backend/app/api/routes/events.py` |
| **6** | Scoring, Rewards & Rules | Configurable positive points, demerits, incentive-only mode, grace rules | `backend/app/api/routes/rules.py`, `frontend/src/app/settings/page.tsx` |
| **7** | Admin / Management Dashboard | Web dashboard for compliance, events, rules, members, ROI, LED standings | `frontend/src/app/*` (all 9 Figma screens) |
| **8–9** | Camera Integration & Edge-First | RTSP stream + local video file processing with structured event output | `backend/app/cv/pipeline.py`, `backend/app/api/routes/cameras.py` |
| **10** | Event Evidence & Video Storage | Rolling clip buffer & annotated keyframe capture per event | `backend/app/cv/evidence.py` |
| **11–12** | Pilot & Performance Validation | Precision, Recall, Attribution Accuracy, False Attribution, `INCONCLUSIVE` Rate | `backend/app/services/evaluator.py`, `backend/app/api/routes/analytics.py` |
| **20–24** | Milestones, Handover & Docs | Source code, DB schema, Docker setup, API docs, CV weights & test suite | `docker-compose.yml`, `requirements/SRS_AND_SOW_TRACEABILITY.md`, `backend/tests/` |
