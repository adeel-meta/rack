import asyncio
import httpx
import pytest

from app.cv.attribution import AttributionEngine
from app.cv.detector import AllRackDetector, Detection
from app.cv.state_machine import StationStateMachine
from app.cv.tracker import MultiCameraTracker
from app.cv.tracker import TrackedObject
from app.main import app, lifespan


def test_yolov8s_checkpoint_verification():
    """Verify trained model ALL_Rack_YOLOv8s_baselineB.pt classes and validation metrics."""
    detector = AllRackDetector()
    meta = detector.checkpoint_metadata
    assert meta["exists"] is True
    assert meta["nc"] == 5
    assert meta["names"] == {
        0: "Barbell",
        1: "Dumbbell",
        2: "Leg Press",
        3: "Person",
        4: "Smith Machine",
    }
    assert meta["metrics"]["precision"] == pytest.approx(0.96707, rel=1e-4)
    assert meta["metrics"]["recall"] == pytest.approx(0.93079, rel=1e-4)
    assert meta["metrics"]["mAP50"] == pytest.approx(0.97436, rel=1e-4)
    assert meta["metrics"]["mAP50_95"] == pytest.approx(0.90223, rel=1e-4)


def test_state_machine_between_set_grace_and_restoration():
    """Verify SOW Section 5.5 between-set grace period prevents false violations and detects restoration."""
    zones = {
        "rack_home_polygon": [[0.10, 0.40], [0.80, 0.40], [0.80, 0.75], [0.10, 0.75]],
        "active_use_polygon": [[0.05, 0.15], [0.95, 0.15], [0.95, 0.95], [0.05, 0.95]],
        "walk_away_boundary": [[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98]],
    }
    tracker = MultiCameraTracker()
    fsm = StationStateMachine(
        station_id="STA_01",
        polygon_zones=zones,
        grace_period_sec=180,
        displacement_window_sec=300,
        restoration_confirm_frames=2,
    )

    # 1. Dumbbell displaced on floor while Alex is working out -> IN_USE
    tracks_1 = tracker.update(
        "CAM_01",
        [
            Detection(1, "Dumbbell", 0.96, (0.45, 0.82, 0.55, 0.90)),
            Detection(3, "Person", 0.97, (0.40, 0.30, 0.60, 0.88), appearance_hist=[0.35, 0.45, 0.20]),
        ],
    )
    r1 = fsm.step(tracks_1, timestamp_sec=10.0)
    assert r1.current_state == "IN_USE"

    # 2. Person steps out briefly between sets (45s elapsed < 180s grace) -> BETWEEN_SETS_GRACE (no violation)
    tracks_2 = tracker.update(
        "CAM_01",
        [Detection(1, "Dumbbell", 0.96, (0.45, 0.82, 0.55, 0.90))],
    )
    r2 = fsm.step(tracks_2, timestamp_sec=55.0)
    assert r2.current_state == "BETWEEN_SETS_GRACE"
    assert r2.event_trigger is None

    # 3. Equipment returned to rack_home_polygon for 2 confirmation frames -> RESTORED
    tracks_3 = tracker.update(
        "CAM_01",
        [
            Detection(1, "Dumbbell", 0.98, (0.30, 0.50, 0.40, 0.60)),
            Detection(3, "Person", 0.98, (0.32, 0.25, 0.52, 0.82), appearance_hist=[0.35, 0.45, 0.20]),
        ],
    )
    r3_a = fsm.step(tracks_3, timestamp_sec=70.0)
    assert r3_a.transition_occurred is False
    r3_b = fsm.step(tracks_3, timestamp_sec=71.0)
    assert r3_b.transition_occurred is True
    assert r3_b.event_trigger == "RESTORED"


def test_calibrated_station_requires_observed_departure_and_stable_return():
    zones = {
        "calibrated": True,
        "rack_home_polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
        "floor_drop_polygon": [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]],
        "active_use_polygon": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
    }
    fsm = StationStateMachine("STA_01", zones, restoration_confirm_frames=3)
    def weight(x, y, track_id=1):
        return TrackedObject(track_id, 1, "Dumbbell", (x-.02, y-.02, x+.02, y+.02), .95, "CAM_01")

    assert fsm.step([weight(.7, .7)], 0).event_trigger is None
    assert fsm.step([weight(.25, .25)], 1).event_trigger is None
    assert fsm.step([weight(.25, .25)], 2).event_trigger is None
    assert fsm.step([weight(.7, .7)], 3).event_trigger is None
    assert fsm.step([weight(.7, .7)], 4).current_state == "BETWEEN_SETS_GRACE"
    assert fsm.step([weight(.25, .25)], 5).event_trigger is None
    assert fsm.step([weight(.25, .25)], 6).event_trigger is None
    assert fsm.step([weight(.25, .25)], 7).event_trigger == "RESTORED"


def test_inconclusive_gate_on_crowding_and_occlusion():
    """Verify SOW Section 5.8 INCONCLUSIVE gate awards 0 points when occluded or crowded."""
    engine = AttributionEngine(min_state_confidence=0.70, min_attribution_margin=0.20,
                               auto_score_enabled=True)
    tracker = MultiCameraTracker()
    roster = [
        {"id": "MEM-1084", "short_name": "Alex M.", "member_number": "#1084"},
        {"id": "MEM-0942", "short_name": "Jordan K.", "member_number": "#0942"},
    ]
    tracks = tracker.update(
        "CAM_02",
        [
            Detection(3, "Person", 0.84, (0.30, 0.26, 0.50, 0.84), appearance_hist=[0.35, 0.45, 0.20]),
            Detection(3, "Person", 0.81, (0.34, 0.28, 0.54, 0.85), appearance_hist=[0.25, 0.55, 0.20]),
        ],
        checked_in_roster=roster,
    )
    tracks[0].member_id = "MEM-1084"
    tracks[0].verification_state = "VERIFIED"
    tracks[0].match_score = 0.94
    tracks[0].second_best_score = 0.90
    tracks[1].member_id = "MEM-0942"
    tracks[1].verification_state = "VERIFIED"
    from app.cv.state_machine import StateTransitionResult

    transition = StateTransitionResult(
        station_id="STA_02",
        previous_state="IN_USE",
        current_state="RESTORED",
        transition_occurred=True,
        event_trigger="RESTORED",
        event_type="Rerack Restoration",
        transition_summary="Displaced → Restored",
        creator_track=tracks[0],
        restorer_track=tracks[0],
        nearby_person_tracks=tracks,
        state_confidence=0.88,
        occluded=False,
    )
    decision = engine.evaluate(transition, {m["id"]: m for m in roster})
    assert decision.attribution_status == "INCONCLUSIVE"
    assert decision.outcome_category == "INCONCLUSIVE"
    assert decision.attributed_member_id is None
    assert "Identity margin" in decision.inconclusive_reason


def test_api_endpoints_and_sow_boundaries():
    """Verify all FastAPI endpoints, SOW 3-camera fixed boundary, and scenario simulations."""

    async def _run():
        async with lifespan(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Fixed 3-Camera Boundary check
                cams = (await client.get("/api/cameras")).json()
                assert [c["id"] for c in cams] == ["CAM_01", "CAM_02", "CAM_03"]

                bad_cam = await client.patch("/api/cameras/CAM_04", json={"status": "ONLINE"})
                assert bad_cam.status_code == 400

                # 2. Dashboard, History, Standings, ROI, Settings
                assert (await client.get("/api/dashboard/summary")).status_code == 200
                assert (await client.get("/api/dashboard/history")).status_code == 200
                assert (await client.get("/api/standings")).status_code == 200
                assert (await client.get("/api/roi")).status_code == 200
                assert (await client.get("/api/settings/policy")).status_code == 200

                # 3. Simulate Occluded INCONCLUSIVE scenario -> verify 0 points awarded
                inc_res = (
                    await client.post(
                        "/api/cv/simulate-scenario",
                        json={
                            "camera_id": "CAM_02",
                            "station_id": "STA_02",
                            "scenario_type": "OCCLUDED_INCONCLUSIVE",
                        },
                    )
                ).json()
                assert inc_res["generated_event"]["outcome_category"] == "INCONCLUSIVE"
                assert inc_res["generated_event"]["points_delta"] == 0

                # 4. Pilot validation metrics (SOW Section 12)
                pilot_res = (await client.get("/api/analytics/pilot-validation")).json()
                s12 = pilot_res["sow_section_12_metrics"]
                assert "event_precision" in s12
                assert "event_recall" in s12
                assert "attribution_accuracy" in s12
                assert "false_attribution_rate" in s12
                assert "inconclusive_rate" in s12

                # 5. Offline Video Testing Pipeline (Staged CCTV Sample Videos)
                samples = (await client.get("/api/cv/sample-videos")).json()
                assert len(samples) == 3
                assert all(s["exists"] for s in samples)

    asyncio.run(_run())
