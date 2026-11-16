from pathlib import Path
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import (
    Camera,
    ComplianceEvent,
    DailyComplianceLog,
    Member,
    MemberPointTransaction,
    RoiConfig,
    RuleConfig,
    Station,
    SystemPolicy,
)


def _ensure_sample_snapshots():
    snap_dir = Path(settings.media_dir) / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    samples = [
        (
            "evt_01.svg",
            "CAM-01 East • Dumbbell Rack Area",
            "Rerack Restoration (+5 Pts)",
            "Alex Miller (#1084) • Conf: 99.1%",
            "#006a63",
            "Dumbbell [0.97]",
        ),
        (
            "evt_02.svg",
            "CAM-03 North • Leg Press / Squat",
            "Plate Removal (+5 Pts)",
            "Jordan K. (#0942) • Conf: 96.4%",
            "#006a63",
            "Leg Press [0.96]",
        ),
        (
            "evt_03.svg",
            "CAM-02 West • Secondary Dumbbells",
            "Rack Abandonment (-3 Pts)",
            "Sam T. (#1520) • Conf: 93.8%",
            "#ba1a1a",
            "Dumbbell Displaced [0.94]",
        ),
        (
            "evt_04.svg",
            "CAM-02 West • Secondary Dumbbells",
            "Occluded Interaction (0 Pts • INCONCLUSIVE)",
            "Unattributed • Multi-person Occlusion",
            "#737686",
            "Person Occluded [0.58]",
        ),
        (
            "evt_05.svg",
            "CAM-03 North • Leg Press / Squat",
            "Pin Standardization (+5 Pts)",
            "Taylor B. (#0412) • Conf: 95.2%",
            "#006a63",
            "Smith Machine [0.95]",
        ),
        (
            "evt_06.svg",
            "CAM-01 East • Dumbbell Rack Area",
            "Rerack Restoration (+5 Pts)",
            "Casey D. (#2190) • Conf: 97.5%",
            "#006a63",
            "Dumbbell [0.98]",
        ),
    ]

    for filename, cam_label, title, sub, accent, box_label in samples:
        target = snap_dir / filename
        if not target.exists():
            svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450" viewBox="0 0 800 450">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0b1c30"/>
      <stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
  </defs>
  <rect width="800" height="450" fill="url(#bg)"/>
  <g stroke="#334155" stroke-width="1" opacity="0.35">
    <line x1="0" y1="90" x2="800" y2="90"/>
    <line x1="0" y1="180" x2="800" y2="180"/>
    <line x1="0" y1="270" x2="800" y2="270"/>
    <line x1="0" y1="360" x2="800" y2="360"/>
    <line x1="160" y1="0" x2="160" y2="450"/>
    <line x1="320" y1="0" x2="320" y2="450"/>
    <line x1="480" y1="0" x2="480" y2="450"/>
    <line x1="640" y1="0" x2="640" y2="450"/>
  </g>
  <!-- Rack Home Polygon Zone -->
  <polygon points="110,230 460,210 480,350 95,365" fill="{accent}" fill-opacity="0.16" stroke="{accent}" stroke-width="2.5" stroke-dasharray="8,4"/>
  <text x="120" y="252" fill="#ffffff" font-family="sans-serif" font-size="12" font-weight="bold">ZONE: RACK_HOME_POLYGON</text>
  <!-- Equipment Bounding Box -->
  <rect x="210" y="265" width="145" height="68" fill="none" stroke="#4edea3" stroke-width="2.5" rx="4"/>
  <rect x="210" y="243" width="145" height="22" fill="#4edea3" rx="3"/>
  <text x="218" y="258" fill="#0b1c30" font-family="sans-serif" font-size="12" font-weight="bold">{box_label}</text>
  <!-- Person Bounding Box -->
  <rect x="440" y="105" width="165" height="285" fill="none" stroke="#004ac6" stroke-width="2.5" rx="6"/>
  <rect x="440" y="81" width="190" height="24" fill="#004ac6" rx="4"/>
  <text x="448" y="97" fill="#ffffff" font-family="sans-serif" font-size="12" font-weight="bold">Person [Track #04] • ReID Match</text>
  <!-- HUD Header -->
  <rect x="20" y="18" width="760" height="44" rx="8" fill="#0b1c30" fill-opacity="0.82" stroke="#334155"/>
  <circle cx="42" cy="40" r="6" fill="#4edea3"/>
  <text x="58" y="45" fill="#ffffff" font-family="monospace" font-size="14" font-weight="bold">{cam_label}</text>
  <text x="520" y="45" fill="#adc6ff" font-family="monospace" font-size="13">YOLOv8s (ALL_Rack_baselineB.pt)</text>
  <!-- HUD Footer -->
  <rect x="20" y="388" width="760" height="46" rx="8" fill="#0b1c30" fill-opacity="0.88" stroke="#334155"/>
  <text x="38" y="415" fill="#4edea3" font-family="sans-serif" font-size="14" font-weight="bold">{title}</text>
  <text x="430" y="415" fill="#e2e8f0" font-family="sans-serif" font-size="13">{sub}</text>
</svg>"""
            target.write_text(svg, encoding="utf-8")


def seed_initial_data(db: Session) -> None:
    """Idempotently seed the 3 MVP cameras, stations, members, events, logs, rules, and ROI."""
    _ensure_sample_snapshots()

    if db.query(Camera).count() == 0:
        cameras = [
            Camera(
                id="CAM_01",
                name="CAM-01 East • Dumbbell Rack Area",
                sow_view_label="Camera View 1 — Dumbbell Rack Area",
                location_zone="Dumbbell Rack Area",
                rtsp_url="rtsp://192.168.1.101:554/stream1",
                status="ONLINE",
                fps=30.0,
                resolution="1920x1080",
                monitored_classes=["Dumbbell", "Person", "Barbell"],
            ),
            Camera(
                id="CAM_02",
                name="CAM-02 West • Secondary Dumbbells",
                sow_view_label="Camera View 2 — Secondary Dumbbell Rack Area / Secondary View",
                location_zone="Secondary Dumbbells",
                rtsp_url="rtsp://192.168.1.102:554/stream1",
                status="ONLINE",
                fps=30.0,
                resolution="1920x1080",
                monitored_classes=["Dumbbell", "Person"],
            ),
            Camera(
                id="CAM_03",
                name="CAM-03 North • Leg Press & Guided Squat",
                sow_view_label="Camera View 3 — Leg Press + Guided Squat Machine Area",
                location_zone="Leg Press & Guided Squat",
                rtsp_url="rtsp://192.168.1.103:554/stream1",
                status="ONLINE",
                fps=30.0,
                resolution="1920x1080",
                monitored_classes=["Leg Press", "Smith Machine", "Barbell", "Person"],
            ),
        ]
        db.add_all(cameras)
        db.flush()

    if db.query(Station).count() == 0:
        stations = [
            Station(
                id="STA_01",
                code="STA-A1",
                name="Dumbbell Rack Area",
                sector_label="Station Area A: Dumbbell Racks",
                camera_id="CAM_01",
                equipment_type="Dumbbell",
                current_state="COMPLIANT",
                compliance_rate=92.0,
                grace_period_sec=180,
                displacement_window_sec=300,
                non_compliant_description="Dumbbells left on rubber floor runner or outside designated tier past 180s grace window.",
                restoration_description="Dumbbells returned to designated two-tier cradle slot and verified stable for >=15 frames.",
                polygon_zones={
                    "rack_home_polygon": [[0.10, 0.45], [0.85, 0.45], [0.88, 0.78], [0.08, 0.78]],
                    "active_use_polygon": [[0.05, 0.20], [0.95, 0.20], [0.95, 0.95], [0.05, 0.95]],
                    "walk_away_boundary": [[0.02, 0.05], [0.98, 0.05], [0.98, 0.98], [0.02, 0.98]],
                },
                last_interactor_member_id="MEM-1084",
            ),
            Station(
                id="STA_02",
                code="STA-A2",
                name="Secondary Dumbbells",
                sector_label="Station Area C: Secondary Dumbbell & Accessory Zone",
                camera_id="CAM_02",
                equipment_type="Dumbbell",
                current_state="COMPLIANT",
                compliance_rate=88.0,
                grace_period_sec=180,
                displacement_window_sec=300,
                non_compliant_description="Dumbbells or accessory handles dropped on rubber center runner floor past 180s grace.",
                restoration_description="Equipment returned to designated secondary rack or perimeter shelf tray.",
                polygon_zones={
                    "rack_home_polygon": [[0.12, 0.40], [0.82, 0.40], [0.85, 0.75], [0.10, 0.75]],
                    "active_use_polygon": [[0.05, 0.15], [0.95, 0.15], [0.95, 0.92], [0.05, 0.92]],
                    "walk_away_boundary": [[0.02, 0.05], [0.98, 0.05], [0.98, 0.98], [0.02, 0.98]],
                },
                last_interactor_member_id="MEM-1520",
            ),
            Station(
                id="STA_03",
                code="STA-B1",
                name="Leg Press & Guided Squat",
                sector_label="Station Area B: Leg Press & Squat",
                camera_id="CAM_03",
                equipment_type="Leg Press / Smith Machine",
                current_state="COMPLIANT",
                compliance_rate=95.0,
                grace_period_sec=180,
                displacement_window_sec=300,
                non_compliant_description="45lb plates or barbell left loaded on Leg Press / Guided Squat sleeves after member exits station boundary.",
                restoration_description="Plates unloaded from sleeves and returned to storage horns; guide bar locked on safety catches.",
                polygon_zones={
                    "rack_home_polygon": [[0.15, 0.30], [0.85, 0.30], [0.88, 0.82], [0.12, 0.82]],
                    "active_use_polygon": [[0.08, 0.15], [0.92, 0.15], [0.92, 0.94], [0.08, 0.94]],
                    "walk_away_boundary": [[0.02, 0.05], [0.98, 0.05], [0.98, 0.98], [0.02, 0.98]],
                },
                last_interactor_member_id="MEM-0942",
            ),
        ]
        db.add_all(stations)
        db.flush()

    if db.query(Member).count() == 0:
        members = [
            Member(
                id="MEM-1084",
                member_number="#1084",
                full_name="Alex Miller",
                short_name="Alex M.",
                initials="AM",
                email="alex.miller@apexfitness.com",
                phone="(555) 234-1084",
                account_state="Active",
                points=120,
                restorations_count=24,
                violations_count=0,
                rerack_rate=99.4,
                streak_days=12,
                rank_delta="P1 PACE",
                appearance_signature={},
            ),
            Member(
                id="MEM-0942",
                member_number="#0942",
                full_name="Jordan Keller",
                short_name="Jordan K.",
                initials="JK",
                email="jordan.keller@apexfitness.com",
                phone="(555) 234-0942",
                account_state="Active",
                points=105,
                restorations_count=21,
                violations_count=1,
                rerack_rate=95.5,
                streak_days=7,
                rank_delta="▲ +1 Rank",
                appearance_signature={},
            ),
            Member(
                id="MEM-0412",
                member_number="#0412",
                full_name="Taylor Brooks",
                short_name="Taylor B.",
                initials="TB",
                email="taylor.brooks@apexfitness.com",
                phone="(555) 234-0412",
                account_state="Active",
                points=95,
                restorations_count=19,
                violations_count=1,
                rerack_rate=95.0,
                streak_days=5,
                rank_delta="━ Steady",
                appearance_signature={},
            ),
            Member(
                id="MEM-2190",
                member_number="#2190",
                full_name="Casey Dawson",
                short_name="Casey D.",
                initials="CD",
                email="casey.dawson@apexfitness.com",
                phone="(555) 234-2190",
                account_state="Active",
                points=85,
                restorations_count=17,
                violations_count=1,
                rerack_rate=94.4,
                streak_days=4,
                rank_delta="▲ +1 Rank",
                appearance_signature={},
            ),
            Member(
                id="MEM-1305",
                member_number="#1305",
                full_name="Morgan Silva",
                short_name="Morgan S.",
                initials="MS",
                email="morgan.silva@apexfitness.com",
                phone="(555) 234-1305",
                account_state="Active",
                points=75,
                restorations_count=15,
                violations_count=1,
                rerack_rate=93.8,
                streak_days=3,
                rank_delta="━ Steady",
                appearance_signature={},
            ),
            Member(
                id="MEM-1418",
                member_number="#1418",
                full_name="Riley Walsh",
                short_name="Riley W.",
                initials="RW",
                email="riley.walsh@apexfitness.com",
                phone="(555) 234-1418",
                account_state="Active",
                points=65,
                restorations_count=13,
                violations_count=1,
                rerack_rate=92.9,
                streak_days=3,
                rank_delta="━ Steady",
                appearance_signature={},
            ),
            Member(
                id="MEM-1520",
                member_number="#1520",
                full_name="Sam Turner",
                short_name="Sam T.",
                initials="ST",
                email="sam.turner@apexfitness.com",
                phone="(555) 234-1520",
                account_state="Active",
                points=60,
                restorations_count=12,
                violations_count=3,
                rerack_rate=80.0,
                streak_days=1,
                rank_delta="▼ -1 Rank",
                appearance_signature={},
            ),
            Member(
                id="MEM-1604",
                member_number="#1604",
                full_name="Jamie Patel",
                short_name="Jamie P.",
                initials="JP",
                email="jamie.patel@apexfitness.com",
                phone="(555) 234-1604",
                account_state="Active",
                points=55,
                restorations_count=11,
                violations_count=1,
                rerack_rate=91.7,
                streak_days=2,
                rank_delta="━ Steady",
                appearance_signature={},
            ),
            Member(
                id="MEM-1711",
                member_number="#1711",
                full_name="Dana Reynolds",
                short_name="Dana R.",
                initials="DR",
                email="dana.reynolds@apexfitness.com",
                phone="(555) 234-1711",
                account_state="Active",
                points=50,
                restorations_count=10,
                violations_count=1,
                rerack_rate=90.9,
                streak_days=2,
                rank_delta="━ Steady",
                appearance_signature={},
            ),
            Member(
                id="MEM-1822",
                member_number="#1822",
                full_name="Chris Lindqvist",
                short_name="Chris L.",
                initials="CL",
                email="chris.l@apexfitness.com",
                phone="(555) 234-1822",
                account_state="Active",
                points=45,
                restorations_count=9,
                violations_count=1,
                rerack_rate=90.0,
                streak_days=1,
                rank_delta="━ Steady",
                appearance_signature={},
            ),
        ]
        db.add_all(members)
        db.flush()

    if db.query(RuleConfig).count() == 0:
        rules = [
            RuleConfig(
                id="RULE_01",
                name="Dumbbell Rack Restoration Credit",
                station_area="Station Area A: Dumbbell Racks",
                equipment_type="Dumbbell",
                event_trigger="RESTORED",
                outcome_type="POSITIVE_POINTS",
                points_delta=5,
                require_verified_member=True,
                min_confidence=0.70,
                grace_period_sec=180,
                non_compliant_condition="Dumbbells left on rubber floor runner past 180s grace window or member walk-away.",
                restoration_condition="Dumbbells returned to designated rack cradle slot and verified stable for >=15 frames.",
                is_active=True,
            ),
            RuleConfig(
                id="RULE_02",
                name="Leg Press & Guided Squat Restoration Credit",
                station_area="Station Area B: Leg Press & Squat",
                equipment_type="Leg Press / Smith Machine",
                event_trigger="RESTORED",
                outcome_type="POSITIVE_POINTS",
                points_delta=5,
                require_verified_member=True,
                min_confidence=0.70,
                grace_period_sec=180,
                non_compliant_condition="Plates or barbell left loaded on sleeves after member exits station boundary past 180s.",
                restoration_condition="Plates unloaded to storage horns and Smith Machine safety catch returned to compliant height.",
                is_active=True,
            ),
            RuleConfig(
                id="RULE_03",
                name="Secondary Dumbbell & Accessory Return",
                station_area="Station Area C: Secondary Dumbbell & Accessory Zone",
                equipment_type="Dumbbell",
                event_trigger="RESTORED",
                outcome_type="POSITIVE_POINTS",
                points_delta=2,
                require_verified_member=True,
                min_confidence=0.70,
                grace_period_sec=180,
                non_compliant_condition="Stirrup handles, dumbbells, or attachments dropped on rubber center runner floor past 180s grace.",
                restoration_condition="Accessories and secondary dumbbells returned to designated perimeter wall rack or shelf tray.",
                is_active=True,
            ),
            RuleConfig(
                id="RULE_04",
                name="Equipment Abandonment Demerit",
                station_area="All Monitored MVP Zones",
                equipment_type="All",
                event_trigger="NON_COMPLIANT",
                outcome_type="PENALTY_DEMERIT",
                points_delta=-3,
                require_verified_member=True,
                min_confidence=0.75,
                grace_period_sec=180,
                non_compliant_condition="Verified member abandons un-racked equipment beyond grace timer and walk-away boundary.",
                restoration_condition="N/A (Violation Trigger)",
                is_active=True,
            ),
            RuleConfig(
                id="RULE_05",
                name="Occluded / Ambiguous Attribution Safeguard (SOW 5.8)",
                station_area="All Monitored MVP Zones",
                equipment_type="All",
                event_trigger="INCONCLUSIVE",
                outcome_type="INCONCLUSIVE_HOLD",
                points_delta=0,
                require_verified_member=False,
                min_confidence=0.0,
                grace_period_sec=180,
                non_compliant_condition="Confidence < 0.70 or multi-person overlap margin < 0.20.",
                restoration_condition="Zero automatic points or penalties; queued for operator review.",
                is_active=True,
            ),
        ]
        db.add_all(rules)
        db.flush()

    if db.query(SystemPolicy).count() == 0:
        db.add(
            SystemPolicy(
                id="DEFAULT_POLICY",
                equipment_grace_timer_sec=180,
                displacement_window_sec=300,
                scoring_mode="Incentive-Only",
                daily_digest_recipients="ops@apexfitness.com, gm@apexfitness.com",
                digest_schedule_time="06:00 AM",
                min_state_confidence=0.70,
                min_attribution_margin=0.20,
                sign_off_status="Audited",
            )
        )
        db.flush()

    if db.query(ComplianceEvent).count() == 0:
        events = [
            ComplianceEvent(
                id="EVT-2401",
                camera_id="CAM_01",
                station_id="STA_01",
                station_name="Dumbbell Rack Area",
                event_type="Rerack Restoration",
                outcome_category="RESTORED",
                status_badge="Restored",
                transition_summary="Displaced → Restored",
                offender_member_id="MEM-1084",
                restorer_member_id="MEM-1084",
                attributed_member_id="MEM-1084",
                attributed_member_name="Alex M.",
                attributed_member_number="#1084",
                attribution_status="CONFIRMED",
                confidence=0.991,
                attribution_margin=0.62,
                points_delta=5,
                rule_id="RULE_01",
                snapshot_url="/media/snapshots/evt_01.svg",
                clip_duration_sec=12,
                audit_date="Oct 24, 2024",
                display_time="22:41",
                endorsed_by_admin=True,
                event_metadata={
                    "camera_label": "CAM-01 East • 18:42:10 EDT",
                    "member_full_name": "Alex Miller (#1084)",
                    "detected_classes": ["Dumbbell", "Person"],
                    "self_restoration": True,
                },
            ),
            ComplianceEvent(
                id="EVT-2402",
                camera_id="CAM_03",
                station_id="STA_03",
                station_name="Leg Press / Squat",
                event_type="Plate Removal",
                outcome_category="RESTORED",
                status_badge="Restored",
                transition_summary="Loaded → Unloaded & Racked",
                offender_member_id="MEM-0942",
                restorer_member_id="MEM-0942",
                attributed_member_id="MEM-0942",
                attributed_member_name="Jordan K.",
                attributed_member_number="#0942",
                attribution_status="CONFIRMED",
                confidence=0.964,
                attribution_margin=0.51,
                points_delta=5,
                rule_id="RULE_02",
                snapshot_url="/media/snapshots/evt_02.svg",
                clip_duration_sec=14,
                audit_date="Oct 24, 2024",
                display_time="21:18",
                endorsed_by_admin=True,
                event_metadata={
                    "camera_label": "CAM-03 North • 21:18:05 EDT",
                    "member_full_name": "Jordan Keller (#0942)",
                    "detected_classes": ["Leg Press", "Barbell", "Person"],
                    "self_restoration": True,
                },
            ),
            ComplianceEvent(
                id="EVT-2403",
                camera_id="CAM_02",
                station_id="STA_02",
                station_name="Secondary Dumbbells",
                event_type="Rack Abandonment",
                outcome_category="NON_COMPLIANT",
                status_badge="Non-Compliant",
                transition_summary="In-Use → Abandoned (>180s Grace)",
                offender_member_id="MEM-1520",
                restorer_member_id=None,
                attributed_member_id="MEM-1520",
                attributed_member_name="Sam T.",
                attributed_member_number="#1520",
                attribution_status="CONFIRMED",
                confidence=0.938,
                attribution_margin=0.44,
                points_delta=-3,
                rule_id="RULE_04",
                snapshot_url="/media/snapshots/evt_03.svg",
                clip_duration_sec=15,
                audit_date="Oct 24, 2024",
                display_time="18:52",
                endorsed_by_admin=False,
                event_metadata={
                    "camera_label": "CAM-02 West • 18:52:11 EDT",
                    "member_full_name": "Sam Turner (#1520)",
                    "detected_classes": ["Dumbbell", "Person"],
                    "self_restoration": False,
                },
            ),
            ComplianceEvent(
                id="EVT-2404",
                camera_id="CAM_02",
                station_id="STA_02",
                station_name="Secondary Dumbbells",
                event_type="Occluded Interaction",
                outcome_category="INCONCLUSIVE",
                status_badge="Inconclusive",
                transition_summary="Occluded → Zero Score (SOW 5.8)",
                offender_member_id=None,
                restorer_member_id=None,
                attributed_member_id=None,
                attributed_member_name="Unattributed",
                attributed_member_number=None,
                attribution_status="INCONCLUSIVE",
                confidence=0.582,
                attribution_margin=0.09,
                points_delta=0,
                rule_id="RULE_05",
                snapshot_url="/media/snapshots/evt_04.svg",
                clip_duration_sec=10,
                audit_date="Oct 24, 2024",
                display_time="18:24",
                endorsed_by_admin=False,
                event_metadata={
                    "camera_label": "CAM-02 West • 18:24:44 EDT",
                    "member_full_name": "Unknown (Multi-person Occlusion)",
                    "detected_classes": ["Dumbbell", "Person"],
                    "inconclusive_reason": "Camera occlusion & multi-person overlap margin (0.09 < 0.20 threshold)",
                },
            ),
            ComplianceEvent(
                id="EVT-2405",
                camera_id="CAM_03",
                station_id="STA_03",
                station_name="Leg Press / Squat",
                event_type="Pin Standardization",
                outcome_category="RESTORED",
                status_badge="Restored",
                transition_summary="Displaced → Restored",
                offender_member_id="MEM-0412",
                restorer_member_id="MEM-0412",
                attributed_member_id="MEM-0412",
                attributed_member_name="Taylor B.",
                attributed_member_number="#0412",
                attribution_status="CONFIRMED",
                confidence=0.952,
                attribution_margin=0.49,
                points_delta=5,
                rule_id="RULE_02",
                snapshot_url="/media/snapshots/evt_05.svg",
                clip_duration_sec=11,
                audit_date="Oct 24, 2024",
                display_time="16:05",
                endorsed_by_admin=True,
                event_metadata={
                    "camera_label": "CAM-03 North • 16:05:19 EDT",
                    "member_full_name": "Taylor Brooks (#0412)",
                    "detected_classes": ["Smith Machine", "Person"],
                    "self_restoration": True,
                },
            ),
            ComplianceEvent(
                id="EVT-2406",
                camera_id="CAM_01",
                station_id="STA_01",
                station_name="Dumbbell Rack Area",
                event_type="Rerack Restoration",
                outcome_category="RESTORED",
                status_badge="Restored",
                transition_summary="Displaced → Restored",
                offender_member_id="MEM-1520",
                restorer_member_id="MEM-2190",
                attributed_member_id="MEM-2190",
                attributed_member_name="Casey D.",
                attributed_member_number="#2190",
                attribution_status="CONFIRMED",
                confidence=0.975,
                attribution_margin=0.55,
                points_delta=5,
                rule_id="RULE_01",
                snapshot_url="/media/snapshots/evt_06.svg",
                clip_duration_sec=12,
                audit_date="Oct 24, 2024",
                display_time="14:42",
                endorsed_by_admin=True,
                event_metadata={
                    "camera_label": "CAM-01 East • 14:42:30 EDT",
                    "member_full_name": "Casey Dawson (#2190)",
                    "detected_classes": ["Dumbbell", "Person"],
                    "self_restoration": False,
                    "good_samaritan_restoration": True,
                },
            ),
        ]
        db.add_all(events)
        db.flush()

    if db.query(DailyComplianceLog).count() == 0:
        logs = [
            DailyComplianceLog(
                id="LOG-1024",
                date_label="Oct 24, 2024",
                short_label="Oct 24",
                total_events=568,
                restorations=448,
                issues=82,
                inconclusive=38,
                compliance_rate=78.9,
                status="Review",
            ),
            DailyComplianceLog(
                id="LOG-1023",
                date_label="Oct 23, 2024",
                short_label="Oct 23",
                total_events=542,
                restorations=422,
                issues=80,
                inconclusive=40,
                compliance_rate=77.8,
                status="Finalized",
            ),
            DailyComplianceLog(
                id="LOG-1022",
                date_label="Oct 22, 2024",
                short_label="Oct 22",
                total_events=574,
                restorations=456,
                issues=84,
                inconclusive=34,
                compliance_rate=79.4,
                status="Finalized",
            ),
            DailyComplianceLog(
                id="LOG-1021",
                date_label="Oct 21, 2024",
                short_label="Oct 21",
                total_events=521,
                restorations=398,
                issues=86,
                inconclusive=37,
                compliance_rate=76.4,
                status="Finalized",
            ),
            DailyComplianceLog(
                id="LOG-1020",
                date_label="Oct 20, 2024",
                short_label="Oct 20",
                total_events=559,
                restorations=436,
                issues=81,
                inconclusive=42,
                compliance_rate=78.0,
                status="Finalized",
            ),
            DailyComplianceLog(
                id="LOG-1019",
                date_label="Oct 19, 2024",
                short_label="Oct 19",
                total_events=512,
                restorations=388,
                issues=83,
                inconclusive=41,
                compliance_rate=75.8,
                status="Finalized",
            ),
            DailyComplianceLog(
                id="LOG-1018",
                date_label="Oct 18, 2024",
                short_label="Oct 18",
                total_events=566,
                restorations=432,
                issues=88,
                inconclusive=46,
                compliance_rate=76.3,
                status="Finalized",
            ),
        ]
        db.add_all(logs)
        db.flush()

    if db.query(RoiConfig).count() == 0:
        db.add(
            RoiConfig(
                id="DEFAULT_ROI",
                staff_intervention_minutes=3.5,
                hourly_wage_usd=22.0,
                dumbbell_matrix_compliance=82.4,
                dumbbell_monthly_reracks=1728,
                heavy_plate_compliance=71.8,
                total_restorations_mtd=2980,
                self_restoration_rate=77.6,
                dumbbell_share_pct=58.0,
                plate_share_pct=42.0,
                monthly_progression=[
                    {"month": "August", "savings_usd": 1940, "hours_saved": 88.2},
                    {"month": "September", "savings_usd": 2810, "hours_saved": 127.7},
                    {"month": "October (MTD)", "savings_usd": 3824, "hours_saved": 173.8},
                ],
            )
        )
        db.flush()

    if db.query(MemberPointTransaction).count() == 0:
        initial_txs = [
            MemberPointTransaction(
                id="TX-INIT-1084",
                member_id="MEM-1084",
                event_id="EVT-2401",
                rule_id="RULE_01",
                points_delta=5,
                balance_after=120,
                reason="Rerack Restoration at Dumbbell Rack Area",
            ),
            MemberPointTransaction(
                id="TX-INIT-0942",
                member_id="MEM-0942",
                event_id="EVT-2402",
                rule_id="RULE_02",
                points_delta=5,
                balance_after=105,
                reason="Plate Removal at Leg Press & Guided Squat",
            ),
            MemberPointTransaction(
                id="TX-INIT-1520",
                member_id="MEM-1520",
                event_id="EVT-2403",
                rule_id="RULE_04",
                points_delta=-3,
                balance_after=60,
                reason="Rack Abandonment at Secondary Dumbbells",
            ),
            MemberPointTransaction(
                id="TX-INIT-0412",
                member_id="MEM-0412",
                event_id="EVT-2405",
                rule_id="RULE_02",
                points_delta=5,
                balance_after=95,
                reason="Pin Standardization at Leg Press & Guided Squat",
            ),
            MemberPointTransaction(
                id="TX-INIT-2190",
                member_id="MEM-2190",
                event_id="EVT-2406",
                rule_id="RULE_01",
                points_delta=5,
                balance_after=85,
                reason="Good-Samaritan Rerack Restoration at Dumbbell Rack Area",
            ),
        ]
        db.add_all(initial_txs)
        db.flush()

    db.commit()
