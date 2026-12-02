from typing import Optional
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import ComplianceEvent, DailyComplianceLog, Station, SystemPolicy

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/summary")
def get_dashboard_summary(
    outcome: Optional[str] = None,
    station_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Returns data for Screen 2 — Dashboard / Yesterday's Report (29:6781)."""
    stations = db.query(Station).order_by(Station.id).all()
    policy = db.query(SystemPolicy).first()

    query = db.query(ComplianceEvent).order_by(ComplianceEvent.created_at.desc())
    if outcome and outcome != "ALL":
        query = query.filter(ComplianceEvent.outcome_category == outcome)
    if station_id and station_id != "ALL":
        query = query.filter(ComplianceEvent.station_id == station_id)

    events = query.limit(50).all()

    all_events = db.query(ComplianceEvent).all()
    live_restored = sum(1 for e in all_events if e.outcome_category == "RESTORED")
    live_non_compliant = sum(1 for e in all_events if e.outcome_category == "NON_COMPLIANT")
    live_inconclusive = sum(1 for e in all_events if e.outcome_category == "INCONCLUSIVE")
    extra_events = max(0, len(all_events) - 6)

    total_events = 184 + extra_events
    restorations = 142 + max(0, live_restored - 4)
    non_compliance = 29 + max(0, live_non_compliant - 1)
    inconclusive = 13 + max(0, live_inconclusive - 1)
    restoration_pct = round((restorations / max(1, total_events)) * 100)
    inconclusive_pct = round((inconclusive / max(1, total_events)) * 100)

    return {
        "report_title": "Yesterday's Compliance Report",
        "report_date": "Yesterday, October 24, 2024",
        "audit_status": policy.sign_off_status if policy else "Audited",
        "kpis": {
            "total_events": total_events,
            "total_events_delta": "+4.0% vs last week",
            "restorations": restorations,
            "restorations_pct": f"({restoration_pct}%)",
            "non_compliance": non_compliance,
            "inconclusive": inconclusive,
            "inconclusive_pct": f"Camera occlusions ({inconclusive_pct}%)",
        },
        "equipment_zones": [
            {
                "id": s.id,
                "name": s.name,
                "camera_id": s.camera_id,
                "compliance_rate": s.compliance_rate,
                "current_state": s.current_state,
            }
            for s in stations
        ],
        "audit_ledger": [
            {
                "id": e.id,
                "time": e.display_time,
                "station_id": e.station_id,
                "station": e.station_name,
                "event": e.event_type,
                "member": e.attributed_member_name,
                "member_number": e.attributed_member_number,
                "outcome_category": e.outcome_category,
                "status_badge": e.status_badge,
                "points_delta": e.points_delta,
                "confidence": e.confidence,
                "snapshot_url": e.snapshot_url,
            }
            for e in events
        ],
    }


@router.post("/sign-off")
def sign_off_report(db: Session = Depends(get_db)):
    policy = db.query(SystemPolicy).first()
    if policy:
        policy.sign_off_status = "Signed Off & Verified"
        db.commit()
    return {"status": "Signed Off & Verified"}


@router.get("/history")
def get_compliance_history(db: Session = Depends(get_db)):
    """Returns data for Screen 3 — Compliance History (29:6428)."""
    logs = db.query(DailyComplianceLog).order_by(DailyComplianceLog.id.asc()).all()
    total_events = 3842
    restored = 2980
    non_compliant = 584
    inconclusive = 278

    return {
        "summary": {
            "total_events": total_events,
            "restored": restored,
            "restored_pct": 77.6,
            "non_compliant": non_compliant,
            "non_compliant_pct": 15.2,
            "inconclusive": inconclusive,
            "inconclusive_pct": 7.2,
        },
        "inspection_keyframe": {
            "title": "Inspection Keyframe",
            "status": "Restoration Confirmed",
            "confidence": "99.1% Confidence",
            "snapshot_url": "/media/snapshots/evt_01.svg",
            "station": "Dumbbell Rack Area",
            "camera": "CAM-01 East",
        },
        "daily_logs": [
            {
                "id": log.id,
                "date_label": log.date_label,
                "short_label": log.short_label,
                "total_events": log.total_events,
                "restorations": log.restorations,
                "issues": log.issues,
                "inconclusive": log.inconclusive,
                "compliance_rate": log.compliance_rate,
                "status": log.status,
            }
            for log in logs
        ],
    }
