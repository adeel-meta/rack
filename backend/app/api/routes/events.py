from typing import List, Optional
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import ComplianceEvent, Member, MemberPointTransaction
from app.schemas import EventEndorseRequest, EventOut

router = APIRouter(prefix="/api/events", tags=["events"])


@router.get("", response_model=List[EventOut])
def list_events(
    station_id: Optional[str] = None,
    outcome: Optional[str] = None,
    audit_date: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Returns Compliance Events & Evidence records for Figma Screen 4 (29:6149)."""
    query = db.query(ComplianceEvent).order_by(ComplianceEvent.created_at.desc())
    if station_id and station_id != "ALL":
        query = query.filter(ComplianceEvent.station_id == station_id)
    if outcome and outcome != "ALL":
        query = query.filter(ComplianceEvent.outcome_category == outcome)
    if audit_date and audit_date != "ALL":
        query = query.filter(ComplianceEvent.audit_date == audit_date)
    return query.all()


@router.get("/{event_id}", response_model=EventOut)
def get_event_detail(event_id: str, db: Session = Depends(get_db)):
    evt = db.query(ComplianceEvent).filter(ComplianceEvent.id == event_id).first()
    if not evt:
        raise HTTPException(status_code=404, detail="Event not found")
    return evt


@router.post("/{event_id}/endorse", response_model=EventOut)
def confirm_or_override_event(
    event_id: str,
    payload: EventEndorseRequest,
    db: Session = Depends(get_db),
):
    """
    Handles 'Confirm & Endorse' and 'Secondary Review' override actions on Screen 4 (29:6149).
    Allows operators to resolve INCONCLUSIVE events or endorse verified restorations.
    """
    evt = db.query(ComplianceEvent).filter(ComplianceEvent.id == event_id).first()
    if not evt:
        raise HTTPException(status_code=404, detail="Event not found")

    if payload.action not in {"CONFIRM", "OVERRIDE_RESTORED", "MARK_INCONCLUSIVE"}:
        raise HTTPException(status_code=400, detail="Unsupported review action")

    previous_member_id = evt.attributed_member_id
    previous_points = evt.points_delta
    previous_outcome = evt.outcome_category
    if payload.member_id:
        member = db.query(Member).filter(Member.id == payload.member_id).first()
        if not member:
            raise HTTPException(status_code=404, detail="Member not found")
        evt.attributed_member_id = member.id
        evt.attributed_member_name = member.short_name
        evt.attributed_member_number = member.member_number
        meta = dict(evt.event_metadata or {})
        meta["member_full_name"] = f"{member.full_name} ({member.member_number})"
        evt.event_metadata = meta

    if payload.action == "CONFIRM":
        evt.endorsed_by_admin = True
        if evt.attribution_status == "INCONCLUSIVE" and evt.attributed_member_id:
            evt.attribution_status = "CONFIRMED"
            # Confirming an inconclusive event verifies attribution only.
            # A restoration needs an explicit operator override.
    elif payload.action == "OVERRIDE_RESTORED":
        evt.endorsed_by_admin = True
        evt.attribution_status = "OVERRIDDEN"
        evt.outcome_category = "RESTORED"
        evt.status_badge = "Restored"
        evt.points_delta = 5 if evt.attributed_member_id else 0
    elif payload.action == "MARK_INCONCLUSIVE":
        evt.endorsed_by_admin = False
        evt.attribution_status = "INCONCLUSIVE"
        evt.outcome_category = "INCONCLUSIVE"
        evt.status_badge = "Inconclusive"
        evt.points_delta = 0

    # Record compensating ledger entries so review never silently changes a balance.
    for member_id, delta, reason in (
        (previous_member_id, -previous_points, "Review reversal"),
        (evt.attributed_member_id, evt.points_delta, "Reviewed event"),
    ):
        if not member_id or not delta:
            continue
        member = db.query(Member).filter(Member.id == member_id).first()
        if not member:
            continue
        member.points = max(0, (member.points or 0) + delta)
        db.add(MemberPointTransaction(
            id=f"TX-{uuid.uuid4().hex[:8].upper()}", member_id=member.id,
            event_id=evt.id, rule_id=evt.rule_id, points_delta=delta,
            balance_after=member.points, reason=reason,
        ))
    if previous_outcome == "RESTORED" and previous_member_id and (
        evt.outcome_category != "RESTORED" or evt.attributed_member_id != previous_member_id
    ):
        member = db.query(Member).filter(Member.id == previous_member_id).first()
        if member:
            member.restorations_count = max(0, (member.restorations_count or 0) - 1)
    if evt.outcome_category == "RESTORED" and evt.attributed_member_id and (
        previous_outcome != "RESTORED" or previous_member_id != evt.attributed_member_id
    ):
        member = db.query(Member).filter(Member.id == evt.attributed_member_id).first()
        if member:
            member.restorations_count = (member.restorations_count or 0) + 1

    meta = dict(evt.event_metadata or {})
    history = list(meta.get("review_history") or [])
    history.append({
        "at": datetime.now(timezone.utc).isoformat(),
        "action": payload.action,
        "notes": payload.notes,
        "previous_member_id": previous_member_id,
        "new_member_id": evt.attributed_member_id,
        "previous_outcome": previous_outcome,
        "new_outcome": evt.outcome_category,
        "previous_points": previous_points,
        "new_points": evt.points_delta,
        "identity_score_at_event": meta.get("identity_score"),
        "second_best_score_at_event": meta.get("second_best_score"),
    })
    meta["review_history"] = history
    evt.event_metadata = meta

    db.commit()
    db.refresh(evt)
    return evt
