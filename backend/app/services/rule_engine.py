import uuid
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from app.cv.attribution import AttributionDecision
from app.db.models import Member, MemberPointTransaction, RuleConfig, Station, SystemPolicy


def apply_rule_for_event(
    db: Session,
    station: Station,
    decision: AttributionDecision,
    policy: Optional[SystemPolicy] = None,
    event_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Implements SOW Section 6 & 5.8:
    - INCONCLUSIVE events NEVER automatically award points or penalties (points_delta = 0).
    - In 'Incentive-Only' mode (Figma Screen 7 default), restorations earn positive points (+5/+2)
      and negative deductions are suppressed (0 pts).
    - In 'Balanced' mode, confirmed NON_COMPLIANT abandonments apply configured demerits (-3 pts).
    - Records an immutable entry in `member_point_transactions`.
    """
    if decision.attribution_status == "INCONCLUSIVE" or decision.outcome_category == "INCONCLUSIVE":
        return {"rule_id": "RULE_05", "points_delta": 0, "outcome_type": "INCONCLUSIVE_HOLD"}

    rules = db.query(RuleConfig).filter(RuleConfig.is_active.is_(True)).all()
    matched_rule: Optional[RuleConfig] = None
    for r in rules:
        if r.event_trigger == decision.outcome_category:
            if station.equipment_type in r.equipment_type or r.equipment_type == "All":
                matched_rule = r
                break

    points_delta = matched_rule.points_delta if matched_rule else (5 if decision.outcome_category == "RESTORED" else -3)
    rule_id = matched_rule.id if matched_rule else "RULE_01"

    scoring_mode = policy.scoring_mode if policy else "Incentive-Only"
    if scoring_mode == "Incentive-Only" and points_delta < 0:
        points_delta = 0

    if decision.attributed_member_id:
        member = db.query(Member).filter(Member.id == decision.attributed_member_id).first()
        if member:
            member.points = max(0, (member.points or 0) + points_delta)
            if decision.outcome_category == "RESTORED":
                member.restorations_count = (member.restorations_count or 0) + 1
            elif decision.outcome_category == "NON_COMPLIANT":
                member.violations_count = (member.violations_count or 0) + 1
            total_ops = max(1, member.restorations_count + member.violations_count)
            member.rerack_rate = round((member.restorations_count / total_ops) * 100.0, 1)

            if points_delta != 0:
                tx = MemberPointTransaction(
                    id=f"TX-{uuid.uuid4().hex[:8].upper()}",
                    member_id=member.id,
                    event_id=event_id,
                    rule_id=rule_id,
                    points_delta=points_delta,
                    balance_after=member.points,
                    reason=f"{decision.outcome_category} at {station.name}",
                )
                db.add(tx)

    return {
        "rule_id": rule_id,
        "points_delta": points_delta,
        "outcome_type": matched_rule.outcome_type if matched_rule else "POSITIVE_POINTS",
    }
