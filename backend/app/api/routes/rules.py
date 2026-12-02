from typing import List
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import RuleConfig, Station, SystemPolicy
from app.schemas import RuleOut, SystemPolicyOut, SystemPolicyUpdate

router = APIRouter(prefix="/api", tags=["rules-and-settings"])


@router.get("/rules", response_model=List[RuleOut])
def list_rules(db: Session = Depends(get_db)):
    return db.query(RuleConfig).order_by(RuleConfig.id).all()


@router.patch("/rules/{rule_id}", response_model=RuleOut)
def update_rule(rule_id: str, payload: dict, db: Session = Depends(get_db)):
    rule = db.query(RuleConfig).filter(RuleConfig.id == rule_id).first()
    if not rule:
        raise HTTPException(status_code=404, detail="Rule not found")
    for field in [
        "points_delta",
        "grace_period_sec",
        "min_confidence",
        "is_active",
        "non_compliant_condition",
        "restoration_condition",
    ]:
        if field in payload and payload[field] is not None:
            setattr(rule, field, payload[field])
    db.commit()
    db.refresh(rule)
    return rule


@router.get("/settings/policy", response_model=SystemPolicyOut)
def get_system_policy(db: Session = Depends(get_db)):
    """Returns global settings for Figma Screen 7 — Equipment Rules & Policies (29:5440)."""
    policy = db.query(SystemPolicy).first()
    if not policy:
        policy = SystemPolicy(id="DEFAULT_POLICY")
        db.add(policy)
        db.commit()
        db.refresh(policy)
    return policy


@router.put("/settings/policy", response_model=SystemPolicyOut)
def update_system_policy(payload: SystemPolicyUpdate, db: Session = Depends(get_db)):
    policy = db.query(SystemPolicy).first()
    if not policy:
        policy = SystemPolicy(id="DEFAULT_POLICY")
        db.add(policy)

    if payload.equipment_grace_timer_sec is not None:
        policy.equipment_grace_timer_sec = payload.equipment_grace_timer_sec
        for st in db.query(Station).all():
            st.grace_period_sec = payload.equipment_grace_timer_sec
    if payload.displacement_window_sec is not None:
        policy.displacement_window_sec = payload.displacement_window_sec
        for st in db.query(Station).all():
            st.displacement_window_sec = payload.displacement_window_sec
    if payload.scoring_mode is not None:
        policy.scoring_mode = payload.scoring_mode
    if payload.daily_digest_recipients is not None:
        policy.daily_digest_recipients = payload.daily_digest_recipients
    if payload.min_state_confidence is not None:
        policy.min_state_confidence = payload.min_state_confidence
    if payload.min_attribution_margin is not None:
        policy.min_attribution_margin = payload.min_attribution_margin
    if payload.sign_off_status is not None:
        policy.sign_off_status = payload.sign_off_status

    db.commit()
    db.refresh(policy)
    return policy
