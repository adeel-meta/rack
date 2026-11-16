import random
import base64
import secrets
from typing import List
import cv2
import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy.orm import Session

from app.config import settings
from app.cv.face_service import FaceIdentityService, FaceModelsUnavailable
from app.db.database import get_db
from app.db.models import FaceTemplate, Member
from app.schemas import FaceEnrollmentRequest, MemberCreate, MemberOut

router = APIRouter(prefix="/api", tags=["members-and-standings"])
face_service = FaceIdentityService()


def _require_enrollment_access(key: str):
    if (not settings.face_enrollment_enabled or not settings.face_enrollment_admin_key or
            not secrets.compare_digest(key, settings.face_enrollment_admin_key)):
        raise HTTPException(status_code=403, detail="Face enrollment is disabled or unauthorized")


def _embedding_from_photo(data_url: str):
    try:
        header, encoded = data_url.split(",", 1)
        if header not in ("data:image/jpeg;base64", "data:image/png;base64") or len(encoded) > 8_000_000:
            raise ValueError("Unsupported image")
        image = cv2.imdecode(np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image")
        embedding = face_service.extract_embedding(image)
    except FaceModelsUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if embedding is None:
        raise HTTPException(status_code=422, detail="Photo must contain exactly one clear face")
    return embedding


@router.get("/members", response_model=List[MemberOut])
def list_members(db: Session = Depends(get_db)):
    return db.query(Member).order_by(Member.points.desc(), Member.restorations_count.desc()).all()


@router.post("/members", response_model=MemberOut)
def create_member(payload: MemberCreate, db: Session = Depends(get_db),
                  x_face_enrollment_key: str = Header(default="")):
    """
    Implements Figma Screen 5 — Add Gym Member (29:5905):
    Manual Operator Entry with Biometric Avatar (ReID signature), Account State, Member ID,
    Personal Coordinates, and Tier & Terms Specifications.
    """
    raw_id = (payload.member_id or f"MEM-{random.randint(2200, 9999)}").strip()
    if not raw_id.startswith("MEM-"):
        raw_id = f"MEM-{raw_id.lstrip('#')}"
    num_part = raw_id.replace("MEM-", "")
    member_number = f"#{num_part}"

    existing = db.query(Member).filter((Member.id == raw_id) | (Member.member_number == member_number)).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"Member {raw_id} already exists")

    parts = [p for p in payload.full_name.strip().split() if p]
    if len(parts) >= 2:
        short_name = f"{parts[0]} {parts[-1][0]}."
        initials = f"{parts[0][0]}{parts[-1][0]}".upper()
    elif len(parts) == 1:
        short_name = parts[0]
        initials = parts[0][:2].upper()
    else:
        short_name = "New Member"
        initials = "NM"

    embedding = None
    if payload.avatar_base64:
        _require_enrollment_access(x_face_enrollment_key)
        embedding = _embedding_from_photo(payload.avatar_base64)

    member = Member(
        id=raw_id,
        member_number=member_number,
        full_name=payload.full_name.strip(),
        short_name=short_name,
        initials=initials,
        email=payload.email.strip(),
        phone=payload.phone.strip(),
        account_state=payload.account_state,
        membership_tier=payload.membership_tier,
        term_effective_date=payload.term_effective_date,
        term_expiration_date=payload.term_expiration_date,
        is_checked_in=payload.is_checked_in,
        points=0,
        restorations_count=0,
        violations_count=0,
        rerack_rate=100.0,
        streak_days=1,
        rank_delta="NEW",
        appearance_signature={},
    )
    db.add(member)
    if embedding is not None:
        db.add(FaceTemplate(member_id=member.id, embedding=embedding, model_id=settings.face_model_id))
    db.commit()
    db.refresh(member)
    return member


@router.put("/members/{member_id}/face", response_model=MemberOut)
def replace_member_face(member_id: str, payload: FaceEnrollmentRequest,
                        db: Session = Depends(get_db), x_face_enrollment_key: str = Header(default="")):
    _require_enrollment_access(x_face_enrollment_key)
    member = db.query(Member).filter(Member.id == member_id).first()
    if member is None:
        raise HTTPException(status_code=404, detail="Member not found")
    embedding = _embedding_from_photo(payload.avatar_base64)
    template = member.face_template or FaceTemplate(member_id=member.id)
    template.embedding = embedding
    template.model_id = settings.face_model_id
    template.status = "ENROLLED"
    db.add(template)
    db.commit()
    db.refresh(member)
    return member


@router.delete("/members/{member_id}/face", response_model=MemberOut)
def delete_member_face(member_id: str, db: Session = Depends(get_db),
                       x_face_enrollment_key: str = Header(default="")):
    _require_enrollment_access(x_face_enrollment_key)
    member = db.query(Member).filter(Member.id == member_id).first()
    if member is None:
        raise HTTPException(status_code=404, detail="Member not found")
    if member.face_template:
        db.delete(member.face_template)
        db.commit()
        db.refresh(member)
    return member


@router.patch("/members/{member_id}/checkin", response_model=MemberOut)
def toggle_member_checkin(member_id: str, db: Session = Depends(get_db)):
    member = db.query(Member).filter(Member.id == member_id).first()
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")
    member.is_checked_in = not member.is_checked_in
    db.commit()
    db.refresh(member)
    return member


@router.get("/standings")
def get_gym_standings(db: Session = Depends(get_db)):
    """
    Returns data for Figma Screen 11 — Gym LED Display (29:4988 & Full Screen 29:4753):
    Podium (#01 Gold Leader, #02 Silver Podium, #03 Bronze Podium) and Contenders (#04 - #10).
    """
    members = (
        db.query(Member)
        .filter(Member.account_state == "Active")
        .order_by(Member.points.desc(), Member.restorations_count.desc())
        .all()
    )

    p1_points = members[0].points if members else 120
    ranked = []
    for idx, m in enumerate(members, start=1):
        ranked.append(
            {
                "rank": idx,
                "rank_label": f"#{idx:02d}",
                "id": m.id,
                "member_number": m.member_number,
                "full_name": m.full_name,
                "short_name": m.short_name,
                "initials": m.initials,
                "division": m.division,
                "points": m.points,
                "gap_to_p1": 0 if idx == 1 else m.points - p1_points,
                "restorations_count": m.restorations_count,
                "rerack_rate": m.rerack_rate,
                "streak_days": m.streak_days,
                "rank_delta": m.rank_delta,
            }
        )

    return {
        "facility_name": "ALL RACK PERFORMANCE FACILITY",
        "timeframe": "WEEK 43",
        "active_cycle": "STAGE 04",
        "feed_id": "#ALLRACK-DISP-01",
        "podium": ranked[:3],
        "contenders": ranked[3:10],
        "all_standings": ranked,
    }
