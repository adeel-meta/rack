import binascii
import io
import uuid
import base64
from typing import List
import cv2
import numpy as np
from PIL import Image
from PIL.JpegImagePlugin import JpegImageFile
from PIL.PngImagePlugin import PngImageFile
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from app.config import settings
from app.cv.face_service import FaceIdentityService, FaceModelsUnavailable
from app.db.database import get_db
from app.db.models import FaceSample, FaceTemplate, Member
from app.schemas import FaceEnrollmentRequest, FacePhoto, MemberCreate, MemberOut

router = APIRouter(prefix="/api", tags=["members-and-standings"])
face_service = FaceIdentityService()


def _embedding_from_photo(data_url: str):
    try:
        header, encoded = data_url.split(",", 1)
        if header not in ("data:image/jpeg;base64", "data:image/png;base64") or len(encoded) > 8_000_000:
            raise ValueError("Unsupported image")
        raw = base64.b64decode(encoded, validate=True)
        # Use the format-specific parsers: Ultralytics patches Image.open to
        # auto-install extra codecs for invalid input. Enrollment accepts only JPEG/PNG.
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            parser = PngImageFile
        elif raw.startswith(b"\xff\xd8"):
            parser = JpegImageFile
        else:
            raise ValueError("Invalid JPEG or PNG image")
        with parser(io.BytesIO(raw)) as source:
            if not (80 <= min(source.size) and max(source.size) <= 4096):
                raise ValueError("Use a JPEG or PNG between 80 and 4096 pixels on each side")
            source.verify()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image")
        embedding = face_service.extract_embedding(image, enrollment=True)
    except FaceModelsUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, OSError, SyntaxError, binascii.Error, Image.DecompressionBombError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if embedding is None:
        raise HTTPException(status_code=422, detail="Use exactly one clear, well-lit face at least 80 pixels wide; move closer or retake the photo")
    return embedding


def _enrollment_vectors(photos):
    if len(photos) != 3 or {photo.pose for photo in photos} != {"front", "left", "right"}:
        raise HTTPException(status_code=422, detail="Provide one front, one slight-left, and one slight-right photo")
    if len({photo.image for photo in photos}) != 3:
        raise HTTPException(status_code=422, detail="Use three separate photos: front, slight-left, and slight-right")
    vectors = {}
    for photo in photos:
        try:
            vectors[photo.pose] = _embedding_from_photo(photo.image)
        except HTTPException as exc:
            raise HTTPException(status_code=exc.status_code, detail=f"{photo.pose}: {exc.detail}") from exc
    for pose in ("left", "right"):
        if float(np.dot(vectors["front"], vectors[pose])) < face_service.min_cosine:
            raise HTTPException(status_code=422, detail=f"{pose}: photos do not consistently match the front photo; retake all photos of the same member")
    return vectors


def _set_enrollment(member, vectors):
    template = member.face_template
    if template is None:
        template = FaceTemplate(member_id=member.id)
        member.face_template = template
    # Retain a valid legacy vector; multi-photo recognition uses samples below.
    template.embedding = vectors["front"]
    template.model_id = settings.face_model_id
    template.status = "ENROLLED"
    existing = {sample.pose: sample for sample in template.samples}
    for pose, vector in vectors.items():
        if pose in existing:
            existing[pose].embedding = vector
        else:
            template.samples.append(FaceSample(pose=pose, embedding=vector))


def _commit_member(db, member):
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="Member ID already exists; choose another ID") from exc
    db.refresh(member)
    return member


@router.get("/face/readiness")
def face_readiness():
    error = None
    try:
        face_service.ensure_available()
    except FaceModelsUnavailable as exc:
        error = str(exc)
    return {"enrollment_enabled": error is None, "models_ready": error is None,
            "recognition_ready": error is None, "required_poses": ["front", "left", "right"],
            "auto_score_enabled": settings.face_auto_score_enabled,
            "message": error or "Ready for face enrollment"}


@router.post("/face/validate-photo")
def validate_face_photo(payload: FacePhoto):
    _embedding_from_photo(payload.image)
    return {"pose": payload.pose, "valid": True, "message": "Clear face accepted"}


@router.get("/members", response_model=List[MemberOut])
def list_members(db: Session = Depends(get_db)):
    return (db.query(Member).options(selectinload(Member.face_template).selectinload(FaceTemplate.samples))
            .order_by(Member.points.desc(), Member.restorations_count.desc()).all())


@router.post("/members", response_model=MemberOut)
def create_member(payload: MemberCreate, db: Session = Depends(get_db)):
    """
    Implements Figma Screen 5 — Add Gym Member (29:5905):
    Manual Operator Entry with Biometric Avatar (ReID signature), Account State, Member ID,
    Personal Coordinates, and Tier & Terms Specifications.
    """
    raw_id = (payload.member_id or f"MEM-{uuid.uuid4().hex[:24].upper()}").strip()
    if not raw_id.startswith("MEM-"):
        raw_id = f"MEM-{raw_id.lstrip('#')}"
    if not 5 <= len(raw_id) <= 32:
        raise HTTPException(status_code=422, detail="Member ID must have a suffix and fit within 32 characters")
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

    vectors = None
    if payload.avatar_base64:
        raise HTTPException(status_code=422, detail="Single-photo writes are retired; send three labeled face_photos")
    if payload.face_photos is not None:
        vectors = _enrollment_vectors(payload.face_photos)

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
    if vectors is not None:
        _set_enrollment(member, vectors)
    return _commit_member(db, member)


@router.put("/members/{member_id}/face", response_model=MemberOut)
def replace_member_face(member_id: str, payload: FaceEnrollmentRequest,
                        db: Session = Depends(get_db)):
    member = db.query(Member).filter(Member.id == member_id).first()
    if member is None:
        raise HTTPException(status_code=404, detail="Member not found")
    vectors = _enrollment_vectors(payload.face_photos)
    _set_enrollment(member, vectors)
    return _commit_member(db, member)


@router.delete("/members/{member_id}/face", response_model=MemberOut)
def delete_member_face(member_id: str, db: Session = Depends(get_db)):
    member = db.query(Member).filter(Member.id == member_id).first()
    if member is None:
        raise HTTPException(status_code=404, detail="Member not found")
    if member.face_template:
        member.face_template = None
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
