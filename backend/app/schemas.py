from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    email: str = "admin@apexfitness.com"
    password: str = "ApexFleet2025!"


class LoginResponse(BaseModel):
    authenticated: bool
    operator_email: str
    operator_role: str
    version: str
    token: str


class CameraOut(BaseModel):
    id: str
    name: str
    sow_view_label: str
    location_zone: str
    rtsp_url: Optional[str] = None
    uploaded_video_path: Optional[str] = None
    status: str
    fps: float
    resolution: str
    monitored_classes: List[str]

    model_config = {"from_attributes": True}


class CameraUpdate(BaseModel):
    rtsp_url: Optional[str] = None
    status: Optional[str] = None
    polygon_zones: Optional[Dict[str, Any]] = None


class StationOut(BaseModel):
    id: str
    code: str
    name: str
    sector_label: str
    camera_id: str
    equipment_type: str
    current_state: str
    compliance_rate: float
    grace_period_sec: int
    displacement_window_sec: int
    non_compliant_description: str
    restoration_description: str
    polygon_zones: Dict[str, Any]
    last_interactor_member_id: Optional[str] = None

    model_config = {"from_attributes": True}


class StationZoneUpdate(BaseModel):
    grace_period_sec: Optional[int] = None
    displacement_window_sec: Optional[int] = None
    polygon_zones: Optional[Dict[str, Any]] = None
    non_compliant_description: Optional[str] = None
    restoration_description: Optional[str] = None


class FacePhoto(BaseModel):
    pose: Literal["front", "left", "right"]
    image: str = Field(max_length=8_000_100)


class MemberCreate(BaseModel):
    member_id: Optional[str] = None
    full_name: str
    email: str
    phone: str
    account_state: str = "Active"
    membership_tier: str = "Annual Pro Tier — Unrestricted Facilities ($799.00 / yr)"
    term_effective_date: str = "2026-01-01"
    term_expiration_date: str = "2027-01-01"
    is_checked_in: bool = True
    avatar_base64: Optional[str] = None
    face_photos: Optional[List[FacePhoto]] = Field(default=None, min_length=3, max_length=3)


class FaceEnrollmentRequest(BaseModel):
    face_photos: List[FacePhoto] = Field(min_length=3, max_length=3)


class MemberOut(BaseModel):
    id: str
    member_number: str
    full_name: str
    short_name: str
    initials: str
    email: str
    phone: str
    account_state: str
    membership_tier: str
    term_effective_date: str
    term_expiration_date: str
    is_checked_in: bool
    division: str
    points: int
    restorations_count: int
    violations_count: int
    rerack_rate: float
    streak_days: int
    rank_delta: str
    avatar_url: Optional[str] = None
    face_enrollment_status: str = "UNENROLLED"
    face_sample_count: int = 0

    model_config = {"from_attributes": True}


class EventOut(BaseModel):
    id: str
    camera_id: str
    station_id: str
    station_name: str
    event_type: str
    outcome_category: str
    status_badge: str
    transition_summary: str
    offender_member_id: Optional[str] = None
    restorer_member_id: Optional[str] = None
    attributed_member_id: Optional[str] = None
    attributed_member_name: str
    attributed_member_number: Optional[str] = None
    attribution_status: str
    confidence: float
    attribution_margin: float
    points_delta: int
    rule_id: Optional[str] = None
    clip_url: Optional[str] = None
    snapshot_url: Optional[str] = None
    clip_duration_sec: int
    audit_date: str
    display_time: str
    endorsed_by_admin: bool
    event_metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = {"from_attributes": True}


class EventEndorseRequest(BaseModel):
    action: str = "CONFIRM"  # CONFIRM, OVERRIDE_RESTORED, OVERRIDE_NON_COMPLIANT, MARK_INCONCLUSIVE
    member_id: Optional[str] = None
    notes: Optional[str] = None


class RuleOut(BaseModel):
    id: str
    name: str
    station_area: str
    equipment_type: str
    event_trigger: str
    outcome_type: str
    points_delta: int
    require_verified_member: bool
    min_confidence: float
    grace_period_sec: int
    non_compliant_condition: str
    restoration_condition: str
    is_active: bool

    model_config = {"from_attributes": True}


class SystemPolicyOut(BaseModel):
    id: str
    equipment_grace_timer_sec: int
    displacement_window_sec: int
    scoring_mode: str
    daily_digest_recipients: str
    digest_schedule_time: str
    min_state_confidence: float
    min_attribution_margin: float
    sign_off_status: str

    model_config = {"from_attributes": True}


class SystemPolicyUpdate(BaseModel):
    equipment_grace_timer_sec: Optional[int] = None
    displacement_window_sec: Optional[int] = None
    scoring_mode: Optional[str] = None
    daily_digest_recipients: Optional[str] = None
    min_state_confidence: Optional[float] = None
    min_attribution_margin: Optional[float] = None
    sign_off_status: Optional[str] = None


class RoiUpdateRequest(BaseModel):
    staff_intervention_minutes: float = Field(ge=0.5, le=15.0)
    hourly_wage_usd: float = Field(ge=5.0, le=150.0)


class GroundTruthItem(BaseModel):
    station_id: str
    expected_outcome: str  # RESTORED, NON_COMPLIANT, INCONCLUSIVE
    expected_member_id: Optional[str] = None
    predicted_outcome: str
    predicted_member_id: Optional[str] = None
    confidence: float = 0.90
