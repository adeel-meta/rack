from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.db.database import Base


def utcnow():
    return datetime.now(timezone.utc)


class Camera(Base):
    """Strictly bounded to the 3 MVP camera views defined in SOW Section 3.1."""

    __tablename__ = "cameras"
    __table_args__ = (
        CheckConstraint(
            "id IN ('CAM_01', 'CAM_02', 'CAM_03')",
            name="ck_cameras_sow_fixed_three_views",
        ),
        CheckConstraint("fps > 0", name="ck_cameras_positive_fps"),
    )

    id = Column(String(32), primary_key=True, index=True)  # CAM_01, CAM_02, CAM_03
    name = Column(String(120), nullable=False)
    sow_view_label = Column(String(160), nullable=False)
    location_zone = Column(String(120), nullable=False)
    rtsp_url = Column(String(512), nullable=True)
    uploaded_video_path = Column(String(512), nullable=True)
    status = Column(String(32), default="ONLINE", nullable=False)  # ONLINE, STREAMING, IDLE, OFFLINE
    fps = Column(Float, default=30.0, nullable=False)
    resolution = Column(String(32), default="1920x1080", nullable=False)
    monitored_classes = Column(JSON, default=list, nullable=False)
    last_heartbeat = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    stations = relationship("Station", back_populates="camera", cascade="all, delete-orphan")
    events = relationship("ComplianceEvent", back_populates="camera")


class Station(Base):
    """Equipment station monitored within one of the 3 MVP camera views."""

    __tablename__ = "stations"
    __table_args__ = (
        CheckConstraint(
            "current_state IN ('COMPLIANT', 'IN_USE', 'BETWEEN_SETS_GRACE', 'NON_COMPLIANT', 'RESTORED', 'INCONCLUSIVE')",
            name="ck_stations_valid_state",
        ),
        CheckConstraint(
            "compliance_rate >= 0.0 AND compliance_rate <= 100.0",
            name="ck_stations_compliance_pct",
        ),
        CheckConstraint("grace_period_sec >= 0", name="ck_stations_grace_non_negative"),
        Index("ix_stations_camera_id", "camera_id"),
    )

    id = Column(String(32), primary_key=True, index=True)
    code = Column(String(64), unique=True, nullable=False)
    name = Column(String(140), nullable=False)
    sector_label = Column(String(140), nullable=False)
    camera_id = Column(String(32), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    equipment_type = Column(String(64), nullable=False)  # Dumbbell, Barbell, Leg Press, Smith Machine
    current_state = Column(String(32), default="COMPLIANT", nullable=False)
    compliance_rate = Column(Float, default=92.0, nullable=False)
    grace_period_sec = Column(Integer, default=180, nullable=False)
    displacement_window_sec = Column(Integer, default=300, nullable=False)
    non_compliant_description = Column(Text, nullable=False)
    restoration_description = Column(Text, nullable=False)
    polygon_zones = Column(JSON, default=dict, nullable=False)
    last_interactor_member_id = Column(String(32), nullable=True)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    camera = relationship("Camera", back_populates="stations")
    events = relationship("ComplianceEvent", back_populates="station")


class Member(Base):
    """Gym member in check-in roster with appearance ReID signature & standings ledger."""

    __tablename__ = "members"
    __table_args__ = (
        CheckConstraint(
            "account_state IN ('Active', 'Suspended')",
            name="ck_members_account_state",
        ),
        CheckConstraint("rerack_rate >= 0.0 AND rerack_rate <= 100.0", name="ck_members_rerack_rate"),
        Index("ix_members_points_leaderboard", "points", "restorations_count"),
        Index("ix_members_checked_in", "is_checked_in"),
    )

    id = Column(String(32), primary_key=True, index=True)  # e.g., MEM-1084
    member_number = Column(String(32), unique=True, nullable=False)  # e.g., #1084
    full_name = Column(String(120), nullable=False)
    short_name = Column(String(64), nullable=False)  # e.g., Alex M.
    initials = Column(String(8), nullable=False)
    email = Column(String(160), nullable=False)
    phone = Column(String(64), nullable=False)
    account_state = Column(String(32), default="Active", nullable=False)  # Active, Suspended
    membership_tier = Column(
        String(160),
        default="Annual Pro Tier — Unrestricted Facilities ($799.00 / yr)",
        nullable=False,
    )
    term_effective_date = Column(String(32), default="2026-01-01", nullable=False)
    term_expiration_date = Column(String(32), default="2027-01-01", nullable=False)
    is_checked_in = Column(Boolean, default=True, nullable=False)
    division = Column(String(64), default="Division Alpha • 100% Verified", nullable=False)
    points = Column(Integer, default=0, nullable=False)
    restorations_count = Column(Integer, default=0, nullable=False)
    violations_count = Column(Integer, default=0, nullable=False)
    rerack_rate = Column(Float, default=100.0, nullable=False)
    streak_days = Column(Integer, default=1, nullable=False)
    rank_delta = Column(String(32), default="━ Steady", nullable=False)
    avatar_url = Column(String(512), nullable=True)
    appearance_signature = Column(JSON, default=dict, nullable=False)  # HSV histogram & ReID embedding
    face_template = relationship("FaceTemplate", back_populates="member", uselist=False, cascade="all, delete-orphan")
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    @property
    def face_enrollment_status(self):
        return self.face_template.status if self.face_template else "UNENROLLED"

    @property
    def face_sample_count(self):
        if not self.face_template:
            return 0
        return len(self.face_template.samples) or 1


class FaceTemplate(Base):
    """Private enrollment data; never serialize in public member responses."""

    __tablename__ = "face_templates"
    member_id = Column(String(32), ForeignKey("members.id", ondelete="CASCADE"), primary_key=True)
    embedding = Column(JSON, nullable=False)
    model_id = Column(String(64), nullable=False)
    status = Column(String(24), default="ENROLLED", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    member = relationship("Member", back_populates="face_template")
    samples = relationship("FaceSample", cascade="all, delete-orphan", order_by="FaceSample.pose")


class FaceSample(Base):
    """Private enrollment vectors. Original photographs are never persisted."""

    __tablename__ = "face_samples"
    member_id = Column(String(32), ForeignKey("face_templates.member_id", ondelete="CASCADE"), primary_key=True)
    pose = Column(String(16), primary_key=True)
    embedding = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    __table_args__ = (CheckConstraint("pose IN ('front', 'left', 'right')", name="ck_face_samples_pose"),)


class ComplianceEvent(Base):
    """Structured event generated on state transition / restoration / violation / occlusion."""

    __tablename__ = "events"
    __table_args__ = (
        CheckConstraint(
            "outcome_category IN ('RESTORED', 'NON_COMPLIANT', 'INCONCLUSIVE')",
            name="ck_events_outcome_category",
        ),
        CheckConstraint(
            "attribution_status IN ('CONFIRMED', 'INCONCLUSIVE', 'OVERRIDDEN')",
            name="ck_events_attribution_status",
        ),
        CheckConstraint("confidence >= 0.0 AND confidence <= 1.0", name="ck_events_confidence_range"),
        Index("ix_events_station_outcome", "station_id", "outcome_category"),
        Index("ix_events_camera_created", "camera_id", "created_at"),
    )

    id = Column(String(36), primary_key=True, index=True)
    camera_id = Column(String(32), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    station_id = Column(String(32), ForeignKey("stations.id", ondelete="CASCADE"), nullable=False)
    station_name = Column(String(120), nullable=False)
    event_type = Column(String(64), nullable=False)
    outcome_category = Column(String(32), nullable=False)  # RESTORED, NON_COMPLIANT, INCONCLUSIVE
    status_badge = Column(String(32), nullable=False)  # Restored, Non-Compliant, Inconclusive, Occluded
    transition_summary = Column(String(120), default="Displaced → Restored", nullable=False)
    offender_member_id = Column(String(32), ForeignKey("members.id", ondelete="SET NULL"), nullable=True)
    restorer_member_id = Column(String(32), ForeignKey("members.id", ondelete="SET NULL"), nullable=True)
    attributed_member_id = Column(String(32), ForeignKey("members.id", ondelete="SET NULL"), nullable=True)
    attributed_member_name = Column(String(120), default="Unattributed", nullable=False)
    attributed_member_number = Column(String(32), nullable=True)
    attribution_status = Column(String(32), default="CONFIRMED", nullable=False)  # CONFIRMED, INCONCLUSIVE, OVERRIDDEN
    confidence = Column(Float, default=0.95, nullable=False)
    attribution_margin = Column(Float, default=0.45, nullable=False)
    points_delta = Column(Integer, default=0, nullable=False)
    rule_id = Column(String(32), nullable=True)
    clip_url = Column(String(512), nullable=True)
    snapshot_url = Column(String(512), nullable=True)
    clip_duration_sec = Column(Integer, default=12, nullable=False)
    audit_date = Column(String(32), default="Oct 24, 2024", nullable=False)
    display_time = Column(String(32), default="18:42:10 EDT", nullable=False)
    endorsed_by_admin = Column(Boolean, default=False, nullable=False)
    event_metadata = Column(JSON, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    camera = relationship("Camera", back_populates="events")
    station = relationship("Station", back_populates="events")


class RuleConfig(Base):
    """Configurable scoring and compliance rule (SOW Section 6 & Figma Screen 7)."""

    __tablename__ = "rules"

    id = Column(String(32), primary_key=True, index=True)
    name = Column(String(140), nullable=False)
    station_area = Column(String(120), nullable=False)
    equipment_type = Column(String(64), nullable=False)
    event_trigger = Column(String(64), nullable=False)  # RESTORED, NON_COMPLIANT, INCONCLUSIVE
    outcome_type = Column(String(64), nullable=False)  # POSITIVE_POINTS, PENALTY_DEMERIT, NO_ACTION, INCONCLUSIVE_HOLD
    points_delta = Column(Integer, default=5, nullable=False)
    require_verified_member = Column(Boolean, default=True, nullable=False)
    min_confidence = Column(Float, default=0.70, nullable=False)
    grace_period_sec = Column(Integer, default=180, nullable=False)
    non_compliant_condition = Column(Text, nullable=False)
    restoration_condition = Column(Text, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)


class SystemPolicy(Base):
    """Global system settings for Screen 7 (Grace Timers, Scoring Mode, Daily Digest)."""

    __tablename__ = "system_policies"

    id = Column(String(32), primary_key=True, default="DEFAULT_POLICY")
    equipment_grace_timer_sec = Column(Integer, default=180, nullable=False)
    displacement_window_sec = Column(Integer, default=300, nullable=False)
    scoring_mode = Column(String(64), default="Incentive-Only", nullable=False)  # Incentive-Only, Balanced
    daily_digest_recipients = Column(String(256), default="ops@apexfitness.com, gm@apexfitness.com", nullable=False)
    digest_schedule_time = Column(String(32), default="06:00 AM", nullable=False)
    min_state_confidence = Column(Float, default=0.70, nullable=False)
    min_attribution_margin = Column(Float, default=0.20, nullable=False)
    sign_off_status = Column(String(32), default="Audited", nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class DailyComplianceLog(Base):
    """Daily historical compliance rollup for Figma Screen 3 (Compliance History)."""

    __tablename__ = "daily_compliance_logs"

    id = Column(String(32), primary_key=True)
    date_label = Column(String(32), unique=True, nullable=False)  # e.g., Oct 24, 2024
    short_label = Column(String(16), nullable=False)  # e.g., Oct 24
    total_events = Column(Integer, nullable=False)
    restorations = Column(Integer, nullable=False)
    issues = Column(Integer, nullable=False)
    inconclusive = Column(Integer, nullable=False)
    compliance_rate = Column(Float, nullable=False)
    status = Column(String(32), default="Finalized", nullable=False)  # Review, Finalized


class RoiConfig(Base):
    """Operational ROI & Labor Reclamation assumptions and metrics (Figma Screen 10)."""

    __tablename__ = "roi_configs"

    id = Column(String(32), primary_key=True, default="DEFAULT_ROI")
    staff_intervention_minutes = Column(Float, default=3.5, nullable=False)
    hourly_wage_usd = Column(Float, default=22.0, nullable=False)
    dumbbell_matrix_compliance = Column(Float, default=82.4, nullable=False)
    dumbbell_monthly_reracks = Column(Integer, default=1728, nullable=False)
    heavy_plate_compliance = Column(Float, default=71.8, nullable=False)
    total_restorations_mtd = Column(Integer, default=2980, nullable=False)
    self_restoration_rate = Column(Float, default=77.6, nullable=False)
    dumbbell_share_pct = Column(Float, default=58.0, nullable=False)
    plate_share_pct = Column(Float, default=42.0, nullable=False)
    monthly_progression = Column(JSON, default=list, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class MemberPointTransaction(Base):
    """Immutable audit ledger of every point award, demerit, or admin endorsement."""

    __tablename__ = "member_point_transactions"
    __table_args__ = (Index("ix_point_tx_member_created", "member_id", "created_at"),)

    id = Column(String(36), primary_key=True, index=True)
    member_id = Column(String(32), ForeignKey("members.id", ondelete="CASCADE"), nullable=False)
    event_id = Column(String(36), ForeignKey("events.id", ondelete="SET NULL"), nullable=True)
    rule_id = Column(String(32), ForeignKey("rules.id", ondelete="SET NULL"), nullable=True)
    points_delta = Column(Integer, nullable=False)
    balance_after = Column(Integer, nullable=False)
    reason = Column(String(160), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class VideoInferenceJob(Base):
    """Audit record of offline CCTV video runs and uploaded video analysis jobs."""

    __tablename__ = "video_inference_jobs"
    __table_args__ = (Index("ix_video_jobs_camera_created", "camera_id", "created_at"),)

    id = Column(String(36), primary_key=True, index=True)
    camera_id = Column(String(32), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    station_id = Column(String(32), ForeignKey("stations.id", ondelete="CASCADE"), nullable=False)
    source_video = Column(String(256), nullable=False)
    annotated_video_url = Column(String(512), nullable=False)
    keyframe_snapshot_url = Column(String(512), nullable=False)
    sampled_frames = Column(Integer, default=0, nullable=False)
    processing_time_sec = Column(Float, default=0.0, nullable=False)
    final_station_state = Column(String(32), default="COMPLIANT", nullable=False)
    class_summary = Column(JSON, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
