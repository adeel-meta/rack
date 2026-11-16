-- =============================================================================
-- ALL Rack AI-Powered Gym Compliance & Reward Platform (Web MVP)
-- PostgreSQL 14+ Production Schema Migration (001_initial_schema.sql)
-- =============================================================================

CREATE TABLE IF NOT EXISTS cameras (
    id VARCHAR(32) PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    sow_view_label VARCHAR(160) NOT NULL,
    location_zone VARCHAR(120) NOT NULL,
    rtsp_url VARCHAR(512),
    uploaded_video_path VARCHAR(512),
    status VARCHAR(32) NOT NULL DEFAULT 'ONLINE',
    fps DOUBLE PRECISION NOT NULL DEFAULT 30.0,
    resolution VARCHAR(32) NOT NULL DEFAULT '1920x1080',
    monitored_classes JSON NOT NULL DEFAULT '[]'::json,
    last_heartbeat TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_cameras_sow_fixed_three_views CHECK (id IN ('CAM_01', 'CAM_02', 'CAM_03')),
    CONSTRAINT ck_cameras_positive_fps CHECK (fps > 0)
);

CREATE TABLE IF NOT EXISTS stations (
    id VARCHAR(32) PRIMARY KEY,
    code VARCHAR(64) NOT NULL UNIQUE,
    name VARCHAR(140) NOT NULL,
    sector_label VARCHAR(140) NOT NULL,
    camera_id VARCHAR(32) NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
    equipment_type VARCHAR(64) NOT NULL,
    current_state VARCHAR(32) NOT NULL DEFAULT 'COMPLIANT',
    compliance_rate DOUBLE PRECISION NOT NULL DEFAULT 92.0,
    grace_period_sec INTEGER NOT NULL DEFAULT 180,
    displacement_window_sec INTEGER NOT NULL DEFAULT 300,
    non_compliant_description TEXT NOT NULL,
    restoration_description TEXT NOT NULL,
    polygon_zones JSON NOT NULL DEFAULT '{}'::json,
    last_interactor_member_id VARCHAR(32),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT ck_stations_valid_state CHECK (
        current_state IN ('COMPLIANT', 'IN_USE', 'BETWEEN_SETS_GRACE', 'NON_COMPLIANT', 'RESTORED', 'INCONCLUSIVE')
    ),
    CONSTRAINT ck_stations_compliance_pct CHECK (compliance_rate >= 0.0 AND compliance_rate <= 100.0),
    CONSTRAINT ck_stations_grace_non_negative CHECK (grace_period_sec >= 0)
);
CREATE INDEX IF NOT EXISTS ix_stations_camera_id ON stations(camera_id);

CREATE TABLE IF NOT EXISTS members (
    id VARCHAR(32) PRIMARY KEY,
    member_number VARCHAR(32) NOT NULL UNIQUE,
    full_name VARCHAR(120) NOT NULL,
    short_name VARCHAR(64) NOT NULL,
    initials VARCHAR(8) NOT NULL,
    email VARCHAR(160) NOT NULL,
    phone VARCHAR(64) NOT NULL,
    account_state VARCHAR(32) NOT NULL DEFAULT 'Active',
    membership_tier VARCHAR(160) NOT NULL,
    term_effective_date VARCHAR(32) NOT NULL DEFAULT '2026-01-01',
    term_expiration_date VARCHAR(32) NOT NULL DEFAULT '2027-01-01',
    is_checked_in BOOLEAN NOT NULL DEFAULT TRUE,
    division VARCHAR(64) NOT NULL DEFAULT 'Division Alpha • 100% Verified',
    points INTEGER NOT NULL DEFAULT 0,
    restorations_count INTEGER NOT NULL DEFAULT 0,
    violations_count INTEGER NOT NULL DEFAULT 0,
    rerack_rate DOUBLE PRECISION NOT NULL DEFAULT 100.0,
    streak_days INTEGER NOT NULL DEFAULT 1,
    rank_delta VARCHAR(32) NOT NULL DEFAULT '━ Steady',
    avatar_url VARCHAR(512),
    appearance_signature JSON NOT NULL DEFAULT '{}'::json,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_members_account_state CHECK (account_state IN ('Active', 'Suspended')),
    CONSTRAINT ck_members_rerack_rate CHECK (rerack_rate >= 0.0 AND rerack_rate <= 100.0)
);
CREATE INDEX IF NOT EXISTS ix_members_points_leaderboard ON members(points DESC, restorations_count DESC);
CREATE INDEX IF NOT EXISTS ix_members_checked_in ON members(is_checked_in);

CREATE TABLE IF NOT EXISTS rules (
    id VARCHAR(32) PRIMARY KEY,
    name VARCHAR(140) NOT NULL,
    station_area VARCHAR(120) NOT NULL,
    equipment_type VARCHAR(64) NOT NULL,
    event_trigger VARCHAR(64) NOT NULL,
    outcome_type VARCHAR(64) NOT NULL,
    points_delta INTEGER NOT NULL DEFAULT 5,
    require_verified_member BOOLEAN NOT NULL DEFAULT TRUE,
    min_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.70,
    grace_period_sec INTEGER NOT NULL DEFAULT 180,
    non_compliant_condition TEXT NOT NULL,
    restoration_condition TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS events (
    id VARCHAR(36) PRIMARY KEY,
    camera_id VARCHAR(32) NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
    station_id VARCHAR(32) NOT NULL REFERENCES stations(id) ON DELETE CASCADE,
    station_name VARCHAR(120) NOT NULL,
    event_type VARCHAR(64) NOT NULL,
    outcome_category VARCHAR(32) NOT NULL,
    status_badge VARCHAR(32) NOT NULL,
    transition_summary VARCHAR(120) NOT NULL DEFAULT 'Displaced → Restored',
    offender_member_id VARCHAR(32) REFERENCES members(id) ON DELETE SET NULL,
    restorer_member_id VARCHAR(32) REFERENCES members(id) ON DELETE SET NULL,
    attributed_member_id VARCHAR(32) REFERENCES members(id) ON DELETE SET NULL,
    attributed_member_name VARCHAR(120) NOT NULL DEFAULT 'Unattributed',
    attributed_member_number VARCHAR(32),
    attribution_status VARCHAR(32) NOT NULL DEFAULT 'CONFIRMED',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.95,
    attribution_margin DOUBLE PRECISION NOT NULL DEFAULT 0.45,
    points_delta INTEGER NOT NULL DEFAULT 0,
    rule_id VARCHAR(32),
    clip_url VARCHAR(512),
    snapshot_url VARCHAR(512),
    clip_duration_sec INTEGER NOT NULL DEFAULT 12,
    audit_date VARCHAR(32) NOT NULL DEFAULT 'Oct 24, 2024',
    display_time VARCHAR(32) NOT NULL DEFAULT '18:42:10 EDT',
    endorsed_by_admin BOOLEAN NOT NULL DEFAULT FALSE,
    event_metadata JSON NOT NULL DEFAULT '{}'::json,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_events_outcome_category CHECK (outcome_category IN ('RESTORED', 'NON_COMPLIANT', 'INCONCLUSIVE')),
    CONSTRAINT ck_events_attribution_status CHECK (attribution_status IN ('CONFIRMED', 'INCONCLUSIVE', 'OVERRIDDEN')),
    CONSTRAINT ck_events_confidence_range CHECK (confidence >= 0.0 AND confidence <= 1.0)
);
CREATE INDEX IF NOT EXISTS ix_events_station_outcome ON events(station_id, outcome_category);
CREATE INDEX IF NOT EXISTS ix_events_camera_created ON events(camera_id, created_at);

CREATE TABLE IF NOT EXISTS system_policies (
    id VARCHAR(32) PRIMARY KEY DEFAULT 'DEFAULT_POLICY',
    equipment_grace_timer_sec INTEGER NOT NULL DEFAULT 180,
    displacement_window_sec INTEGER NOT NULL DEFAULT 300,
    scoring_mode VARCHAR(64) NOT NULL DEFAULT 'Incentive-Only',
    daily_digest_recipients VARCHAR(256) NOT NULL DEFAULT 'ops@apexfitness.com, gm@apexfitness.com',
    digest_schedule_time VARCHAR(32) NOT NULL DEFAULT '06:00 AM',
    min_state_confidence DOUBLE PRECISION NOT NULL DEFAULT 0.70,
    min_attribution_margin DOUBLE PRECISION NOT NULL DEFAULT 0.20,
    sign_off_status VARCHAR(32) NOT NULL DEFAULT 'Audited',
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS daily_compliance_logs (
    id VARCHAR(32) PRIMARY KEY,
    date_label VARCHAR(32) NOT NULL UNIQUE,
    short_label VARCHAR(16) NOT NULL,
    total_events INTEGER NOT NULL,
    restorations INTEGER NOT NULL,
    issues INTEGER NOT NULL,
    inconclusive INTEGER NOT NULL,
    compliance_rate DOUBLE PRECISION NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'Finalized'
);

CREATE TABLE IF NOT EXISTS roi_configs (
    id VARCHAR(32) PRIMARY KEY DEFAULT 'DEFAULT_ROI',
    staff_intervention_minutes DOUBLE PRECISION NOT NULL DEFAULT 3.5,
    hourly_wage_usd DOUBLE PRECISION NOT NULL DEFAULT 22.0,
    dumbbell_matrix_compliance DOUBLE PRECISION NOT NULL DEFAULT 82.4,
    dumbbell_monthly_reracks INTEGER NOT NULL DEFAULT 1728,
    heavy_plate_compliance DOUBLE PRECISION NOT NULL DEFAULT 71.8,
    total_restorations_mtd INTEGER NOT NULL DEFAULT 2980,
    self_restoration_rate DOUBLE PRECISION NOT NULL DEFAULT 77.6,
    dumbbell_share_pct DOUBLE PRECISION NOT NULL DEFAULT 58.0,
    plate_share_pct DOUBLE PRECISION NOT NULL DEFAULT 42.0,
    monthly_progression JSON NOT NULL DEFAULT '[]'::json,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS member_point_transactions (
    id VARCHAR(36) PRIMARY KEY,
    member_id VARCHAR(32) NOT NULL REFERENCES members(id) ON DELETE CASCADE,
    event_id VARCHAR(36) REFERENCES events(id) ON DELETE SET NULL,
    rule_id VARCHAR(32) REFERENCES rules(id) ON DELETE SET NULL,
    points_delta INTEGER NOT NULL,
    balance_after INTEGER NOT NULL,
    reason VARCHAR(160) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_point_tx_member_created ON member_point_transactions(member_id, created_at);

CREATE TABLE IF NOT EXISTS video_inference_jobs (
    id VARCHAR(36) PRIMARY KEY,
    camera_id VARCHAR(32) NOT NULL REFERENCES cameras(id) ON DELETE CASCADE,
    station_id VARCHAR(32) NOT NULL REFERENCES stations(id) ON DELETE CASCADE,
    source_video VARCHAR(256) NOT NULL,
    annotated_video_url VARCHAR(512) NOT NULL,
    keyframe_snapshot_url VARCHAR(512) NOT NULL,
    sampled_frames INTEGER NOT NULL DEFAULT 0,
    processing_time_sec DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    final_station_state VARCHAR(32) NOT NULL DEFAULT 'COMPLIANT',
    class_summary JSON NOT NULL DEFAULT '{}'::json,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_video_jobs_camera_created ON video_inference_jobs(camera_id, created_at);
