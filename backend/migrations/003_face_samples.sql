-- Additive: existing face_templates embeddings remain valid legacy enrollments.
CREATE TABLE IF NOT EXISTS face_samples (
    member_id VARCHAR(32) NOT NULL REFERENCES face_templates(member_id) ON DELETE CASCADE,
    pose VARCHAR(16) NOT NULL CHECK (pose IN ('front', 'left', 'right')),
    embedding JSON NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (member_id, pose)
);
