CREATE TABLE schema_migrations (
    version    INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    checksum   TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE impact_artifacts (
    artifact_id     TEXT PRIMARY KEY,
    content_digest  TEXT NOT NULL,
    lora_scale      REAL NOT NULL CHECK (lora_scale >= 0),
    adapter_enabled INTEGER NOT NULL CHECK (adapter_enabled IN (0, 1)),
    created_at      TEXT NOT NULL,
    record_json     TEXT NOT NULL
);

CREATE UNIQUE INDEX idx_impact_artifacts_content_digest
    ON impact_artifacts(content_digest);

CREATE TABLE impact_artifact_sources (
    source_path TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES impact_artifacts(artifact_id)
);

CREATE TABLE impact_eval_runs (
    eval_id      TEXT PRIMARY KEY,
    artifact_id  TEXT NOT NULL REFERENCES impact_artifacts(artifact_id),
    stale        INTEGER NOT NULL CHECK (stale IN (0, 1)),
    stale_reason TEXT,
    created_at   TEXT NOT NULL,
    record_json  TEXT NOT NULL
);

CREATE INDEX idx_impact_eval_runs_artifact_id ON impact_eval_runs(artifact_id);

CREATE TABLE impact_eval_samples (
    eval_id     TEXT NOT NULL REFERENCES impact_eval_runs(eval_id) ON DELETE CASCADE,
    sample_id   TEXT NOT NULL,
    position    INTEGER NOT NULL,
    record_json TEXT NOT NULL,
    PRIMARY KEY (eval_id, sample_id)
);

CREATE INDEX idx_impact_eval_samples_position ON impact_eval_samples(eval_id, position);

CREATE TABLE impact_comparisons (
    comparison_id     TEXT PRIMARY KEY,
    baseline_eval_id  TEXT NOT NULL REFERENCES impact_eval_runs(eval_id),
    candidate_eval_id TEXT NOT NULL REFERENCES impact_eval_runs(eval_id),
    created_at        TEXT NOT NULL,
    record_json       TEXT NOT NULL
);

CREATE INDEX idx_impact_comparisons_eval_pair
    ON impact_comparisons(baseline_eval_id, candidate_eval_id);

CREATE TABLE impact_lora_sweeps (
    sweep_id    TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES impact_artifacts(artifact_id),
    created_at  TEXT NOT NULL,
    record_json TEXT NOT NULL
);

CREATE INDEX idx_impact_lora_sweeps_artifact_id ON impact_lora_sweeps(artifact_id);
