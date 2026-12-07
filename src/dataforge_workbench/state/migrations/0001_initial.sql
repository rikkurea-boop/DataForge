CREATE TABLE schema_migrations (
    version      INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    checksum     TEXT NOT NULL,
    applied_at   TEXT NOT NULL
);

CREATE TABLE runs (
    run_id         TEXT PRIMARY KEY,
    pipeline_name  TEXT NOT NULL,
    state          TEXT NOT NULL
                   CHECK (state IN ('RUNNING', 'SUCCEEDED', 'FAILED')),
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);

CREATE TABLE stage_executions (
    stage_execution_id           TEXT PRIMARY KEY,
    run_id                       TEXT NOT NULL
                                 REFERENCES runs(run_id) ON DELETE CASCADE,
    stage_index                  INTEGER NOT NULL CHECK (stage_index >= 0),
    stage_class                  TEXT NOT NULL,
    stage_version                TEXT NOT NULL,
    signature_schema_version     TEXT NOT NULL,
    stage_signature              TEXT NOT NULL,
    input_dependency_hashes_json TEXT NOT NULL,
    attempt                      INTEGER NOT NULL CHECK (attempt >= 1),
    state                        TEXT NOT NULL
                                 CHECK (
                                   state IN (
                                     'RUNNING',
                                     'SUCCEEDED',
                                     'FAILED',
                                     'INTERRUPTED'
                                   )
                                 ),
    cache_hit                    INTEGER NOT NULL DEFAULT 0
                                 CHECK (cache_hit IN (0, 1)),
    started_at                   TEXT NOT NULL,
    finished_at                  TEXT,
    UNIQUE (run_id, stage_index, attempt),
    CHECK (cache_hit = 0 OR state = 'SUCCEEDED')
);

CREATE INDEX idx_stage_executions_run_stage_attempt
ON stage_executions(run_id, stage_index, attempt DESC);

CREATE TABLE artifacts (
    artifact_id                TEXT PRIMARY KEY,
    content_hash               TEXT NOT NULL,
    size_bytes                 INTEGER NOT NULL CHECK (size_bytes >= 0),
    media_type                 TEXT NOT NULL,
    schema_id                  TEXT,
    schema_version             TEXT,
    producer_stage_signature   TEXT,
    source_asset_id            TEXT,
    metadata_json              TEXT NOT NULL,
    provenance_json            TEXT NOT NULL,
    published_at               TEXT NOT NULL
);

CREATE TABLE stage_execution_outputs (
    stage_execution_id  TEXT NOT NULL
                        REFERENCES stage_executions(stage_execution_id)
                        ON DELETE CASCADE,
    ordinal             INTEGER NOT NULL CHECK (ordinal >= 0),
    artifact_id         TEXT NOT NULL
                        REFERENCES artifacts(artifact_id),
    PRIMARY KEY (stage_execution_id, ordinal)
);

CREATE TABLE stage_cache_entries (
    stage_signature              TEXT PRIMARY KEY,
    producer_stage_execution_id  TEXT NOT NULL
                                 REFERENCES stage_executions(stage_execution_id),
    created_at                   TEXT NOT NULL
);
