CREATE TABLE external_jobs (
    job_id                 TEXT PRIMARY KEY,
    stage_id               TEXT NOT NULL,
    batch_identity         TEXT NOT NULL,
    attempt                INTEGER NOT NULL CHECK (attempt >= 1),

    provider_adapter_id    TEXT NOT NULL,
    provider_id            TEXT NOT NULL,
    model_id               TEXT NOT NULL,
    provider_job_id        TEXT,

    status                 TEXT NOT NULL CHECK (
        status IN ('PREPARED','PENDING','PARTIAL','READY',
                   'IMPORTED','INVALID','FAILED')
    ),

    request_artifact_id    TEXT NOT NULL
                           REFERENCES artifacts(artifact_id)
                           ON DELETE RESTRICT,
    request_artifact_hash  TEXT NOT NULL CHECK (
        request_artifact_hash LIKE 'sha256:%'
    ),

    response_artifact_id   TEXT
                           REFERENCES artifacts(artifact_id)
                           ON DELETE RESTRICT,
    response_artifact_hash TEXT,

    expected_records       INTEGER NOT NULL CHECK (expected_records >= 0),
    received_records       INTEGER NOT NULL CHECK (
        received_records >= 0 AND received_records <= expected_records
    ),

    submission_intent_id   TEXT,
    submission_started_at  TEXT,

    metadata_json          TEXT NOT NULL,
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL,
    version                INTEGER NOT NULL CHECK (version >= 1),

    UNIQUE (batch_identity, attempt),

    CHECK (
      (response_artifact_id IS NULL AND response_artifact_hash IS NULL)
      OR
      (response_artifact_id IS NOT NULL AND response_artifact_hash IS NOT NULL)
    ),

    CHECK (
      (submission_intent_id IS NULL AND submission_started_at IS NULL)
      OR
      (submission_intent_id IS NOT NULL AND submission_started_at IS NOT NULL)
    )
);

CREATE INDEX idx_external_jobs_batch_attempt
ON external_jobs(batch_identity, attempt DESC);

CREATE INDEX idx_external_jobs_status
ON external_jobs(status);

CREATE UNIQUE INDEX idx_external_jobs_provider_job
ON external_jobs(provider_adapter_id, provider_job_id)
WHERE provider_job_id IS NOT NULL;

CREATE TABLE external_request_cache_entries (
    request_signature      TEXT PRIMARY KEY,
    provider_id             TEXT NOT NULL,
    model_id                TEXT NOT NULL,
    prompt_id               TEXT NOT NULL,
    prompt_version          TEXT NOT NULL,

    result_artifact_id      TEXT NOT NULL
                            REFERENCES artifacts(artifact_id)
                            ON DELETE RESTRICT,
    result_artifact_hash    TEXT NOT NULL CHECK (
        result_artifact_hash LIKE 'sha256:%'
    ),
    result_request_id       TEXT NOT NULL,
    result_ordinal          INTEGER NOT NULL CHECK (result_ordinal >= 0),
    created_at              TEXT NOT NULL,

    UNIQUE (result_artifact_id, result_request_id)
);

CREATE INDEX idx_external_request_cache_result_artifact
ON external_request_cache_entries(result_artifact_id, result_ordinal);
