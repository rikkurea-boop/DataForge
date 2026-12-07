CREATE TABLE worker_jobs (
    job_id                  TEXT PRIMARY KEY,
    submission_key          TEXT NOT NULL UNIQUE,
    submission_schema_id    TEXT NOT NULL
                            CHECK (submission_schema_id = 'dataforge.m8.submission.v1'),
    expected_task_count     INTEGER NOT NULL CHECK (expected_task_count >= 1),
    expected_task_set_hash  TEXT NOT NULL
                            CHECK (
                                length(expected_task_set_hash) = 71
                                AND substr(expected_task_set_hash, 1, 7) = 'sha256:'
                            ),
    retry_policy_id         TEXT NOT NULL CHECK (length(retry_policy_id) > 0),
    state                   TEXT NOT NULL
                            CHECK (state IN (
                                'QUEUED', 'RUNNING', 'CANCELLING',
                                'COMPLETE', 'PARTIAL', 'FAILED', 'CANCELLED'
                            )),
    state_version           INTEGER NOT NULL DEFAULT 1 CHECK (state_version >= 1),
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL
);

CREATE TABLE worker_tasks (
    job_id                  TEXT NOT NULL
                            REFERENCES worker_jobs(job_id)
                            ON DELETE RESTRICT ON UPDATE NO ACTION,
    task_id                 TEXT NOT NULL,
    task_kind               TEXT NOT NULL
                            CHECK (task_kind IN ('SOURCE_PROFILE', 'REVIEW_REPLACEMENT')),
    work_identity_hash      TEXT NOT NULL,
    work_spec_artifact_id   TEXT
                            REFERENCES artifacts(artifact_id)
                            ON DELETE RESTRICT ON UPDATE NO ACTION,
    review_id               TEXT
                            REFERENCES review_items(review_id)
                            ON DELETE RESTRICT ON UPDATE NO ACTION,
    decision_id             TEXT
                            REFERENCES review_decisions(decision_id)
                            ON DELETE RESTRICT ON UPDATE NO ACTION,
    state                   TEXT NOT NULL
                            CHECK (state IN (
                                'PENDING', 'RUNNING', 'RETRYABLE',
                                'SUCCEEDED', 'FAILED', 'CANCELLED'
                            )),
    result_artifact_id      TEXT
                            REFERENCES artifacts(artifact_id)
                            ON DELETE RESTRICT ON UPDATE NO ACTION,
    state_version           INTEGER NOT NULL DEFAULT 1 CHECK (state_version >= 1),
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL,
    PRIMARY KEY (job_id, task_id),
    UNIQUE (job_id, work_identity_hash),
    CHECK (
        (task_kind = 'SOURCE_PROFILE'
            AND work_spec_artifact_id IS NOT NULL
            AND review_id IS NULL
            AND decision_id IS NULL)
        OR
        (task_kind = 'REVIEW_REPLACEMENT'
            AND work_spec_artifact_id IS NULL
            AND review_id IS NOT NULL
            AND decision_id IS NOT NULL)
    ),
    CHECK (
        (state = 'SUCCEEDED' AND result_artifact_id IS NOT NULL)
        OR
        (state <> 'SUCCEEDED' AND result_artifact_id IS NULL)
    )
);

CREATE TABLE worker_task_attempts (
    job_id                  TEXT NOT NULL,
    task_id                 TEXT NOT NULL,
    fencing_generation      INTEGER NOT NULL CHECK (fencing_generation >= 1),
    owner_instance_id       TEXT NOT NULL CHECK (length(owner_instance_id) > 0),
    process_id              INTEGER NOT NULL CHECK (process_id >= 1),
    run_id                  TEXT
                            REFERENCES runs(run_id)
                            ON DELETE RESTRICT ON UPDATE NO ACTION,
    outcome                 TEXT NOT NULL
                            CHECK (outcome IN (
                                'RUNNING', 'SUCCEEDED', 'RETRYABLE_FAILURE',
                                'TERMINAL_FAILURE', 'INTERRUPTED', 'CANCELLED'
                            )),
    diagnostic_code         TEXT
                            CHECK (
                                diagnostic_code IS NULL
                                OR diagnostic_code GLOB 'DF[0-9][0-9][0-9]'
                            ),
    started_at              TEXT NOT NULL,
    finished_at             TEXT,
    PRIMARY KEY (job_id, task_id, fencing_generation),
    FOREIGN KEY (job_id, task_id)
        REFERENCES worker_tasks(job_id, task_id)
        ON DELETE RESTRICT ON UPDATE NO ACTION,
    CHECK (
        (outcome = 'RUNNING' AND finished_at IS NULL)
        OR
        (outcome <> 'RUNNING' AND finished_at IS NOT NULL)
    ),
    CHECK (
        (outcome IN ('RETRYABLE_FAILURE', 'TERMINAL_FAILURE')
            AND diagnostic_code IS NOT NULL)
        OR
        (outcome NOT IN ('RETRYABLE_FAILURE', 'TERMINAL_FAILURE')
            AND diagnostic_code IS NULL)
    )
);

CREATE TABLE worker_task_events (
    event_id                INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id                  TEXT NOT NULL,
    task_id                 TEXT NOT NULL,
    fencing_generation      INTEGER,
    event_type              TEXT NOT NULL
                            CHECK (event_type IN (
                                'TASK_CREATED', 'CLAIMED', 'SUCCEEDED',
                                'RETRYABLE_FAILURE', 'TERMINAL_FAILURE',
                                'REASSIGNED', 'CANCELLED',
                                'STALE_COMPLETION_REJECTED',
                                'ACCOUNTING_RECONCILED'
                            )),
    diagnostic_code         TEXT
                            CHECK (
                                diagnostic_code IS NULL
                                OR diagnostic_code GLOB 'DF[0-9][0-9][0-9]'
                            ),
    created_at              TEXT NOT NULL,
    FOREIGN KEY (job_id, task_id)
        REFERENCES worker_tasks(job_id, task_id)
        ON DELETE RESTRICT ON UPDATE NO ACTION,
    FOREIGN KEY (job_id, task_id, fencing_generation)
        REFERENCES worker_task_attempts(job_id, task_id, fencing_generation)
        ON DELETE RESTRICT ON UPDATE NO ACTION
);

CREATE INDEX idx_worker_jobs_state_updated
    ON worker_jobs(state, updated_at, job_id);
CREATE INDEX idx_worker_tasks_job_state
    ON worker_tasks(job_id, state, task_id);
CREATE INDEX idx_worker_tasks_state_job
    ON worker_tasks(state, job_id, task_id);
CREATE UNIQUE INDEX uq_worker_task_one_running_attempt
    ON worker_task_attempts(job_id, task_id)
    WHERE outcome = 'RUNNING';
CREATE INDEX idx_worker_task_attempts_outcome
    ON worker_task_attempts(job_id, outcome, fencing_generation);
CREATE INDEX idx_worker_task_events_task
    ON worker_task_events(job_id, task_id, event_id);
CREATE INDEX idx_worker_task_events_type
    ON worker_task_events(event_type, event_id);
