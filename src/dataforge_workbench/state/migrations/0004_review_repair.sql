CREATE TABLE review_items (
    review_id TEXT PRIMARY KEY,
    selection_id TEXT NOT NULL UNIQUE,
    candidate_id TEXT NOT NULL,
    candidate_artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    candidate_artifact_hash TEXT NOT NULL,
    qa_result_id TEXT NOT NULL,
    qa_artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    qa_artifact_hash TEXT NOT NULL,
    selection_artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    selection_artifact_hash TEXT NOT NULL,
    qa_status TEXT NOT NULL CHECK (qa_status IN ('REJECT','SUSPICIOUS')),
    state TEXT NOT NULL CHECK (state IN ('OPEN','CLAIMED','DECIDED','CANCELLED','INVALID')),
    claim_actor_ref TEXT,
    decision_id TEXT,
    decision_evidence_artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    decision_evidence_artifact_hash TEXT,
    replacement_candidate_id TEXT,
    replacement_artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    replacement_artifact_hash TEXT,
    reqa_result_id TEXT,
    reqa_artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    reqa_artifact_hash TEXT,
    accepted_artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    accepted_artifact_hash TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    version INTEGER NOT NULL CHECK (version >= 1),
    CHECK ((state = 'CLAIMED' AND claim_actor_ref IS NOT NULL) OR state <> 'CLAIMED'),
    CHECK ((decision_evidence_artifact_id IS NULL AND decision_evidence_artifact_hash IS NULL) OR (decision_evidence_artifact_id IS NOT NULL AND decision_evidence_artifact_hash IS NOT NULL)),
    CHECK ((replacement_artifact_id IS NULL AND replacement_artifact_hash IS NULL) OR (replacement_artifact_id IS NOT NULL AND replacement_artifact_hash IS NOT NULL)),
    CHECK ((reqa_artifact_id IS NULL AND reqa_artifact_hash IS NULL) OR (reqa_artifact_id IS NOT NULL AND reqa_artifact_hash IS NOT NULL)),
    CHECK ((accepted_artifact_id IS NULL AND accepted_artifact_hash IS NULL) OR (accepted_artifact_id IS NOT NULL AND accepted_artifact_hash IS NOT NULL))
);

CREATE INDEX idx_review_items_state ON review_items(state);
CREATE INDEX idx_review_items_candidate ON review_items(candidate_id);
CREATE INDEX idx_review_items_qa ON review_items(qa_result_id);

CREATE TABLE review_decisions (
    decision_id TEXT PRIMARY KEY,
    review_id TEXT NOT NULL UNIQUE REFERENCES review_items(review_id) ON DELETE RESTRICT,
    candidate_id TEXT NOT NULL,
    qa_result_id TEXT NOT NULL,
    expected_item_version INTEGER NOT NULL CHECK (expected_item_version >= 1),
    action TEXT NOT NULL CHECK (action IN ('ACCEPT','EDIT','REJECT')),
    semantic_hash TEXT NOT NULL,
    edit_value_hash TEXT,
    reason_codes_json TEXT NOT NULL,
    decision_evidence_artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    decision_evidence_artifact_hash TEXT NOT NULL,
    decision_ordinal INTEGER NOT NULL CHECK (decision_ordinal >= 0),
    review_package_id TEXT NOT NULL,
    review_package_artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    review_package_artifact_hash TEXT NOT NULL,
    actor_ref TEXT,
    accepted_at TEXT NOT NULL
);

CREATE INDEX idx_review_decisions_artifact ON review_decisions(decision_evidence_artifact_id, decision_ordinal);

CREATE TABLE review_events (
    review_id TEXT NOT NULL REFERENCES review_items(review_id) ON DELETE RESTRICT,
    event_seq INTEGER NOT NULL CHECK (event_seq >= 1),
    event_type TEXT NOT NULL CHECK (event_type IN ('ITEM_CREATED','CLAIMED','RELEASED','DECISION_ACCEPTED','CANCELLED','INVALIDATED','REPLACEMENT_MATERIALIZED','REQA_LINKED')),
    item_version INTEGER NOT NULL CHECK (item_version >= 1),
    state_after TEXT NOT NULL CHECK (state_after IN ('OPEN','CLAIMED','DECIDED','CANCELLED','INVALID')),
    decision_id TEXT,
    related_candidate_id TEXT,
    artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    artifact_hash TEXT,
    secondary_artifact_id TEXT REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    secondary_artifact_hash TEXT,
    reason_code TEXT,
    actor_ref TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (review_id, event_seq),
    CHECK (event_seq = item_version),
    CHECK ((artifact_id IS NULL AND artifact_hash IS NULL) OR (artifact_id IS NOT NULL AND artifact_hash IS NOT NULL)),
    CHECK ((secondary_artifact_id IS NULL AND secondary_artifact_hash IS NULL) OR (secondary_artifact_id IS NOT NULL AND secondary_artifact_hash IS NOT NULL))
);

CREATE INDEX idx_review_events_type ON review_events(event_type);
