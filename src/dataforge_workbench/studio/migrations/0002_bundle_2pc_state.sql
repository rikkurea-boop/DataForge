CREATE TABLE multimodal_bundle_commits (
    bundle_id               TEXT PRIMARY KEY,
    bundle_digest           TEXT NOT NULL,
    manifest_artifact_id    TEXT NOT NULL,
    shard_artifact_ids_json TEXT NOT NULL DEFAULT '[]',
    commit_state            TEXT NOT NULL CHECK (commit_state IN ('preparing', 'committed', 'aborted', 'corrupt')),
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL
);

CREATE INDEX idx_multimodal_bundle_commits_state
    ON multimodal_bundle_commits(commit_state);
