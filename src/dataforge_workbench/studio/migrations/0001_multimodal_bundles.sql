CREATE TABLE schema_migrations (
    version      INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    checksum     TEXT NOT NULL,
    applied_at   TEXT NOT NULL
);

CREATE TABLE multimodal_assets (
    asset_digest          TEXT PRIMARY KEY,
    artifact_id           TEXT NOT NULL UNIQUE,
    media_type            TEXT NOT NULL,
    byte_size             INTEGER NOT NULL CHECK (byte_size >= 0),
    metadata_json         TEXT NOT NULL DEFAULT '{}',
    rights_json           TEXT NOT NULL DEFAULT '{}',
    parent_digest         TEXT,
    transform_fingerprint TEXT NOT NULL DEFAULT '',
    created_at            TEXT NOT NULL
);

CREATE INDEX idx_multimodal_assets_parent
    ON multimodal_assets(parent_digest);

CREATE TABLE multimodal_bundles (
    bundle_id            TEXT PRIMARY KEY,
    schema_version       TEXT NOT NULL,
    modality             TEXT NOT NULL CHECK (modality IN ('text', 'vlm', 'audio_stt')),
    bundle_digest        TEXT NOT NULL,
    manifest_artifact_id TEXT NOT NULL,
    shard_count          INTEGER NOT NULL CHECK (shard_count >= 1),
    sample_count         INTEGER NOT NULL CHECK (sample_count >= 0),
    total_asset_bytes    INTEGER NOT NULL CHECK (total_asset_bytes >= 0),
    created_at           TEXT NOT NULL
);

CREATE TABLE multimodal_bundle_assets (
    bundle_id    TEXT NOT NULL REFERENCES multimodal_bundles(bundle_id) ON DELETE CASCADE,
    asset_digest TEXT NOT NULL REFERENCES multimodal_assets(asset_digest) ON DELETE RESTRICT,
    rel_path     TEXT NOT NULL,
    split        TEXT NOT NULL CHECK (split IN ('train', 'val', 'test')),
    split_group  TEXT NOT NULL,
    PRIMARY KEY (bundle_id, rel_path)
);

CREATE INDEX idx_multimodal_bundle_assets_digest
    ON multimodal_bundle_assets(asset_digest);
