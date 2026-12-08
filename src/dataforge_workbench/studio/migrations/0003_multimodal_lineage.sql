CREATE TABLE IF NOT EXISTS asset_lineage_edges (
    child_digest  TEXT NOT NULL,
    parent_digest TEXT NOT NULL,
    relation      TEXT NOT NULL DEFAULT 'derived_from',
    created_at    TEXT NOT NULL,
    PRIMARY KEY (child_digest, parent_digest)
);

CREATE INDEX IF NOT EXISTS idx_asset_lineage_edges_parent
    ON asset_lineage_edges(parent_digest);

CREATE TABLE IF NOT EXISTS asset_fingerprints (
    asset_digest            TEXT PRIMARY KEY,
    perceptual_hash         TEXT,
    audio_fingerprint       TEXT,
    text_shingle_sig        TEXT,
    source_media_digest     TEXT,
    segment_start_ms        INTEGER,
    segment_end_ms          INTEGER,
    lineage_unverified_root INTEGER NOT NULL DEFAULT 0
);

INSERT OR IGNORE INTO asset_lineage_edges (child_digest, parent_digest, created_at)
SELECT asset_digest, parent_digest, created_at
FROM multimodal_assets
WHERE parent_digest IS NOT NULL;

INSERT OR IGNORE INTO asset_fingerprints (asset_digest, lineage_unverified_root)
SELECT DISTINCT edge.parent_digest, 1
FROM asset_lineage_edges AS edge
LEFT JOIN multimodal_assets AS asset ON asset.asset_digest = edge.parent_digest
WHERE asset.asset_digest IS NULL;
