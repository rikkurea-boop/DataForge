CREATE TABLE source_materializations (
    materialization_id  TEXT PRIMARY KEY,

    connector_kind      TEXT NOT NULL
                        CHECK (length(connector_kind) > 0),

    connection_id       TEXT NOT NULL
                        CHECK (length(connection_id) > 0),

    source_id           TEXT NOT NULL
                        CHECK (length(source_id) > 0),

    source_locator      TEXT NOT NULL
                        CHECK (length(source_locator) > 0),

    source_version      TEXT,

    content_hash        TEXT NOT NULL
                        CHECK (content_hash LIKE 'sha256:%'),

    source_asset_id     TEXT NOT NULL
                        CHECK (length(source_asset_id) > 0),

    artifact_id         TEXT NOT NULL
                        REFERENCES artifacts(artifact_id)
                        ON DELETE RESTRICT,

    generation          INTEGER NOT NULL
                        CHECK (generation >= 1),

    metadata_json       TEXT NOT NULL,

    provenance_json     TEXT NOT NULL,

    materialized_at     TEXT NOT NULL,

    UNIQUE (source_asset_id, generation),
    UNIQUE (source_asset_id, artifact_id)
);

CREATE INDEX idx_source_materializations_source_version
    ON source_materializations(source_id, source_version, generation);

CREATE INDEX idx_source_materializations_asset_generation
    ON source_materializations(source_asset_id, generation DESC);

CREATE INDEX idx_source_materializations_connection_locator
    ON source_materializations(connection_id, source_locator);
