CREATE TABLE dataset_display_names (
    dataset_id   TEXT PRIMARY KEY NOT NULL CHECK (length(dataset_id) BETWEEN 1 AND 256),
    display_name TEXT NOT NULL CHECK (length(trim(display_name)) BETWEEN 1 AND 120),
    updated_at   TEXT NOT NULL
);
