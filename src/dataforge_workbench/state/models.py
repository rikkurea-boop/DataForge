from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from dataforge_workbench.domain.artifact import Artifact, ArtifactRef


class RunState(StrEnum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class StageExecutionState(StrEnum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    pipeline_name: str
    state: RunState
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StageExecutionRecord:
    stage_execution_id: str
    run_id: str
    stage_index: int
    stage_class: str
    stage_version: str
    signature_schema_version: str
    stage_signature: str
    input_dependency_hashes: tuple[str, ...]
    attempt: int
    state: StageExecutionState
    cache_hit: bool
    started_at: str
    finished_at: str | None


@dataclass(frozen=True)
class CacheSnapshot:
    stage_signature: str
    producer: StageExecutionRecord
    outputs: tuple[ArtifactRef, ...]


@dataclass(frozen=True)
class ArtifactRecord:
    artifact: Artifact
    published_at: str


def artifact_from_row(row: Any) -> Artifact:
    return Artifact(
        artifact_id=row["artifact_id"],
        content_hash=row["content_hash"],
        size_bytes=row["size_bytes"],
        media_type=row["media_type"],
        schema_id=row["schema_id"],
        schema_version=row["schema_version"],
        producer_stage_signature=row["producer_stage_signature"],
        source_asset_id=row["source_asset_id"],
        metadata=_load_json_object(row["metadata_json"]),
        provenance=_load_json_object(row["provenance_json"]),
    )


def _load_json_object(value: str) -> dict[str, Any]:
    import json

    loaded = json.loads(value)
    if not isinstance(loaded, dict):
        raise TypeError("Artifact metadata must be a JSON object")
    return loaded
