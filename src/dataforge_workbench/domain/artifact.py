from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._immutable import freeze_json


@dataclass(frozen=True)
class ArtifactRef:
    artifact_id: str
    content_hash: str


@dataclass(frozen=True)
class ArtifactStat:
    size_bytes: int


@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    content_hash: str
    size_bytes: int
    media_type: str
    schema_id: str | None = None
    schema_version: str | None = None
    producer_stage_signature: str | None = None
    source_asset_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", freeze_json(self.metadata))
        object.__setattr__(self, "provenance", freeze_json(self.provenance))
