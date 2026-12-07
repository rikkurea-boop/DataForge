from __future__ import annotations

from dataclasses import dataclass

from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.asset import SourceAsset


@dataclass(frozen=True)
class MediaSourceInput:
    asset: SourceAsset
    artifact: Artifact
    ref: ArtifactRef


@dataclass(frozen=True)
class PublishedMediaArtifact:
    source_asset_id: str
    artifact: Artifact
    ref: ArtifactRef


@dataclass(frozen=True)
class RecordArtifact:
    source_asset_id: str
    artifact: Artifact
    ref: ArtifactRef
    record_count: int
