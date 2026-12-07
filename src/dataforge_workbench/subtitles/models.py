from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.asset import SourceAsset


@dataclass(frozen=True)
class SubtitleSourceInput:
    asset: SourceAsset
    artifact: Artifact
    ref: ArtifactRef


SubtitleFormat = Literal["srt", "webvtt", "ass", "ssa"]


@dataclass(frozen=True)
class SubtitleCue:
    source_cue_ordinal: int
    start_ms: int
    end_ms: int
    content: str
    speaker_id: str | None = None
    speaker_source: str | None = None
    voice_labels: tuple[str, ...] = ()
    cue_identifier: str | None = None
