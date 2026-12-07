from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.asset import SourceAsset


@dataclass(frozen=True)
class DocumentSourceInput:
    """Internal input DTO for the M5 stages.

    The ArtifactRef is the only byte boundary.  ``SourceAsset.source_locator``
    is retained solely as provenance/suffix-hint metadata and is never opened.
    """

    asset: SourceAsset
    artifact: Artifact
    ref: ArtifactRef


@dataclass(frozen=True)
class ParsedDocumentBlock:
    content: str
    block_type: str
    page_number: int | None = None
    page_end: int | None = None
    slide_number: int | None = None
    section_path: tuple[str, ...] = ()
    heading_level: int | None = None
    extensions: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentParseSummary:
    page_count: int | None = None
    slide_count: int | None = None
    textual_block_count: int = 0
    ocr_required: bool = False


@dataclass(frozen=True)
class DocumentParseResult:
    blocks: Iterable[ParsedDocumentBlock]
    summary: DocumentParseSummary


@dataclass(frozen=True)
class BackendDescriptor:
    backend_id: str
    available: bool
    runtime_fingerprint: str | None
    artifacts_fingerprint: str | None = None


def source_asset_id(source: DocumentSourceInput) -> str:
    return source.asset.id


def source_artifact_id(source: DocumentSourceInput) -> str:
    return source.artifact.artifact_id


def document_suffix(path: Path) -> str:
    return path.suffix.lower()
