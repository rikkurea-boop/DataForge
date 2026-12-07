from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.record_ndjson import iter_record_ndjson
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.documents import (
    DoclingBackend,
    DocumentParseConfig,
    PlainTextBackend,
    UnstructuredBackend,
)
from dataforge_workbench.documents._common import BLOCK_TYPES, canonical_json
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.diagnostic import DiagnosticFinding

from .catalog import make_finding


def document_doctor(
    *,
    policy: str = "docling_then_unstructured",
    artifacts_path: Path | str | None = None,
) -> tuple[dict[str, Any], tuple[DiagnosticFinding, ...]]:
    try:
        config = DocumentParseConfig(backend_policy=policy)  # type: ignore[arg-type]
    except ValueError:
        return {"policy": policy, "ocr_enabled": False}, (
            make_finding("DF231", evidence={"reason": "POLICY_INVALID"}),
        )
    docling = DoclingBackend(artifacts_path)
    unstructured = UnstructuredBackend()
    plaintext = PlainTextBackend()
    descriptors = {
        "docling": {
            "available": docling.is_available(),
            "runtime_fingerprint": docling.runtime_fingerprint
            if docling.is_available()
            else None,
            "artifacts_fingerprint": docling.artifacts_fingerprint
            if docling.is_available()
            else None,
        },
        "unstructured": {
            "available": unstructured.is_available(),
            "runtime_fingerprint": unstructured.runtime_fingerprint
            if unstructured.is_available()
            else None,
            "artifacts_fingerprint": None,
        },
        "plaintext": {
            "available": plaintext.is_available(),
            "runtime_fingerprint": plaintext.runtime_fingerprint,
            "artifacts_fingerprint": None,
        },
    }
    findings: list[DiagnosticFinding] = []
    if policy == "docling" and not descriptors["docling"]["available"]:
        findings.append(make_finding("DF231", evidence={"backend_id": "docling"}))
    if policy == "unstructured" and not descriptors["unstructured"]["available"]:
        findings.append(make_finding("DF231", evidence={"backend_id": "unstructured"}))
    if (
        policy == "docling_then_unstructured"
        and not descriptors["docling"]["available"]
        and not descriptors["unstructured"]["available"]
    ):
        findings.append(
            make_finding(
                "DF231", evidence={"backend_id": "docling", "reason": "NO_RICH_BACKEND"}
            )
        )
    return {
        "policy": config.backend_policy,
        "ocr_enabled": False,
        "backends": descriptors,
    }, tuple(findings)


def _parsed_id(
    record: Any, *, asset_id: str, source_hash: str, parser_identity: str
) -> str:
    metadata = dict(record.metadata)
    payload = {
        "schema": "dataforge.document-record.v1",
        "asset_id": asset_id,
        "source_artifact_hash": source_hash,
        "parser_identity": parser_identity,
        "sequence_index": metadata.get("sequence_index"),
        "block_type": metadata.get("block_type"),
        "structure_locator": {
            "page_number": metadata.get("page_number"),
            "page_end": metadata.get("page_end"),
            "slide_number": metadata.get("slide_number"),
            "section_path": metadata.get("section_path"),
            "heading_level": metadata.get("heading_level"),
        },
        "content": record.content,
    }
    return f"record:document:sha256:{hashlib.sha256(canonical_json(payload).encode()).hexdigest()}"


def verify_document_artifact(
    store: ArtifactStore,
    artifact: Artifact,
    ref: ArtifactRef,
    *,
    input_lookup: Callable[[str], tuple[Artifact, ArtifactRef] | None] | None = None,
) -> tuple[DiagnosticFinding, ...]:
    findings: list[DiagnosticFinding] = []
    if not store.exists(ref):
        return (make_finding("DF010", artifact=artifact.artifact_id),)
    try:
        if (
            store.hash(ref) != ref.content_hash
            or store.stat(ref).size_bytes != artifact.size_bytes
        ):
            return (make_finding("DF011", artifact=artifact.artifact_id),)
    except OSError:
        return (make_finding("DF011", artifact=artifact.artifact_id),)
    if (
        artifact.schema_id != "dataforge.record.ndjson"
        or artifact.schema_version != "1"
    ):
        return (make_finding("DF233", artifact=artifact.artifact_id),)
    provenance = dict(artifact.provenance)
    contract = provenance.get("contract")
    if contract == "m5-document-parse-v1":
        findings.extend(_verify_parsed(store, artifact, ref))
    elif contract == "m5-document-segment-v1":
        findings.extend(
            _verify_segmented(store, artifact, ref, input_lookup=input_lookup)
        )
    if provenance.get("fallback_used"):
        findings.append(
            make_finding(
                "DF236",
                artifact=artifact.artifact_id,
                evidence={
                    "backend_id": provenance.get("actual_backend_id"),
                    "fallback_used": True,
                },
            )
        )
    return tuple(findings)


def _verify_parsed(
    store: ArtifactStore, artifact: Artifact, ref: ArtifactRef
) -> list[DiagnosticFinding]:
    provenance = dict(artifact.provenance)
    source_hash = str(provenance.get("source_artifact_content_hash", ""))
    asset_id = str(artifact.source_asset_id or "")
    parser_identity = str(provenance.get("parser_identity", ""))
    expected = 0
    seen: set[str] = set()
    previous_page: int | None = None
    previous_slide: int | None = None
    try:
        with store.open(ref) as stream:
            for record in iter_record_ndjson(stream):
                valid, previous_page, previous_slide = _parsed_record_valid(
                    record,
                    expected=expected,
                    asset_id=asset_id,
                    source_hash=source_hash,
                    parser_identity=parser_identity,
                    previous_page=previous_page,
                    previous_slide=previous_slide,
                    source_artifact_id=str(provenance.get("source_artifact_id", "")),
                )
                if not valid:
                    return [
                        make_finding(
                            "DF234",
                            artifact=artifact.artifact_id,
                            evidence={"invalid_record_count": 1},
                        )
                    ]
                if record.id in seen:
                    return [
                        make_finding(
                            "DF234",
                            artifact=artifact.artifact_id,
                            evidence={"invalid_record_count": 1},
                        )
                    ]
                seen.add(record.id)
                expected += 1
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return [make_finding("DF233", artifact=artifact.artifact_id)]
    if artifact.metadata.get("record_count") != expected:
        return [
            make_finding(
                "DF233",
                artifact=artifact.artifact_id,
                evidence={"record_count": expected},
            )
        ]
    return []


def _parsed_record_valid(
    record: Any,
    *,
    expected: int,
    asset_id: str,
    source_hash: str,
    parser_identity: str,
    previous_page: int | None,
    previous_slide: int | None,
    source_artifact_id: str,
) -> tuple[bool, int | None, int | None]:
    metadata = dict(record.metadata)
    required = {
        "sequence_index",
        "block_type",
        "document_type",
        "page_number",
        "page_end",
        "slide_number",
        "section_path",
        "heading_level",
    }
    if (
        set(metadata) != required
        or record.asset_id != asset_id
        or metadata.get("sequence_index") != expected
        or not isinstance(record.content, str)
        or not isinstance(metadata.get("block_type"), str)
        or metadata["block_type"] not in BLOCK_TYPES
        or not isinstance(metadata.get("document_type"), str)
        or metadata["document_type"] not in {"pdf", "docx", "pptx", "txt", "markdown"}
        or not isinstance(metadata.get("section_path"), list)
        or not all(
            isinstance(item, str) and item.strip()
            for item in metadata["section_path"]
        )
        or (
            metadata.get("heading_level") is not None
            and (
                metadata["block_type"] != "heading"
                or not isinstance(metadata["heading_level"], int)
                or metadata["heading_level"] < 1
            )
        )
    ):
        return False, previous_page, previous_slide
    document_type = metadata["document_type"]
    page_number = metadata["page_number"]
    page_end = metadata["page_end"]
    slide_number = metadata["slide_number"]
    if document_type == "pdf":
        if (
            (page_number is None) != (page_end is None)
            or page_number is not None
            and (
                not isinstance(page_number, int)
                or not isinstance(page_end, int)
                or page_number < 1
                or page_end < page_number
            )
            or slide_number is not None
            or (
                page_number is not None
                and previous_page is not None
                and page_number < previous_page
            )
        ):
            return False, previous_page, previous_slide
        previous_page = page_number if page_number is not None else previous_page
    elif document_type == "pptx":
        if (
            page_number is not None
            or page_end is not None
            or not isinstance(slide_number, int)
            or slide_number < 1
            or previous_slide is not None
            and slide_number < previous_slide
        ):
            return False, previous_page, previous_slide
        previous_slide = slide_number
    elif page_number is not None or page_end is not None or slide_number is not None:
        return False, previous_page, previous_slide
    if document_type == "txt" and (
        metadata["section_path"] or metadata["heading_level"] is not None
    ):
        return False, previous_page, previous_slide
    if metadata["block_type"] == "table":
        try:
            value = json.loads(record.content)
            if (
                canonical_json(value) != record.content
                or not isinstance(value, dict)
                or set(value) != {"rows"}
                or not isinstance(value["rows"], list)
                or not all(
                    isinstance(row, list)
                    and all(isinstance(cell, str) for cell in row)
                    for row in value["rows"]
                )
            ):
                return False, previous_page, previous_slide
        except (TypeError, ValueError, json.JSONDecodeError):
            return False, previous_page, previous_slide
    lineage = dict(record.lineage)
    if (
        lineage.get("stage") != "document_parse"
        or lineage.get("stage_version") != "1"
        or lineage.get("source_artifact_id") != source_artifact_id
        or lineage.get("source_artifact_content_hash") != source_hash
        or lineage.get("parser_identity") != parser_identity
        or not isinstance(lineage.get("parser_policy_identity"), str)
        or not isinstance(lineage.get("backend_id"), str)
        or record.id
        != _parsed_id(
            record,
            asset_id=asset_id,
            source_hash=source_hash,
            parser_identity=parser_identity,
        )
    ):
        return False, previous_page, previous_slide
    return True, previous_page, previous_slide


def _verify_segmented(
    store: ArtifactStore,
    artifact: Artifact,
    ref: ArtifactRef,
    *,
    input_lookup: Callable[[str], tuple[Artifact, ArtifactRef] | None] | None,
) -> list[DiagnosticFinding]:
    if input_lookup is None:
        return [make_finding("DF241", artifact=artifact.artifact_id)]
    provenance = dict(artifact.provenance)
    parent_id = provenance.get("input_record_artifact_id")
    parent_hash = provenance.get("input_record_content_hash")
    if not isinstance(parent_id, str) or not isinstance(parent_hash, str):
        return [make_finding("DF241", artifact=artifact.artifact_id)]
    parent = input_lookup(parent_id)
    if parent is None:
        return [make_finding("DF241", artifact=artifact.artifact_id)]
    parent_artifact, parent_ref = parent
    if (
        parent_artifact.schema_id != "dataforge.record.ndjson"
        or parent_artifact.schema_version != "1"
        or parent_artifact.artifact_id != parent_ref.artifact_id
        or parent_artifact.content_hash != parent_ref.content_hash
        or parent_hash != parent_ref.content_hash
        or not store.exists(parent_ref)
    ):
        return [make_finding("DF241", artifact=artifact.artifact_id)]
    try:
        if (
            store.hash(parent_ref) != parent_ref.content_hash
            or store.stat(parent_ref).size_bytes != parent_artifact.size_bytes
        ):
            return [make_finding("DF241", artifact=artifact.artifact_id)]
    except (OSError, ValueError):
        return [make_finding("DF241", artifact=artifact.artifact_id)]
    segmenter_identity = provenance.get("segmenter_identity")
    if not isinstance(segmenter_identity, str):
        return [make_finding("DF241", artifact=artifact.artifact_id)]

    expected_index = 0
    parent_index = 0
    seen_segments: set[str] = set()
    parent_seen: set[str] = set()
    previous_page: int | None = None
    previous_slide: int | None = None
    try:
        with store.open(parent_ref) as parent_stream, store.open(ref) as stream:
            parent_records = iter_record_ndjson(parent_stream)
            for record in iter_record_ndjson(stream):
                metadata = dict(record.metadata)
                parent_ids = record.lineage.get("parent_ids")
                required_metadata = {
                    "segment_index",
                    "document_type",
                    "section_path",
                    "block_types",
                    "page_start",
                    "page_end",
                    "slide_start",
                    "slide_end",
                }
                if (
                    set(metadata) != required_metadata
                    or record.id in seen_segments
                    or record.asset_id != artifact.source_asset_id
                    or metadata.get("segment_index") != expected_index
                    or not isinstance(parent_ids, list)
                    or not parent_ids
                    or not all(isinstance(item, str) for item in parent_ids)
                ):
                    return [
                        make_finding(
                            "DF242",
                            artifact=artifact.artifact_id,
                            evidence={"segment_index": expected_index},
                        )
                    ]
                if not isinstance(metadata.get("section_path"), list) or not all(
                    isinstance(item, str) and item.strip()
                    for item in metadata["section_path"]
                ):
                    return [make_finding("DF242", artifact=artifact.artifact_id)]
                if not isinstance(metadata.get("block_types"), list) or not all(
                    isinstance(item, str) and item in BLOCK_TYPES
                    for item in metadata["block_types"]
                ):
                    return [make_finding("DF242", artifact=artifact.artifact_id)]
                if record.lineage.get("stage") != "document_segment":
                    return [make_finding("DF241", artifact=artifact.artifact_id)]
                if (
                    record.lineage.get("stage_version") != "1"
                    or record.lineage.get("segmenter_identity") != segmenter_identity
                    or record.lineage.get("input_record_artifact_id") != parent_id
                    or record.lineage.get("input_record_content_hash") != parent_hash
                ):
                    return [make_finding("DF241", artifact=artifact.artifact_id)]
                if len(metadata["block_types"]) != len(parent_ids):
                    return [make_finding("DF241", artifact=artifact.artifact_id)]

                parent_contents: list[str] = []
                parent_block_types: list[str] = []
                parent_sections: list[list[str]] = []
                parent_pages: list[tuple[int, int]] = []
                parent_slides: list[int] = []
                document_type: str | None = None
                for requested_id in parent_ids:
                    try:
                        parent_record = next(parent_records)
                    except StopIteration:
                        return [make_finding("DF241", artifact=artifact.artifact_id)]
                    valid, previous_page, previous_slide = _parsed_record_valid(
                        parent_record,
                        expected=parent_index,
                        asset_id=str(parent_artifact.source_asset_id or ""),
                        source_hash=str(
                            parent_artifact.provenance.get(
                                "source_artifact_content_hash", ""
                            )
                        ),
                        parser_identity=str(
                            parent_artifact.provenance.get("parser_identity", "")
                        ),
                        previous_page=previous_page,
                        previous_slide=previous_slide,
                        source_artifact_id=str(
                            parent_artifact.provenance.get("source_artifact_id", "")
                        ),
                    )
                    if not valid or parent_record.id != requested_id:
                        return [make_finding("DF241", artifact=artifact.artifact_id)]
                    if parent_record.id in parent_seen:
                        return [make_finding("DF241", artifact=artifact.artifact_id)]
                    parent_seen.add(parent_record.id)
                    parent_index += 1
                    parent_metadata = dict(parent_record.metadata)
                    current_type = str(parent_metadata["document_type"])
                    if document_type is None:
                        document_type = current_type
                    if current_type != document_type:
                        return [make_finding("DF241", artifact=artifact.artifact_id)]
                    parent_contents.append(parent_record.content)
                    parent_block_types.append(str(parent_metadata["block_type"]))
                    parent_sections.append(list(parent_metadata["section_path"]))
                    if document_type == "pdf" and parent_metadata["page_number"] is not None:
                        parent_pages.append(
                            (
                                int(parent_metadata["page_number"]),
                                int(parent_metadata["page_end"]),
                            )
                        )
                    if document_type == "pptx":
                        parent_slides.append(int(parent_metadata["slide_number"]))
                if document_type is None:
                    return [make_finding("DF241", artifact=artifact.artifact_id)]
                if any(section != parent_sections[0] for section in parent_sections):
                    return [make_finding("DF241", artifact=artifact.artifact_id)]
                expected_section = parent_sections[0]
                expected_page_start = min(item[0] for item in parent_pages) if parent_pages else None
                expected_page_end = max(item[1] for item in parent_pages) if parent_pages else None
                expected_slide_start = min(parent_slides) if parent_slides else None
                expected_slide_end = max(parent_slides) if parent_slides else None
                if (
                    metadata["document_type"] != document_type
                    or metadata["section_path"] != expected_section
                    or metadata["block_types"] != parent_block_types
                    or metadata["page_start"] != expected_page_start
                    or metadata["page_end"] != expected_page_end
                    or metadata["slide_start"] != expected_slide_start
                    or metadata["slide_end"] != expected_slide_end
                    or record.content != "\n\n".join(parent_contents)
                    or record.id
                    != _segment_id(
                        record,
                        asset_id=str(artifact.source_asset_id or ""),
                        segmenter_identity=segmenter_identity,
                        segment_index=expected_index,
                        parent_ids=parent_ids,
                        section_path=expected_section,
                    )
                ):
                    return [make_finding("DF242", artifact=artifact.artifact_id)]
                seen_segments.add(record.id)
                expected_index += 1
            try:
                next(parent_records)
            except StopIteration:
                pass
            else:
                return [make_finding("DF241", artifact=artifact.artifact_id)]
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return [make_finding("DF242", artifact=artifact.artifact_id)]
    if artifact.metadata.get("record_count") != expected_index:
        return [
            make_finding(
                "DF242",
                artifact=artifact.artifact_id,
                evidence={"record_count": expected_index},
            )
        ]
    if parent_artifact.metadata.get("record_count") != parent_index:
        return [make_finding("DF241", artifact=artifact.artifact_id)]
    return []


def _segment_id(
    record: Any,
    *,
    asset_id: str,
    segmenter_identity: str,
    segment_index: int,
    parent_ids: list[str],
    section_path: list[str],
) -> str:
    payload = {
        "schema": "dataforge.document-segment-record.v1",
        "asset_id": asset_id,
        "segmenter_identity": segmenter_identity,
        "segment_index": segment_index,
        "parent_ids": parent_ids,
        "section_path": section_path,
        "content": record.content,
    }
    return f"record:document-segment:sha256:{hashlib.sha256(canonical_json(payload).encode()).hexdigest()}"
