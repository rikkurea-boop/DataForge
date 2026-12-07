from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.record_ndjson import RecordNDJSONWriter, iter_record_ndjson
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.record import Record
from dataforge_workbench.media.models import RecordArtifact
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.signatures import compute_stage_signature
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext

from ._common import BLOCK_TYPES, canonical_json, normalize_text
from .base import DocumentParserBackend
from .config import DocumentParseConfig, DocumentSegmentConfig
from .detection import detect_document_type, safe_suffix_hint
from .docling import DoclingBackend
from .errors import (
    BackendOCRRequired,
    BackendOutputFailure,
    BackendParseFailure,
    BackendStructureFailure,
    BackendUnavailable,
    DocumentStageError,
    stage_error,
)
from .models import (
    BackendDescriptor,
    DocumentParseResult,
    DocumentSourceInput,
    ParsedDocumentBlock,
)
from .plaintext import PlainTextBackend
from .segment import iter_record_groups
from .unstructured import UnstructuredBackend

_COPY_CHUNK = 1024 * 1024
_RECORD_SCHEMA = "dataforge.record.ndjson"


def _one(inputs: Iterable[object], code: str) -> object:
    iterator = iter(inputs)
    try:
        item = next(iterator)
    except StopIteration:
        raise stage_error(code) from None
    try:
        next(iterator)
    except StopIteration:
        return item
    raise stage_error(code) from None


def _hash_id(payload: dict[str, Any], prefix: str) -> str:
    encoded = canonical_json(payload).encode("utf-8")
    return f"record:{prefix}:sha256:{hashlib.sha256(encoded).hexdigest()}"


def _copy_artifact(store: ArtifactStore, ref: ArtifactRef, destination: Path) -> None:
    try:
        with store.open(ref) as source, destination.open("wb") as target:
            while True:
                chunk = source.read(_COPY_CHUNK)
                if not chunk:
                    break
                target.write(chunk)
    except (OSError, ValueError) as exc:
        raise stage_error("DF249") from exc


def _close_temp(temp: Any) -> None:
    try:
        temp.discard()
    except (OSError, ValueError):
        pass


def _validate_artifact(
    store: ArtifactStore, artifact: Artifact, ref: ArtifactRef
) -> None:
    if (
        not artifact.artifact_id
        or artifact.artifact_id != ref.artifact_id
        or artifact.content_hash != ref.content_hash
    ):
        raise stage_error("DF249", artifact_id=artifact.artifact_id)
    try:
        if (
            not store.exists(ref)
            or store.hash(ref) != ref.content_hash
            or store.stat(ref).size_bytes != artifact.size_bytes
        ):
            raise stage_error("DF249", artifact_id=artifact.artifact_id)
    except (OSError, ValueError):
        raise stage_error("DF249", artifact_id=artifact.artifact_id) from None


def _descriptor(
    backend: DocumentParserBackend, document_type: str
) -> BackendDescriptor:
    try:
        available = bool(backend.is_available(document_type=document_type))
    except TypeError:
        available = bool(backend.is_available())
    runtime = backend.runtime_fingerprint if available else None
    artifacts = getattr(backend, "artifacts_fingerprint", None) if available else None
    return BackendDescriptor(backend.backend_id, available, runtime, artifacts)


def _descriptor_dict(descriptor: BackendDescriptor) -> dict[str, Any]:
    value: dict[str, Any] = {
        "backend_id": descriptor.backend_id,
        "available": descriptor.available,
        "runtime_fingerprint": descriptor.runtime_fingerprint,
    }
    if descriptor.backend_id == "docling":
        value["artifacts_fingerprint"] = descriptor.artifacts_fingerprint
    return value


def _parser_identity(document_type: str, backend: DocumentParserBackend) -> str:
    descriptor = _descriptor(backend, document_type)
    payload: dict[str, Any] = {
        "contract": "m5-document-parser-v1",
        "document_type": document_type,
        "backend_id": backend.backend_id,
        "runtime_fingerprint": descriptor.runtime_fingerprint,
        "artifacts_fingerprint": descriptor.artifacts_fingerprint,
        "ocr_enabled": False,
        "record_schema_id": _RECORD_SCHEMA,
        "record_schema_version": "1",
        "normalization": "m5-document-text-v1",
        "table_encoding": "canonical-rows-json-v1",
    }
    if backend.backend_id == "plaintext":
        payload.update(
            encoding_policy="bom-or-utf8-v1", markdown_policy="m5-markdown-v1"
        )
    return f"document-parser:sha256:{hashlib.sha256(canonical_json(payload).encode()).hexdigest()}"


def _policy_identity(
    config: DocumentParseConfig,
    document_type: str,
    descriptors: list[BackendDescriptor],
) -> str:
    payload = {
        "backend_policy": config.backend_policy,
        "document_type": document_type,
        "candidate_backends": [_descriptor_dict(item) for item in descriptors],
        "ocr_enabled": False,
        "stage_version": "1",
    }
    return f"document-policy:sha256:{hashlib.sha256(canonical_json(payload).encode()).hexdigest()}"


def _backend_error(error: Exception) -> DocumentStageError:
    if isinstance(error, BackendUnavailable):
        return stage_error("DF231")
    if isinstance(error, BackendParseFailure):
        return stage_error("DF232")
    if isinstance(error, BackendOutputFailure):
        return stage_error("DF233")
    if isinstance(error, BackendStructureFailure):
        return stage_error("DF234")
    if isinstance(error, BackendOCRRequired):
        return stage_error("DF235")
    return stage_error("DF249")


def _validate_block(
    block: ParsedDocumentBlock,
    document_type: str,
    previous_page: int | None,
    previous_slide: int | None,
) -> tuple[int | None, int | None]:
    if document_type not in {"pdf", "docx", "pptx", "txt", "markdown"}:
        raise stage_error("DF234")
    if block.block_type not in BLOCK_TYPES or not isinstance(block.content, str):
        raise stage_error("DF233")
    if not block.content and block.block_type != "table":
        raise stage_error("DF233")
    if block.heading_level is not None and (
        block.block_type != "heading" or block.heading_level < 1
    ):
        raise stage_error("DF234")
    if any(
        not isinstance(item, str) or not normalize_text(item)
        for item in block.section_path
    ):
        raise stage_error("DF234")
    if document_type == "pdf":
        if block.slide_number is not None or (block.page_number is None) != (
            block.page_end is None
        ):
            raise stage_error("DF234")
        if block.page_number is not None and (
            block.page_number < 1
            or block.page_end is None
            or block.page_end < block.page_number
        ):
            raise stage_error("DF234")
        if (
            previous_page is not None
            and block.page_number is not None
            and block.page_number < previous_page
        ):
            raise stage_error("DF234")
        previous_page = block.page_number or previous_page
    elif document_type == "pptx":
        if (
            block.page_number is not None
            or block.page_end is not None
            or block.slide_number is None
            or block.slide_number < 1
        ):
            raise stage_error("DF234")
        if previous_slide is not None and block.slide_number < previous_slide:
            raise stage_error("DF234")
        previous_slide = block.slide_number
    elif (
        block.page_number is not None
        or block.page_end is not None
        or block.slide_number is not None
    ):
        raise stage_error("DF234")
    if document_type == "txt" and (block.section_path or block.heading_level is not None):
        raise stage_error("DF234")
    if block.block_type == "table":
        try:
            value = json.loads(block.content)
            if (
                canonical_json(value) != block.content
                or not isinstance(value, dict)
                or set(value) != {"rows"}
            ):
                raise ValueError
        except (TypeError, ValueError, json.JSONDecodeError):
            raise stage_error("DF234") from None
    return previous_page, previous_slide


def _block_to_record(
    block: ParsedDocumentBlock,
    *,
    source: DocumentSourceInput,
    document_type: str,
    sequence_index: int,
    parser_identity: str,
    policy_identity: str,
    backend_id: str,
) -> Record:
    locator = {
        "page_number": block.page_number,
        "page_end": block.page_end,
        "slide_number": block.slide_number,
        "section_path": list(block.section_path),
        "heading_level": block.heading_level,
    }
    payload = {
        "schema": "dataforge.document-record.v1",
        "asset_id": source.asset.id,
        "source_artifact_hash": source.ref.content_hash,
        "parser_identity": parser_identity,
        "sequence_index": sequence_index,
        "block_type": block.block_type,
        "structure_locator": locator,
        "content": block.content,
    }
    return Record(
        id=_hash_id(payload, "document"),
        asset_id=source.asset.id,
        content=block.content,
        media_refs=(source.artifact.artifact_id,),
        metadata={
            "sequence_index": sequence_index,
            "block_type": block.block_type,
            "document_type": document_type,
            "page_number": block.page_number,
            "page_end": block.page_end,
            "slide_number": block.slide_number,
            "section_path": list(block.section_path),
            "heading_level": block.heading_level,
        },
        extensions=dict(block.extensions),
        lineage={
            "parent_ids": [],
            "stage": "document_parse",
            "stage_version": "1",
            "source_artifact_id": source.artifact.artifact_id,
            "source_artifact_content_hash": source.ref.content_hash,
            "parser_identity": parser_identity,
            "parser_policy_identity": policy_identity,
            "backend_id": backend_id,
        },
    )


def _parsed_record_id(record: Record, *, source_hash: str, parser_identity: str) -> str:
    metadata = dict(record.metadata)
    payload = {
        "schema": "dataforge.document-record.v1",
        "asset_id": record.asset_id,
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
    return _hash_id(payload, "document")


def _validate_parsed_record(
    record: Record,
    *,
    expected: int,
    source_asset_id: str,
    source_artifact_id: str,
    source_hash: str,
    parser_identity: str,
    parser_policy_identity: str,
    backend_id: str,
    previous_page: int | None,
    previous_slide: int | None,
    shape_code: str,
    lineage_code: str,
) -> tuple[int | None, int | None]:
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
        or record.asset_id != source_asset_id
        or metadata.get("sequence_index") != expected
        or record.media_refs != (source_artifact_id,)
    ):
        raise stage_error(shape_code)
    lineage = dict(record.lineage)
    expected_lineage = {
        "parent_ids": [],
        "stage": "document_parse",
        "stage_version": "1",
        "source_artifact_id": source_artifact_id,
        "source_artifact_content_hash": source_hash,
        "parser_identity": parser_identity,
        "parser_policy_identity": parser_policy_identity,
        "backend_id": backend_id,
    }
    if lineage != expected_lineage or record.id != _parsed_record_id(
        record, source_hash=source_hash, parser_identity=parser_identity
    ):
        raise stage_error(lineage_code)
    try:
        block = _record_block(record)
        return _validate_block(block, str(metadata["document_type"]), previous_page, previous_slide)
    except DocumentStageError as exc:
        raise stage_error(lineage_code) from exc


def _validate_parse_temp(
    temp: Any,
    *,
    source: DocumentSourceInput,
    document_type: str,
    parser_identity: str,
    parser_policy_identity: str,
    backend_id: str,
    expected_count: int,
) -> None:
    seen: set[str] = set()
    previous_page: int | None = None
    previous_slide: int | None = None
    count = 0
    try:
        with temp.open_for_read() as stream:
            for record in iter_record_ndjson(stream):
                if record.id in seen:
                    raise stage_error("DF234")
                previous_page, previous_slide = _validate_parsed_record(
                    record,
                    expected=count,
                    source_asset_id=source.asset.id,
                    source_artifact_id=source.artifact.artifact_id,
                    source_hash=source.ref.content_hash,
                    parser_identity=parser_identity,
                    parser_policy_identity=parser_policy_identity,
                    backend_id=backend_id,
                    previous_page=previous_page,
                    previous_slide=previous_slide,
                    shape_code="DF233",
                    lineage_code="DF234",
                )
                if record.metadata["document_type"] != document_type:
                    raise stage_error("DF234")
                seen.add(record.id)
                count += 1
    except DocumentStageError:
        raise
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise stage_error("DF233") from exc
    if count != expected_count:
        raise stage_error("DF233")


class DocumentParseStage(ProcessingStage):
    def __init__(
        self,
        store: ArtifactStore,
        config: DocumentParseConfig | None = None,
        *,
        docling: DocumentParserBackend | None = None,
        unstructured: DocumentParserBackend | None = None,
        plaintext: DocumentParserBackend | None = None,
        artifacts_path: Path | str | None = None,
    ) -> None:
        self.store = store
        self.config = config or DocumentParseConfig()
        self.docling = docling or DoclingBackend(artifacts_path)
        self.unstructured = unstructured or UnstructuredBackend()
        self.plaintext = plaintext or PlainTextBackend()

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="document_parse",
            stage_class="dataforge.documents.DocumentParseStage",
            stage_version="1",
            input=IOContract(
                "dataforge.document_source", "1", ("asset", "artifact", "ref")
            ),
            output=IOContract(
                "dataforge.record_artifact",
                "1",
                ("source_asset_id", "artifact", "ref", "record_count"),
            ),
            resources=ResourceSpec(
                cpu=2.0, memory_mb=4096, gpu=0, gpu_memory_mb=None, network=False
            ),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, source: DocumentSourceInput, *, document_type: str | None = None) -> str:
        if document_type is None:
            with tempfile.TemporaryDirectory(prefix="dataforge-m5-signature-") as directory:
                neutral = Path(directory) / "source.bin"
                _copy_artifact(self.store, source.ref, neutral)
                document_type = detect_document_type(
                    neutral,
                    suffix_hint=safe_suffix_hint(
                        source.asset.source_locator,
                        metadata_suffix_hint=source.asset.metadata.get(
                            "logical_suffix", ""
                        ),
                    ),
                )
        descriptors = self._descriptors(document_type)
        if document_type in {"txt", "markdown"}:
            candidates = [_descriptor_dict(descriptors[0])]
        else:
            candidates = [_descriptor_dict(item) for item in descriptors]
        return compute_stage_signature(
            stage_class=self.spec.stage_class,
            stage_version=self.spec.stage_version,
            non_secret_config={
                "contract": "m5-document-parse-v1",
                "document_type": document_type,
                "backend_policy": self.config.backend_policy,
                "candidate_backends": candidates,
                "ocr_enabled": False,
                "normalization": "m5-document-text-v1",
                "table_encoding": "canonical-rows-json-v1",
                "record_schema_id": _RECORD_SCHEMA,
                "record_schema_version": "1",
            },
            schema_version="1",
            input_dependency_hashes=[source.ref.content_hash],
        )

    stage_signature = signature

    def _descriptors(self, document_type: str) -> list[BackendDescriptor]:
        if document_type in {"txt", "markdown"}:
            return [_descriptor(self.plaintext, document_type)]
        if self.config.backend_policy == "docling":
            return [_descriptor(self.docling, document_type)]
        if self.config.backend_policy == "unstructured":
            return [_descriptor(self.unstructured, document_type)]
        return [_descriptor(self.docling, document_type), _descriptor(self.unstructured, document_type)]

    def validate_input(self, item: DocumentSourceInput, ctx: StageContext) -> None:
        del ctx
        if (
            not isinstance(item, DocumentSourceInput)
            or not item.asset.id
            or not item.ref.artifact_id
        ):
            raise stage_error("DF249")
        if (
            item.asset.content_hash != item.ref.content_hash
            or item.artifact.artifact_id != item.ref.artifact_id
        ):
            raise stage_error("DF249", artifact_id=item.artifact.artifact_id)
        if item.artifact.source_asset_id not in {None, item.asset.id}:
            raise stage_error("DF249", artifact_id=item.artifact.artifact_id)
        _validate_artifact(self.store, item.artifact, item.ref)

    def process(
        self, inputs: Iterable[DocumentSourceInput], ctx: StageContext
    ) -> Iterator[RecordArtifact]:
        del ctx
        source = _one(inputs, "DF230")
        if not isinstance(source, DocumentSourceInput):
            raise stage_error("DF230")
        self.validate_input(source, StageContext())
        with tempfile.TemporaryDirectory(prefix="dataforge-m5-") as directory:
            neutral = Path(directory) / "source.bin"
            _copy_artifact(self.store, source.ref, neutral)
            detected = detect_document_type(
                neutral,
                suffix_hint=safe_suffix_hint(
                    source.asset.source_locator,
                    metadata_suffix_hint=source.asset.metadata.get(
                        "logical_suffix", ""
                    ),
                ),
            )
            parser_path = (
                Path(directory)
                / f"input.{detected if detected != 'markdown' else 'md'}"
            )
            neutral.rename(parser_path)
            stage_signature = self.signature(source, document_type=detected)
            result, backend, fallback = self._parse(parser_path, detected)
            parser_identity = _parser_identity(detected, backend)
            policy_identity = _policy_identity(
                self.config, detected, self._descriptors(detected)
            )
            temp = self.store.put_temp()
            writer = RecordNDJSONWriter(temp)
            previous_page = previous_slide = None
            try:
                for sequence, block in enumerate(result.blocks):
                    block = ParsedDocumentBlock(
                        content=normalize_text(block.content),
                        block_type=block.block_type,
                        page_number=block.page_number,
                        page_end=block.page_end,
                        slide_number=block.slide_number,
                        section_path=tuple(block.section_path),
                        heading_level=block.heading_level,
                        extensions=dict(block.extensions),
                    )
                    if not block.content and block.block_type != "table":
                        continue
                    previous_page, previous_slide = _validate_block(
                        block, detected, previous_page, previous_slide
                    )
                    writer.write(
                        _block_to_record(
                            block,
                            source=source,
                            document_type=detected,
                            sequence_index=writer.count,
                            parser_identity=parser_identity,
                            policy_identity=policy_identity,
                            backend_id=backend.backend_id,
                        )
                    )
                temp.close()
                _validate_parse_temp(
                    temp,
                    source=source,
                    document_type=detected,
                    parser_identity=parser_identity,
                    parser_policy_identity=policy_identity,
                    backend_id=backend.backend_id,
                    expected_count=writer.count,
                )
                ref = self.store.publish_atomic(
                    temp, artifact_id=f"record-artifact:document:{uuid.uuid4().hex}"
                )
            except DocumentStageError:
                _close_temp(temp)
                raise
            except Exception as exc:
                _close_temp(temp)
                raise stage_error("DF249") from exc
            artifact = Artifact(
                artifact_id=ref.artifact_id,
                content_hash=ref.content_hash,
                size_bytes=self.store.stat(ref).size_bytes,
                media_type="application/x-ndjson",
                schema_id=_RECORD_SCHEMA,
                schema_version="1",
                producer_stage_signature=stage_signature,
                source_asset_id=source.asset.id,
                metadata={"record_count": writer.count, "document_type": detected},
                provenance={
                    "source_artifact_id": source.artifact.artifact_id,
                    "source_artifact_content_hash": source.ref.content_hash,
                    "backend_policy": self.config.backend_policy,
                    "parser_policy_identity": policy_identity,
                    "actual_backend_id": backend.backend_id,
                    "parser_identity": parser_identity,
                    "fallback_used": fallback is not None,
                    "fallback_from": "docling" if fallback is not None else None,
                    "fallback_reason": fallback,
                    "ocr_enabled": False,
                    "contract": "m5-document-parse-v1",
                },
            )
            yield RecordArtifact(
                source_asset_id=source.asset.id,
                artifact=artifact,
                ref=ref,
                record_count=writer.count,
            )

    def _parse(
        self, path: Path, document_type: str
    ) -> tuple[DocumentParseResult, DocumentParserBackend, str | None]:
        if document_type in {"txt", "markdown"}:
            try:
                return (
                    self.plaintext.parse(
                        path, document_type=document_type, config=self.config
                    ),
                    self.plaintext,
                    None,
                )
            except Exception as exc:  # noqa: BLE001
                raise _backend_error(exc) from None
        candidates: list[tuple[DocumentParserBackend, str | None]] = []
        if self.config.backend_policy in {"docling", "docling_then_unstructured"}:
            candidates.append((self.docling, None))
        if self.config.backend_policy == "unstructured":
            candidates = [(self.unstructured, None)]
        for backend, _ in candidates:
            try:
                return (
                    backend.parse(
                        path, document_type=document_type, config=self.config
                    ),
                    backend,
                    None,
                )
            except (BackendUnavailable, BackendParseFailure) as exc:
                if (
                    backend is self.docling
                    and self.config.backend_policy == "docling_then_unstructured"
                ):
                    fallback_reason = (
                        "unavailable"
                        if isinstance(exc, BackendUnavailable)
                        else "parse_failed"
                    )
                    try:
                        return (
                            self.unstructured.parse(
                                path, document_type=document_type, config=self.config
                            ),
                            self.unstructured,
                            fallback_reason,
                        )
                    except Exception as fallback_exc:  # noqa: BLE001
                        raise _backend_error(fallback_exc) from None
                raise _backend_error(exc) from None
            except Exception as exc:  # noqa: BLE001
                raise _backend_error(exc) from None
        raise stage_error("DF231")


def _record_block(record: Record) -> ParsedDocumentBlock:
    metadata = dict(record.metadata)
    try:
        return ParsedDocumentBlock(
            content=record.content,
            block_type=str(metadata["block_type"]),
            page_number=metadata["page_number"],
            page_end=metadata["page_end"],
            slide_number=metadata["slide_number"],
            section_path=tuple(metadata["section_path"]),
            heading_level=metadata["heading_level"],
            extensions=dict(record.extensions),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise stage_error("DF240") from exc


def _segment_record(
    group: tuple[Record, ...],
    *,
    asset_id: str,
    input_artifact: RecordArtifact,
    identity: str,
    index: int,
) -> Record:
    parents = [_record_block(record) for record in group]
    section_path = parents[0].section_path
    document_type = str(group[0].metadata["document_type"])
    content = "\n\n".join(record.content for record in group)
    known_pages = [
        value
        for parent in parents
        for value in (parent.page_number, parent.page_end)
        if value is not None
    ]
    known_slides = [
        parent.slide_number for parent in parents if parent.slide_number is not None
    ]
    payload = {
        "schema": "dataforge.document-segment-record.v1",
        "asset_id": asset_id,
        "segmenter_identity": identity,
        "segment_index": index,
        "parent_ids": [record.id for record in group],
        "section_path": list(section_path),
        "content": content,
    }
    return Record(
        id=_hash_id(payload, "document-segment"),
        asset_id=asset_id,
        content=content,
        media_refs=(input_artifact.artifact.artifact_id,),
        metadata={
            "segment_index": index,
            "document_type": document_type,
            "section_path": list(section_path),
            "block_types": [str(record.metadata["block_type"]) for record in group],
            "page_start": min(known_pages)
            if document_type == "pdf" and known_pages
            else None,
            "page_end": max(known_pages)
            if document_type == "pdf" and known_pages
            else None,
            "slide_start": min(known_slides)
            if document_type == "pptx" and known_slides
            else None,
            "slide_end": max(known_slides)
            if document_type == "pptx" and known_slides
            else None,
        },
        extensions={},
        lineage={
            "parent_ids": [record.id for record in group],
            "stage": "document_segment",
            "stage_version": "1",
            "segmenter_identity": identity,
            "input_record_artifact_id": input_artifact.artifact.artifact_id,
            "input_record_content_hash": input_artifact.ref.content_hash,
        },
    )


class DocumentSegmentStage(ProcessingStage):
    def __init__(
        self, store: ArtifactStore, config: DocumentSegmentConfig | None = None
    ) -> None:
        self.store = store
        self.config = config or DocumentSegmentConfig()

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="document_segment",
            stage_class="dataforge.documents.DocumentSegmentStage",
            stage_version="1",
            input=IOContract(
                "dataforge.record_artifact",
                "1",
                ("source_asset_id", "artifact", "ref", "record_count"),
            ),
            output=IOContract(
                "dataforge.record_artifact",
                "1",
                ("source_asset_id", "artifact", "ref", "record_count"),
            ),
            resources=ResourceSpec(
                cpu=1.0, memory_mb=512, gpu=0, gpu_memory_mb=None, network=False
            ),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    @property
    def identity(self) -> str:
        payload = {
            "contract": "m5-document-segment-v1",
            "stage_version": "1",
            "soft_text_chars": self.config.soft_text_chars,
            "hard_text_chars": self.config.hard_text_chars,
            "content_separator": "\n\n",
            "table_indivisible": True,
            "page_change_forces_split": False,
            "semantic_boundary_order": ["heading", "section_path_change", "table"],
            "record_schema_id": _RECORD_SCHEMA,
            "record_schema_version": "1",
        }
        return f"document-segment:sha256:{hashlib.sha256(canonical_json(payload).encode()).hexdigest()}"

    def signature(self, input_artifact: RecordArtifact) -> str:
        return compute_stage_signature(
            stage_class=self.spec.stage_class,
            stage_version=self.spec.stage_version,
            non_secret_config={
                "contract": "m5-document-segment-v1",
                "soft_text_chars": self.config.soft_text_chars,
                "hard_text_chars": self.config.hard_text_chars,
                "content_separator": "\n\n",
                "table_indivisible": True,
                "page_change_forces_split": False,
                "semantic_boundary_order": ["heading", "section_path_change", "table"],
                "record_schema_id": _RECORD_SCHEMA,
                "record_schema_version": "1",
            },
            schema_version="1",
            input_dependency_hashes=[input_artifact.ref.content_hash],
        )

    stage_signature = signature

    def validate_input(self, item: RecordArtifact, ctx: StageContext) -> None:
        del ctx
        if (
            not isinstance(item, RecordArtifact)
            or item.artifact.schema_id != _RECORD_SCHEMA
            or item.artifact.schema_version != "1"
        ):
            raise stage_error("DF240")
        if item.artifact.source_asset_id != item.source_asset_id:
            raise stage_error("DF240")
        _validate_artifact(self.store, item.artifact, item.ref)

    def process(
        self, inputs: Iterable[RecordArtifact], ctx: StageContext
    ) -> Iterator[RecordArtifact]:
        del ctx
        input_artifact = _one(inputs, "DF240")
        if not isinstance(input_artifact, RecordArtifact):
            raise stage_error("DF240")
        self.validate_input(input_artifact, StageContext())
        stage_signature = self.signature(input_artifact)
        temp = self.store.put_temp()
        writer = RecordNDJSONWriter(temp)
        try:
            with self.store.open(input_artifact.ref) as stream:
                records = self._validated_records(stream, input_artifact)
                for index, group in enumerate(iter_record_groups(records, self.config)):
                    writer.write(
                        _segment_record(
                            group,
                            asset_id=input_artifact.source_asset_id,
                            input_artifact=input_artifact,
                            identity=self.identity,
                            index=index,
                        )
                    )
            temp.close()
            self._validate_temp_output(
                temp,
                input_artifact=input_artifact,
                segmenter_identity=self.identity,
                expected_count=writer.count,
            )
            ref = self.store.publish_atomic(
                temp, artifact_id=f"record-artifact:document-segment:{uuid.uuid4().hex}"
            )
        except DocumentStageError:
            _close_temp(temp)
            raise
        except Exception as exc:
            _close_temp(temp)
            raise stage_error("DF249") from exc
        artifact = Artifact(
            artifact_id=ref.artifact_id,
            content_hash=ref.content_hash,
            size_bytes=self.store.stat(ref).size_bytes,
            media_type="application/x-ndjson",
            schema_id=_RECORD_SCHEMA,
            schema_version="1",
            producer_stage_signature=stage_signature,
            source_asset_id=input_artifact.source_asset_id,
            metadata={
                "record_count": writer.count,
                "document_type": _document_type_from_artifact(input_artifact),
            },
            provenance={
                "input_record_artifact_id": input_artifact.artifact.artifact_id,
                "input_record_content_hash": input_artifact.ref.content_hash,
                "segmenter_identity": self.identity,
                "contract": "m5-document-segment-v1",
            },
        )
        yield RecordArtifact(
            source_asset_id=input_artifact.source_asset_id,
            artifact=artifact,
            ref=ref,
            record_count=writer.count,
        )

    def _validate_temp_output(
        self,
        temp: Any,
        *,
        input_artifact: RecordArtifact,
        segmenter_identity: str,
        expected_count: int,
    ) -> None:
        count = 0
        try:
            with self.store.open(input_artifact.ref) as parent_stream, temp.open_for_read() as output_stream:
                parents = self._validated_records(parent_stream, input_artifact)
                output_records = iter_record_ndjson(output_stream)
                for output in output_records:
                    parent_ids = output.lineage.get("parent_ids")
                    if (
                        not isinstance(parent_ids, list)
                        or not parent_ids
                        or not all(isinstance(item, str) for item in parent_ids)
                        or output.lineage.get("stage") != "document_segment"
                        or output.lineage.get("stage_version") != "1"
                        or output.lineage.get("segmenter_identity") != segmenter_identity
                        or output.metadata.get("segment_index") != count
                    ):
                        raise stage_error("DF241")
                    group: list[Record] = []
                    for parent_id in parent_ids:
                        try:
                            parent = next(parents)
                        except StopIteration:
                            raise stage_error("DF241") from None
                        if parent.id != parent_id:
                            raise stage_error("DF241")
                        group.append(parent)
                    expected = _segment_record(
                        tuple(group),
                        asset_id=input_artifact.source_asset_id,
                        input_artifact=input_artifact,
                        identity=segmenter_identity,
                        index=count,
                    )
                    if output != expected:
                        raise stage_error("DF242")
                    count += 1
                try:
                    next(parents)
                except StopIteration:
                    pass
                else:
                    raise stage_error("DF241")
        except DocumentStageError:
            raise
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise stage_error("DF242") from exc
        if count != expected_count:
            raise stage_error("DF242")

    def _validated_records(
        self, stream: Any, input_artifact: RecordArtifact
    ) -> Iterator[Record]:
        seen: set[str] = set()
        expected = 0
        document_type: str | None = None
        provenance = dict(input_artifact.artifact.provenance)
        if provenance.get("contract") != "m5-document-parse-v1":
            raise stage_error("DF241")
        source_artifact_id = provenance.get("source_artifact_id")
        source_hash = provenance.get("source_artifact_content_hash")
        parser_identity = provenance.get("parser_identity")
        parser_policy_identity = provenance.get("parser_policy_identity")
        backend_id = provenance.get("actual_backend_id")
        artifact_document_type = input_artifact.artifact.metadata.get("document_type")
        if not all(
            isinstance(value, str) and value
            for value in (
                source_artifact_id,
                source_hash,
                parser_identity,
                parser_policy_identity,
                backend_id,
            )
        ) or not isinstance(artifact_document_type, str):
            raise stage_error("DF241")
        previous_page: int | None = None
        previous_slide: int | None = None
        count = 0
        try:
            for record in iter_record_ndjson(stream):
                if record.id in seen:
                    raise stage_error("DF240")
                previous_page, previous_slide = _validate_parsed_record(
                    record,
                    expected=expected,
                    source_asset_id=input_artifact.source_asset_id,
                    source_artifact_id=source_artifact_id,
                    source_hash=source_hash,
                    parser_identity=parser_identity,
                    parser_policy_identity=parser_policy_identity,
                    backend_id=backend_id,
                    previous_page=previous_page,
                    previous_slide=previous_slide,
                    shape_code="DF240",
                    lineage_code="DF241",
                )
                current_type = str(record.metadata["document_type"])
                if document_type is None:
                    document_type = current_type
                if current_type != document_type or current_type != artifact_document_type:
                    raise stage_error("DF241")
                seen.add(record.id)
                expected += 1
                count += 1
                yield record
        except DocumentStageError:
            raise
        except Exception as exc:
            raise stage_error("DF240") from exc
        if (
            count != input_artifact.record_count
            or input_artifact.artifact.metadata.get("record_count") != count
        ):
            raise stage_error("DF240")


def _document_type_from_artifact(artifact: RecordArtifact) -> str:
    value = artifact.artifact.metadata.get("document_type")
    return str(value) if isinstance(value, str) else "unknown"
