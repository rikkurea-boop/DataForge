from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unicodedata
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from dataforge_workbench.artifacts.record_ndjson import (
    RecordNDJSONWriter,
    encode_record,
    iter_record_ndjson,
)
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
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext
from dataforge_workbench.state import TemporaryExternalIndex
from dataforge_workbench.state.temporary_record_index import TemporaryRecordIndex

from .common import (
    canonical_bytes,
    digest_id,
    stage_signature,
    validate_artifact,
    write_json_line,
)
from .config import DatasetSplitConfig, DeterministicQAConfig
from .models import (
    AcceptedTrainingRecord,
    DatasetStageError,
    QAResultArtifact,
    SplitAssignmentArtifact,
    TrainingCandidate,
    TrainingCandidateArtifact,
    TrainingRecordArtifact,
)
from .qa import (
    _finding,
    _has_forbidden,
    _has_other_control,
    _payload_hash,
    _placeholder,
    _qa_result,
    qa_policy_id,
)
from .split import _split_for_bucket, split_bucket
from .wire import (
    accepted_dict,
    accepted_from_dict,
    candidate_dict,
    candidate_from_dict,
    qa_dict,
    split_dict,
    split_from_dict,
)

if TYPE_CHECKING:
    from dataforge_workbench.reviews.models import DecisionEvidenceArtifact

PROFILE_EVIDENCE_SCHEMA = "dataforge.source-pair-evidence.ndjson"
PROFILE_EVIDENCE_VERSION = "1"
PAIR_MANIFEST_SCHEMA = "dataforge.source-pair-manifest.ndjson"
PAIR_MANIFEST_VERSION = "1"
MAX_PROFILE_LINE_BYTES = 1024 * 1024
MAX_PAIR_SIDE_RECORDS = 16
MAX_PROFILE_RECORDS = 1_000_000
FILTER_EVIDENCE_SCHEMA = "dataforge.m11-filter-evidence.ndjson"
FILTER_EVIDENCE_VERSION = "1"


def _physical_artifact_id(kind: str) -> str:
    """Return a fresh storage identity; semantic identities are recorded separately."""
    return f"{kind}:{uuid.uuid4().hex}"


@dataclass(frozen=True)
class ProfileEvidenceArtifact:
    artifact: Artifact
    ref: ArtifactRef
    record_count: int
    profile_id: str


@dataclass(frozen=True)
class SourcePairManifestArtifact:
    artifact: Artifact
    ref: ArtifactRef
    mapping_count: int


@dataclass(frozen=True)
class SourcePairInput:
    manifest: SourcePairManifestArtifact


@dataclass(frozen=True)
class M11CandidateInput:
    candidates: TrainingCandidateArtifact
    evidence: ProfileEvidenceArtifact
    source_pair_original_candidates: TrainingCandidateArtifact | None = None
    source_pair_original_qa_results: QAResultArtifact | None = None
    source_pair_decisions: DecisionEvidenceArtifact | None = None


@dataclass(frozen=True)
class M11DatasetExportArtifact:
    artifact: Artifact
    ref: ArtifactRef
    split: str
    record_count: int


@dataclass(frozen=True)
class M11DatasetManifestArtifact:
    artifact: Artifact
    ref: ArtifactRef
    dataset_id: str
    counts: Mapping[str, int]


@dataclass(frozen=True)
class M11SplitInput:
    training: TrainingRecordArtifact
    qa_results: QAResultArtifact
    candidates: TrainingCandidateArtifact
    evidence: ProfileEvidenceArtifact


@dataclass(frozen=True)
class M11ExportInput:
    training: TrainingRecordArtifact
    split: SplitAssignmentArtifact
    qa_results: QAResultArtifact
    candidates: TrainingCandidateArtifact
    evidence: ProfileEvidenceArtifact
    source_record_artifact: Artifact
    target_record_artifact: Artifact | None = None


def _hash_text(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _artifact_binding(artifact: Artifact) -> dict[str, Any]:
    return {
        "artifact_id": artifact.artifact_id,
        "content_hash": artifact.content_hash,
        "size_bytes": artifact.size_bytes,
        "schema_id": artifact.schema_id,
        "schema_version": artifact.schema_version,
        "source_asset_id": artifact.source_asset_id,
        "record_count": artifact.metadata.get("record_count"),
    }


def _read_bounded_json_line(stream: Any, code: str) -> dict[str, Any] | None:
    raw = stream.readline(MAX_PROFILE_LINE_BYTES + 1)
    if raw == b"":
        return None
    if (
        len(raw) > MAX_PROFILE_LINE_BYTES
        or not raw.endswith(b"\n")
        or raw.endswith(b"\r\n")
    ):
        raise DatasetStageError(code, "profile line exceeds its canonical bound")
    try:
        value = json.loads(raw[:-1].decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetStageError(code, "profile line is invalid") from exc
    if not isinstance(value, dict) or canonical_bytes(value) + b"\n" != raw:
        raise DatasetStageError(code, "profile line is not canonical JSON")
    return value


def _bounded_records(stream: Any) -> Iterator[Record]:
    while True:
        raw = stream.readline(MAX_PROFILE_LINE_BYTES + 1)
        if raw == b"":
            return
        if (
            len(raw) > MAX_PROFILE_LINE_BYTES
            or not raw.endswith(b"\n")
            or raw.endswith(b"\r\n")
        ):
            raise DatasetStageError("DF800", "Record line exceeds profile bound")
        try:
            rows = iter_record_ndjson(io.BytesIO(raw))
            record = next(rows)
        except (StopIteration, TypeError, ValueError) as exc:
            raise DatasetStageError("DF800", "Record Artifact row is invalid") from exc
        try:
            next(rows)
        except StopIteration:
            pass
        else:
            raise DatasetStageError("DF800", "Record line has trailing content")
        yield record


def _semantic_record_ref(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ordinal": value["ordinal"],
        "source_asset_id": value["source_asset_id"],
        "record_id": value["record_id"],
        "record_content_sha256": value["record_content_sha256"],
    }


def source_pair_evidence_id(row: Mapping[str, Any]) -> str:
    """Hash semantic evidence only; physical Artifact bindings are excluded."""
    payload = {key: value for key, value in row.items() if key != "evidence_id"}
    payload["source_records"] = [
        _semantic_record_ref(item) for item in payload["source_records"]
    ]
    payload["target_records"] = [
        _semantic_record_ref(item) for item in payload["target_records"]
    ]
    return digest_id("source-pair-evidence", payload)


def parallel_book_group_id(source_asset_id: str, target_asset_id: str) -> str:
    return digest_id(
        "parallel-book-group",
        {
            "schema": "dataforge.parallel-book-group.v1",
            "profile_id": "parallel_book_dataset",
            "source_book_asset_id": source_asset_id,
            "target_book_asset_id": target_asset_id,
        },
    )


def _mapping_id(
    profile_id: str,
    source_records: Sequence[Mapping[str, Any]],
    target_records: Sequence[Mapping[str, Any]],
    cardinality: str,
) -> str:
    return digest_id(
        "profile-alignment",
        {
            "schema": "dataforge.profile-alignment.v1",
            "profile_id": profile_id,
            "cardinality": cardinality,
            "source_records": [
                {
                    key: value[key]
                    for key in ("source_asset_id", "record_id", "record_content_sha256")
                }
                for value in source_records
            ],
            "target_records": [
                {
                    key: value[key]
                    for key in ("source_asset_id", "record_id", "record_content_sha256")
                }
                for value in target_records
            ],
        },
    )


def _candidate_identity(candidate: TrainingCandidate) -> dict[str, Any]:
    lineage = candidate.lineage
    return {
        "schema": "dataforge.training-candidate.v2",
        "mode": "source_pair",
        "source_record_id": candidate.source_record_id,
        "source_asset_id": candidate.source_asset_id,
        "source_group_id": candidate.source_group_id,
        "input": candidate.input,
        "target": candidate.target,
        "teacher_request_id": None,
        "source_pair_evidence_id": lineage["source_pair_evidence_id"],
        "source_pair_target_origin": lineage["source_pair_target_origin"],
        "source_pair_edit_decision_id": lineage["source_pair_edit_decision_id"],
    }


def _candidate(
    source: Record,
    source_artifact: Artifact,
    target: str,
    group_id: str,
    evidence_id: str,
    *,
    input_text: str | None = None,
    origin: str = "source_authored",
    edit_decision_id: str | None = None,
) -> TrainingCandidate:
    lineage = {
        "record_artifact_id": source_artifact.artifact_id,
        "record_artifact_hash": source_artifact.content_hash,
        "teacher_result_artifact_id": None,
        "teacher_result_artifact_hash": None,
        "teacher_batch_identity": None,
        "teacher_attempt": None,
        "source_pair_evidence_id": evidence_id,
        "source_pair_target_origin": origin,
        "source_pair_edit_decision_id": edit_decision_id,
    }
    value = TrainingCandidate(
        candidate_id="",
        mode="source_pair",
        source_record_id=source.id,
        source_asset_id=source.asset_id,
        source_group_id=group_id,
        input=source.content if input_text is None else input_text,
        target=target,
        teacher_request_id=None,
        teacher_provider_id=None,
        teacher_model_id=None,
        teacher_prompt_id=None,
        teacher_prompt_version=None,
        lineage=lineage,
    )
    identity = _candidate_identity(value)
    return TrainingCandidate(
        candidate_id=digest_id("training-candidate", identity),
        mode=value.mode,
        source_record_id=value.source_record_id,
        source_asset_id=value.source_asset_id,
        source_group_id=value.source_group_id,
        input=value.input,
        target=value.target,
        teacher_request_id=value.teacher_request_id,
        teacher_provider_id=value.teacher_provider_id,
        teacher_model_id=value.teacher_model_id,
        teacher_prompt_id=value.teacher_prompt_id,
        teacher_prompt_version=value.teacher_prompt_version,
        lineage=lineage,
    )


def _record_ref(record: Record, artifact: Artifact, ordinal: int) -> dict[str, Any]:
    return {
        "ordinal": ordinal,
        "source_asset_id": record.asset_id,
        "record_id": record.id,
        "record_content_sha256": _hash_text(record.content),
        "record_artifact_id": artifact.artifact_id,
        "record_artifact_hash": artifact.content_hash,
    }


def _evidence_row(
    *,
    profile_id: str,
    group_id: str,
    source_records: Sequence[Mapping[str, Any]],
    target_records: Sequence[Mapping[str, Any]],
    input_projection: Mapping[str, Any],
    target_projection: Mapping[str, Any],
    segmentation_policy: Mapping[str, Any],
    alignment_policy: Mapping[str, Any],
    mapping_status: str = "matched",
    origin: str = "source_authored",
    generation_evidence_id: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema": "dataforge.source-pair-evidence.v1",
        "profile_id": profile_id,
        "profile_version": "1",
        "group_id": group_id,
        "mapping_status": mapping_status,
        "source_records": [dict(item) for item in source_records],
        "target_records": [dict(item) for item in target_records],
        "input_projection": dict(input_projection),
        "target_projection": dict(target_projection),
        "segmentation_policy": dict(segmentation_policy),
        "alignment_policy": dict(alignment_policy),
        "origin": origin,
        "generation_evidence_id": generation_evidence_id,
    }
    row["evidence_id"] = source_pair_evidence_id(row)
    return row


def _publish_evidence(
    store: ArtifactStore,
    temp: Any,
    *,
    stage_signature_value: str,
    profile_id: str,
    count: int,
    provenance: Mapping[str, Any],
    schema_id: str = PROFILE_EVIDENCE_SCHEMA,
    schema_version: str = PROFILE_EVIDENCE_VERSION,
) -> ProfileEvidenceArtifact:
    temp.close()
    artifact_id = _physical_artifact_id("m11-evidence")
    ref = store.publish_atomic(temp, artifact_id=artifact_id)
    artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type="application/x-ndjson",
        schema_id=schema_id,
        schema_version=schema_version,
        producer_stage_signature=stage_signature_value,
        metadata={"record_count": count, "profile_id": profile_id},
        provenance=dict(provenance),
    )
    return ProfileEvidenceArtifact(artifact, ref, count, profile_id)


def _verified_record_artifact(
    store: ArtifactStore, value: Mapping[str, Any]
) -> Artifact:
    required = {
        "artifact_id",
        "content_hash",
        "size_bytes",
        "schema_id",
        "schema_version",
        "source_asset_id",
        "record_count",
    }
    if set(value) != required:
        raise DatasetStageError("DF804", "Record Artifact binding is invalid")
    artifact = Artifact(
        artifact_id=value["artifact_id"],
        content_hash=value["content_hash"],
        size_bytes=value["size_bytes"],
        media_type="application/x-ndjson",
        schema_id=value["schema_id"],
        schema_version=value["schema_version"],
        source_asset_id=value["source_asset_id"],
        metadata={"record_count": value["record_count"]},
    )
    ref = ArtifactRef(artifact.artifact_id, artifact.content_hash)
    if (
        artifact.schema_id != "dataforge.record.ndjson"
        or artifact.schema_version != "1"
    ):
        raise DatasetStageError("DF800", "Record Artifact schema is unsupported")
    try:
        validate_artifact(store, artifact, ref, "DF805")
    except ValueError as exc:
        raise DatasetStageError(
            "DF805", "Record Artifact failed integrity validation"
        ) from exc
    return artifact


def publish_parallel_book_manifest(
    store: ArtifactStore,
    source: RecordArtifact,
    target: RecordArtifact,
    mappings: Iterable[tuple[Sequence[str], Sequence[str]]],
    *,
    group_id: str | None = None,
) -> SourcePairManifestArtifact:
    """Publish explicit alignment; unsupported cardinalities remain evidence rows."""
    if (
        source.artifact.schema_id != "dataforge.record.ndjson"
        or source.artifact.schema_version != "1"
    ):
        raise DatasetStageError("DF800", "source Record Artifact schema is invalid")
    if (
        target.artifact.schema_id != "dataforge.record.ndjson"
        or target.artifact.schema_version != "1"
    ):
        raise DatasetStageError("DF800", "target Record Artifact schema is invalid")
    if not source.source_asset_id or not target.source_asset_id:
        raise DatasetStageError("DF801", "paired Asset identity is missing")
    selected_group = group_id or parallel_book_group_id(
        source.source_asset_id, target.source_asset_id
    )
    if not isinstance(selected_group, str) or not selected_group:
        raise DatasetStageError("DF801", "paired group identity is invalid")
    temp = store.put_temp()
    count = 0
    source_binding = _artifact_binding(source.artifact)
    target_binding = _artifact_binding(target.artifact)
    try:
        with TemporaryExternalIndex() as assigned:
            for ordinal, (source_ids, target_ids) in enumerate(mappings):
                if (
                    not isinstance(source_ids, Sequence)
                    or isinstance(source_ids, (str, bytes))
                    or not isinstance(target_ids, Sequence)
                    or isinstance(target_ids, (str, bytes))
                    or len(source_ids) > MAX_PAIR_SIDE_RECORDS
                    or len(target_ids) > MAX_PAIR_SIDE_RECORDS
                ):
                    raise DatasetStageError(
                        "DF804", "mapping cardinality exceeds fixed bound"
                    )
                source_values = list(source_ids)
                target_values = list(target_ids)
                if any(
                    not isinstance(item, str) or not item
                    for item in source_values + target_values
                ):
                    raise DatasetStageError(
                        "DF804", "mapping contains an invalid Record ID"
                    )
                if len(set(source_values)) != len(source_values) or len(
                    set(target_values)
                ) != len(target_values):
                    raise DatasetStageError("DF804", "mapping repeats a Record ID")
                for side, record_ids in (
                    ("source", source_values),
                    ("target", target_values),
                ):
                    if any(
                        not assigned.add_seen(f"{side}:{record_id}")
                        for record_id in record_ids
                    ):
                        raise DatasetStageError(
                            "DF804", "Record ID is reused by another mapping"
                        )
                if not source_values or not target_values:
                    status = "missing_side"
                elif len(source_values) != 1 or len(target_values) != 1:
                    status = "unsupported_cardinality"
                else:
                    status = "matched"
                write_json_line(
                    temp,
                    {
                        "schema": f"{PAIR_MANIFEST_SCHEMA}@{PAIR_MANIFEST_VERSION}",
                        "ordinal": ordinal,
                        "profile_id": "parallel_book_dataset",
                        "profile_version": "1",
                        "group_id": selected_group,
                        "mapping_status": status,
                        "source_artifact": source_binding,
                        "target_artifact": target_binding,
                        "source_record_ids": source_values,
                        "target_record_ids": target_values,
                        "segmentation_policy": {
                            "policy_id": "record-boundary-v1",
                            "policy_version": "1",
                        },
                        "alignment_policy": {
                            "policy_id": "explicit-record-map-v1",
                            "policy_version": "1",
                            "cardinality": f"{len(source_values)}:{len(target_values)}",
                        },
                    },
                )
                count += 1
                if count > MAX_PROFILE_RECORDS:
                    raise DatasetStageError(
                        "DF800", "mapping count exceeds profile bound"
                    )
        temp.close()
        ref = store.publish_atomic(
            temp,
            artifact_id="source-pair-manifest:"
            + digest_id(
                "parallel-book-manifest",
                {
                "source": {
                        "artifact_id": source.ref.artifact_id,
                        "hash": source.ref.content_hash,
                    },
                    "target": {
                        "artifact_id": target.ref.artifact_id,
                        "hash": target.ref.content_hash,
                    },
                    "manifest_hash": _hash_published_temp(store, temp),
                },
            ).split(":")[-1],
        )
    except Exception:
        try:
            temp.close()
        except (OSError, ValueError):
            pass
        raise
    artifact = Artifact(
        ref.artifact_id,
        ref.content_hash,
        store.stat(ref).size_bytes,
        "application/x-ndjson",
        PAIR_MANIFEST_SCHEMA,
        PAIR_MANIFEST_VERSION,
        source_asset_id=source.source_asset_id,
        metadata={"mapping_count": count, "profile_id": "parallel_book_dataset"},
        provenance={
            "source_record_artifact_id": source.artifact.artifact_id,
            "source_record_artifact_hash": source.ref.content_hash,
            "source_record_artifact": source_binding,
            "target_record_artifact_id": target.artifact.artifact_id,
            "target_record_artifact_hash": target.ref.content_hash,
            "target_record_artifact": target_binding,
        },
    )
    return SourcePairManifestArtifact(artifact, ref, count)


def _hash_published_temp(store: ArtifactStore, temp: Any) -> str:
    with temp.open_for_read() as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _single_input(inputs: Iterable[Any], code: str) -> Any:
    iterator = iter(inputs)
    try:
        value = next(iterator)
    except StopIteration as exc:
        raise DatasetStageError(code, "profile input is missing") from exc
    try:
        next(iterator)
    except StopIteration:
        return value
    raise DatasetStageError(code, "profile input contains extra values")


def _record_input(store: ArtifactStore, value: Any, code: str) -> RecordArtifact:
    if not isinstance(value, RecordArtifact):
        raise DatasetStageError(code, "profile input must be a Record Artifact")
    if (
        value.artifact.schema_id != "dataforge.record.ndjson"
        or value.artifact.schema_version != "1"
        or value.source_asset_id != value.artifact.source_asset_id
    ):
        raise DatasetStageError(code, "Record Artifact contract is invalid")
    try:
        validate_artifact(store, value.artifact, value.ref, code)
    except ValueError as exc:
        raise DatasetStageError(code, "Record Artifact integrity check failed") from exc
    return value


def _publish_records(
    store: ArtifactStore,
    temp: Any,
    *,
    artifact_id: str,
    stage_signature_value: str,
    source_asset_id: str,
    record_count: int,
    provenance: Mapping[str, Any],
) -> RecordArtifact:
    temp.close()
    ref = store.publish_atomic(temp, artifact_id=artifact_id)
    artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type="application/x-ndjson",
        schema_id="dataforge.record.ndjson",
        schema_version="1",
        producer_stage_signature=stage_signature_value,
        source_asset_id=source_asset_id,
        metadata={"record_count": record_count},
        provenance=dict(provenance),
    )
    return RecordArtifact(source_asset_id, artifact, ref, record_count)


def _instruction_projection(content: str) -> tuple[str, str, str | None]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate instruction field")
            result[key] = value
        return result

    try:
        value = json.loads(content, object_pairs_hook=reject_duplicates)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise DatasetStageError(
            "DF802", "instruction Record is not valid JSON"
        ) from exc
    if (
        not isinstance(value, dict)
        or set(value) - {"instruction", "context", "output"}
        or not isinstance(value.get("instruction"), str)
        or not value["instruction"].strip()
        or not isinstance(value.get("output"), str)
        or not value["output"].strip()
        or ("context" in value and not isinstance(value["context"], str))
    ):
        raise DatasetStageError("DF802", "instruction Record fields are invalid")
    instruction = unicodedata.normalize("NFC", value["instruction"])
    output = unicodedata.normalize("NFC", value["output"])
    context = (
        unicodedata.normalize("NFC", value["context"]) if "context" in value else None
    )
    if context is None:
        projected = f"Instruction:\n{instruction}\n\nResponse:"
    else:
        projected = f"Instruction:\n{instruction}\n\nContext:\n{context}\n\nResponse:"
    return projected, output, context


class MonolingualCleanupStage(ProcessingStage):
    """Apply only the locked, deterministic monolingual normalization/filter policy."""

    def __init__(self, store: ArtifactStore) -> None:
        self.store = store

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="m11_monolingual_cleanup",
            stage_class="dataforge.datasets.m11.MonolingualCleanupStage",
            stage_version="1",
            input=IOContract("dataforge.record.ndjson", "1"),
            output=IOContract("dataforge.record.ndjson", "1"),
            resources=ResourceSpec(cpu=1, memory_mb=512, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: RecordArtifact) -> str:
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "normalization": "nfc-crlf-cr-to-lf-leading-bom-v1",
                "deduplication": "exact-normalized-content-sha256-first-v1",
                "empty": "drop-if-whitespace-only-v1",
                "control": "reject-nul-other-c0-and-del-v1",
                "source_record_artifact_id": value.artifact.artifact_id,
            },
            [value.ref.content_hash],
        )

    stage_signature = signature

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        source = _record_input(self.store, _single_input(inputs, "DF800"), "DF800")
        signature = self.signature(source)
        records_temp = self.store.put_temp()
        evidence_temp = self.store.put_temp()
        writer = RecordNDJSONWriter(records_temp)
        evidence_count = 0
        ordinal = 0
        try:
            with (
                TemporaryExternalIndex() as seen,
                self.store.open(source.ref) as stream,
            ):
                for record in _bounded_records(stream):
                    if record.asset_id != source.source_asset_id:
                        raise DatasetStageError(
                            "DF801", "Record belongs to another source Asset"
                        )
                    content = record.content
                    content = content.removeprefix("\ufeff")
                    content = content.replace("\r\n", "\n").replace("\r", "\n")
                    content = unicodedata.normalize("NFC", content)
                    if any(
                        unicodedata.category(char) == "Cc" and char not in "\n\t"
                        for char in content
                    ):
                        raise DatasetStageError(
                            "DF803", "Record contains forbidden controls"
                        )
                    content_hash = _hash_text(content)
                    if not content.strip():
                        reason = "empty_after_normalization"
                    elif not seen.add_seen(content_hash):
                        reason = "duplicate_normalized_content"
                    else:
                        reason = None
                    if reason is None:
                        writer.write(
                            Record(
                                record.id,
                                record.asset_id,
                                content,
                                record.media_refs,
                                record.metadata,
                                record.extensions,
                                record.lineage,
                            )
                        )
                    else:
                        write_json_line(
                            evidence_temp,
                            {
                                "schema": f"{FILTER_EVIDENCE_SCHEMA}@{FILTER_EVIDENCE_VERSION}",
                                "ordinal": ordinal,
                                "record_id": record.id,
                                "normalized_content_sha256": content_hash,
                                "disposition": "filtered",
                                "reason": reason,
                            },
                        )
                        evidence_count += 1
                    ordinal += 1
                    if ordinal > MAX_PROFILE_RECORDS:
                        raise DatasetStageError(
                            "DF800", "Record count exceeds profile bound"
                        )
            if ordinal != source.record_count:
                raise DatasetStageError(
                    "DF804", "Record Artifact count does not match rows"
                )
            evidence = _publish_evidence(
                self.store,
                evidence_temp,
                stage_signature_value=signature,
                profile_id="monolingual_cleanup",
                count=evidence_count,
                provenance={
                    "source_record_artifact_id": source.artifact.artifact_id,
                    "source_record_artifact_hash": source.ref.content_hash,
                },
                schema_id=FILTER_EVIDENCE_SCHEMA,
                schema_version=FILTER_EVIDENCE_VERSION,
            )
            output = _publish_records(
                self.store,
                records_temp,
            artifact_id=_physical_artifact_id("m11-monolingual-records"),
                stage_signature_value=signature,
                source_asset_id=source.source_asset_id,
                record_count=writer.count,
                provenance={
                    "source_record_artifact_id": source.artifact.artifact_id,
                    "source_record_artifact_hash": source.ref.content_hash,
                    "filter_evidence_artifact_id": evidence.artifact.artifact_id,
                    "filter_evidence_artifact_hash": evidence.ref.content_hash,
                    "filter_evidence_schema": f"{FILTER_EVIDENCE_SCHEMA}@{FILTER_EVIDENCE_VERSION}",
                    "normalization_policy_id": "monolingual-cleanup-v1",
                },
            )
        except Exception:
            for temp in (records_temp, evidence_temp):
                try:
                    temp.close()
                except (OSError, ValueError):
                    pass
            raise
        yield output
        yield evidence


class InstructionDatasetStage(ProcessingStage):
    def __init__(self, store: ArtifactStore) -> None:
        self.store = store

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="m11_instruction_dataset",
            stage_class="dataforge.datasets.m11.InstructionDatasetStage",
            stage_version="1",
            input=IOContract("dataforge.record.ndjson", "1"),
            output=IOContract("dataforge.training-candidate.ndjson", "2"),
            resources=ResourceSpec(cpu=1, memory_mb=512, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: RecordArtifact) -> str:
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "profile_id": "instruction_dataset",
                "projection_policy_id": "instruction-context-v1",
                "candidate_schema": "dataforge.training-candidate.ndjson@2",
                "source_record_artifact_id": value.artifact.artifact_id,
            },
            [value.ref.content_hash],
        )

    stage_signature = signature

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        source = _record_input(self.store, _single_input(inputs, "DF802"), "DF802")
        signature = self.signature(source)
        candidate_temp = self.store.put_temp()
        evidence_temp = self.store.put_temp()
        count = 0
        try:
            with self.store.open(source.ref) as stream:
                for record in _bounded_records(stream):
                    if record.asset_id != source.source_asset_id:
                        raise DatasetStageError(
                            "DF801", "Record belongs to another source Asset"
                        )
                    group_id = record.asset_id
                    if source.artifact.metadata.get("source_group_policy") == "studio-sft-example-v1":
                        group_id = record.metadata.get("source_group_id")
                        if not isinstance(group_id, str) or not group_id:
                            raise DatasetStageError("DF801", "SFT example group is missing")
                    projected, output, context = _instruction_projection(record.content)
                    source_ref = _record_ref(record, source.artifact, count)
                    evidence_row = _evidence_row(
                        profile_id="instruction_dataset",
                        group_id=group_id,
                        source_records=[source_ref],
                        target_records=[source_ref],
                        input_projection={
                            "policy_id": "instruction-context-v1",
                            "projected_input": projected,
                            "source_content_sha256": _hash_text(record.content),
                            "context_present": context is not None,
                        },
                        target_projection={
                            "policy_id": "authored-output-v1",
                            "target_content_sha256": _hash_text(output),
                        },
                        segmentation_policy={"policy_id": "single-record-v1"},
                        alignment_policy={
                            "policy_id": "instruction-record-v1",
                            "cardinality": "1:1",
                        },
                    )
                    write_json_line(evidence_temp, evidence_row)
                    candidate = _candidate(
                        record,
                        source.artifact,
                        output,
                        group_id,
                        evidence_row["evidence_id"],
                        input_text=projected,
                    )
                    write_json_line(candidate_temp, candidate_dict(candidate))
                    count += 1
                    if count > MAX_PROFILE_RECORDS:
                        raise DatasetStageError(
                            "DF800", "Record count exceeds profile bound"
                        )
            if count != source.record_count:
                raise DatasetStageError(
                    "DF804", "Record Artifact count does not match rows"
                )
            evidence = _publish_evidence(
                self.store,
                evidence_temp,
                stage_signature_value=signature,
                profile_id="instruction_dataset",
                count=count,
                provenance={
                    "source_record_artifact_id": source.artifact.artifact_id,
                    "source_record_artifact_hash": source.ref.content_hash,
                },
            )
            candidate_temp.close()
            candidate_ref = self.store.publish_atomic(
                candidate_temp, artifact_id=_physical_artifact_id("m11-candidates")
            )
            candidate_artifact = Artifact(
                candidate_ref.artifact_id,
                candidate_ref.content_hash,
                self.store.stat(candidate_ref).size_bytes,
                "application/x-ndjson",
                "dataforge.training-candidate.ndjson",
                "2",
                producer_stage_signature=signature,
                metadata={
                    "candidate_count": count,
                    "mode": "source_pair",
                    "profile_id": "instruction_dataset",
                    "candidate_schema_version": "2",
                    "source_pair_evidence_artifact_id": evidence.artifact.artifact_id,
                    "source_pair_evidence_artifact_hash": evidence.ref.content_hash,
                },
                provenance={
                    "record_artifact_id": source.artifact.artifact_id,
                    "record_artifact_hash": source.ref.content_hash,
                    "source_pair_evidence_artifact_id": evidence.artifact.artifact_id,
                    "source_pair_evidence_artifact_hash": evidence.ref.content_hash,
                    "source_pair_evidence_schema": f"{PROFILE_EVIDENCE_SCHEMA}@{PROFILE_EVIDENCE_VERSION}",
                    "candidate_policy_id": "instruction-dataset-candidate-v1",
                },
            )
        except Exception:
            for temp in (candidate_temp, evidence_temp):
                try:
                    temp.close()
                except (OSError, ValueError):
                    pass
            raise
        candidate_output = TrainingCandidateArtifact(
            candidate_artifact,
            candidate_ref,
            count,
            "source_pair",
            source.artifact,
            None,
            evidence.artifact,
        )
        yield candidate_output
        yield evidence


def _spool_record_artifact(
    store: ArtifactStore,
    artifact_binding: Mapping[str, Any],
    side: str,
    index: TemporaryRecordIndex,
    spool: Any,
) -> Artifact:
    artifact = _verified_record_artifact(store, artifact_binding)
    ref = ArtifactRef(artifact.artifact_id, artifact.content_hash)
    count = 0
    with store.open(ref) as stream:
        for record in _bounded_records(stream):
            if record.asset_id != artifact.source_asset_id:
                raise DatasetStageError(
                    "DF801", "Record belongs to another source Asset"
                )
            encoded = encode_record(record)
            offset = spool.tell()
            spool.write(encoded)
            if not index.add(
                side, record.id, record.asset_id, count, offset, len(encoded)
            ):
                raise DatasetStageError("DF804", "Record Artifact repeats a Record ID")
            count += 1
            if count > MAX_PROFILE_RECORDS:
                raise DatasetStageError(
                    "DF800", "Record Artifact exceeds profile bound"
                )
    if artifact.metadata.get("record_count") != count:
        raise DatasetStageError(
            "DF804", "Record Artifact count does not match its rows"
        )
    return artifact


def _spooled_record(spool: Any, location: tuple[str, int, int, int]) -> Record:
    _, _, offset, length = location
    spool.seek(offset)
    raw = spool.read(length)
    try:
        return next(iter_record_ndjson(io.BytesIO(raw)))
    except (StopIteration, TypeError, ValueError) as exc:
        raise DatasetStageError("DF804", "spooled Record is invalid") from exc


class ParallelBookDatasetStage(ProcessingStage):
    def __init__(self, store: ArtifactStore) -> None:
        self.store = store

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="m11_parallel_book_dataset",
            stage_class="dataforge.datasets.m11.ParallelBookDatasetStage",
            stage_version="1",
            input=IOContract(PAIR_MANIFEST_SCHEMA, PAIR_MANIFEST_VERSION),
            output=IOContract("dataforge.training-candidate.ndjson", "2"),
            resources=ResourceSpec(cpu=1, memory_mb=768, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(
        self, value: SourcePairManifestArtifact | SourcePairInput
    ) -> str:
        manifest = value.manifest if isinstance(value, SourcePairInput) else value
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "profile_id": "parallel_book_dataset",
                "candidate_schema": "dataforge.training-candidate.ndjson@2",
            },
            [manifest.ref.content_hash],
        )

    stage_signature = signature

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        manifest = _single_input(inputs, "DF804")
        if isinstance(manifest, SourcePairInput):
            manifest = manifest.manifest
        if not isinstance(manifest, SourcePairManifestArtifact):
            raise DatasetStageError(
                "DF804", "parallel profile requires a manifest Artifact"
            )
        try:
            validate_artifact(self.store, manifest.artifact, manifest.ref, "DF804")
        except ValueError as exc:
            raise DatasetStageError(
                "DF804", "pair manifest integrity check failed"
            ) from exc
        if (
            manifest.artifact.schema_id != PAIR_MANIFEST_SCHEMA
            or manifest.artifact.schema_version != PAIR_MANIFEST_VERSION
        ):
            raise DatasetStageError("DF804", "pair manifest schema is unsupported")
        signature = self.signature(manifest)
        candidates_temp = self.store.put_temp()
        evidence_temp = self.store.put_temp()
        spool = tempfile.TemporaryFile(  # noqa: SIM115 - spool spans manifest parsing and candidate emission
            mode="w+b"
        )
        count = 0
        mapping_count = 0
        try:
            with TemporaryRecordIndex() as index:
                source_binding: dict[str, Any] | None = None
                target_binding: dict[str, Any] | None = None
                source_artifact: Artifact | None = None
                target_artifact: Artifact | None = None
                group_id: str | None = None
                source_provenance = manifest.artifact.provenance.get(
                    "source_record_artifact"
                )
                target_provenance = manifest.artifact.provenance.get(
                    "target_record_artifact"
                )
                if isinstance(source_provenance, Mapping) and isinstance(
                    target_provenance, Mapping
                ):
                    source_binding = dict(source_provenance)
                    target_binding = dict(target_provenance)
                    source_artifact = _spool_record_artifact(
                        self.store, source_binding, "source", index, spool
                    )
                    target_artifact = _spool_record_artifact(
                        self.store, target_binding, "target", index, spool
                    )
                with self.store.open(manifest.ref) as manifest_stream:
                    while True:
                        row = _read_bounded_json_line(manifest_stream, "DF804")
                        if row is None:
                            break
                        if (
                            set(row)
                            != {
                                "schema",
                                "ordinal",
                                "profile_id",
                                "profile_version",
                                "group_id",
                                "mapping_status",
                                "source_artifact",
                                "target_artifact",
                                "source_record_ids",
                                "target_record_ids",
                                "segmentation_policy",
                                "alignment_policy",
                            }
                            or row.get("schema")
                            != f"{PAIR_MANIFEST_SCHEMA}@{PAIR_MANIFEST_VERSION}"
                            or row.get("profile_id") != "parallel_book_dataset"
                            or row.get("profile_version") != "1"
                            or row.get("ordinal") != mapping_count
                            or not isinstance(row.get("group_id"), str)
                        ):
                            raise DatasetStageError(
                                "DF804", "pair manifest row is invalid"
                            )
                        if source_binding is None:
                            source_binding = row["source_artifact"]
                            target_binding = row["target_artifact"]
                            source_artifact = _spool_record_artifact(
                                self.store, source_binding, "source", index, spool
                            )
                            target_artifact = _spool_record_artifact(
                                self.store, target_binding, "target", index, spool
                            )
                            if not isinstance(
                                source_artifact.source_asset_id, str
                            ) or not isinstance(target_artifact.source_asset_id, str):
                                raise DatasetStageError(
                                    "DF804", "book Asset identity is missing"
                                )
                        elif (
                            row["source_artifact"] != source_binding
                            or row["target_artifact"] != target_binding
                        ):
                            raise DatasetStageError(
                                "DF804", "manifest mixes Record Artifacts"
                            )
                        if group_id is None:
                            group_id = row["group_id"]
                        elif group_id != row["group_id"]:
                            raise DatasetStageError(
                                "DF804", "manifest mixes source groups"
                            )
                        source_ids = row["source_record_ids"]
                        target_ids = row["target_record_ids"]
                        if (
                            not isinstance(source_ids, list)
                            or not isinstance(target_ids, list)
                            or any(
                                not isinstance(item, str) or not item
                                for item in source_ids + target_ids
                            )
                            or row["mapping_status"]
                            not in {
                                "matched",
                                "missing_side",
                                "unsupported_cardinality",
                            }
                        ):
                            raise DatasetStageError(
                                "DF804", "manifest mapping is malformed"
                            )
                        source_records: list[Record] = []
                        target_records: list[Record] = []
                        for side, ids, destination in (
                            ("source", source_ids, source_records),
                            ("target", target_ids, target_records),
                        ):
                            if len(ids) > MAX_PAIR_SIDE_RECORDS or len(set(ids)) != len(
                                ids
                            ):
                                raise DatasetStageError(
                                    "DF804", "manifest cardinality is invalid"
                                )
                            for record_id in ids:
                                location = index.location(side, record_id)
                                if location is None:
                                    raise DatasetStageError(
                                        "DF804", "manifest references an unknown Record"
                                    )
                                destination.append(_spooled_record(spool, location))
                        if row["mapping_status"] == "matched" and (
                            len(source_records) != 1 or len(target_records) != 1
                        ):
                            raise DatasetStageError(
                                "DF804", "matched mapping is not one-to-one"
                            )
                        source_refs = [
                            _record_ref(
                                item,
                                source_artifact,
                                index.location("source", item.id)[1],
                            )
                            for item in source_records
                        ]
                        target_refs = [
                            _record_ref(
                                item,
                                target_artifact,
                                index.location("target", item.id)[1],
                            )
                            for item in target_records
                        ]
                        evidence_row = _evidence_row(
                            profile_id="parallel_book_dataset",
                            group_id=row["group_id"],
                            source_records=source_refs,
                            target_records=target_refs,
                            input_projection={"policy_id": "record-content-v1"},
                            target_projection={"policy_id": "record-content-v1"},
                            segmentation_policy=row["segmentation_policy"],
                            alignment_policy=row["alignment_policy"],
                            mapping_status=row["mapping_status"],
                        )
                        write_json_line(evidence_temp, evidence_row)
                        if row["mapping_status"] == "matched":
                            source_record = source_records[0]
                            target_record = target_records[0]
                            candidate = _candidate(
                                source_record,
                                source_artifact,
                                target_record.content,
                                row["group_id"],
                                evidence_row["evidence_id"],
                            )
                            write_json_line(candidates_temp, candidate_dict(candidate))
                            count += 1
                        mapping_count += 1
                        if mapping_count > MAX_PROFILE_RECORDS:
                            raise DatasetStageError(
                                "DF800", "mapping count exceeds profile bound"
                            )
                if source_artifact is None or target_artifact is None:
                    raise DatasetStageError(
                        "DF804", "manifest has no source/target Artifact binding"
                    )
                source_record_artifact = source_artifact
                evidence = _publish_evidence(
                    self.store,
                    evidence_temp,
                    stage_signature_value=signature,
                    profile_id="parallel_book_dataset",
                    count=mapping_count,
                    provenance={
                        "pair_manifest_artifact_id": manifest.artifact.artifact_id,
                        "pair_manifest_artifact_hash": manifest.ref.content_hash,
                    },
                )
                candidates_temp.close()
                candidate_ref = self.store.publish_atomic(
                    candidates_temp, artifact_id=_physical_artifact_id("m11-candidates")
                )
                candidate_artifact = Artifact(
                    candidate_ref.artifact_id,
                    candidate_ref.content_hash,
                    self.store.stat(candidate_ref).size_bytes,
                    "application/x-ndjson",
                    "dataforge.training-candidate.ndjson",
                    "2",
                    producer_stage_signature=signature,
                    metadata={
                        "candidate_count": count,
                        "mode": "source_pair",
                        "profile_id": "parallel_book_dataset",
                        "candidate_schema_version": "2",
                        "source_pair_evidence_artifact_id": evidence.artifact.artifact_id,
                        "source_pair_evidence_artifact_hash": evidence.ref.content_hash,
                    },
                    provenance={
                        "pair_manifest_artifact_id": manifest.artifact.artifact_id,
                        "pair_manifest_artifact_hash": manifest.ref.content_hash,
                        "source_pair_evidence_artifact_id": evidence.artifact.artifact_id,
                        "source_pair_evidence_artifact_hash": evidence.ref.content_hash,
                        "source_pair_evidence_schema": f"{PROFILE_EVIDENCE_SCHEMA}@{PROFILE_EVIDENCE_VERSION}",
                        "candidate_policy_id": "parallel-book-candidate-v1",
                        "source_group_id": group_id,
                    },
                )
                source_record_artifact = source_artifact
        except Exception:
            spool.close()
            for temp in (candidates_temp, evidence_temp):
                try:
                    temp.close()
                except (OSError, ValueError):
                    pass
            raise
        spool.close()
        candidate_output = TrainingCandidateArtifact(
            candidate_artifact,
            candidate_ref,
            count,
            "source_pair",
            source_record_artifact,
            None,
            evidence.artifact,
        )
        yield candidate_output
        yield evidence


def _evidence_row_at(spool: Any, location: tuple[str, int, int, int]) -> dict[str, Any]:
    _, _, offset, length = location
    spool.seek(offset)
    raw = spool.read(length)
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetStageError("DF806", "source-pair evidence row is invalid") from exc
    if not isinstance(value, dict) or canonical_bytes(value) + b"\n" != raw:
        raise DatasetStageError("DF806", "source-pair evidence row is non-canonical")
    return value


def _validate_source_pair_evidence(
    candidate: TrainingCandidate,
    row: Mapping[str, Any],
) -> bool:
    if row.get("schema") != "dataforge.source-pair-evidence.v1":
        return False
    if row.get("evidence_id") != source_pair_evidence_id(row):
        return False
    if row.get("group_id") != candidate.source_group_id:
        return False
    source_records = row.get("source_records")
    target_records = row.get("target_records")
    if (
        not isinstance(source_records, list)
        or not source_records
        or not isinstance(target_records, list)
        or not target_records
    ):
        return False
    source = source_records[0]
    if (
        source.get("record_id") != candidate.source_record_id
        or source.get("source_asset_id") != candidate.source_asset_id
        or candidate.lineage.get("record_artifact_id")
        != source.get("record_artifact_id")
        or candidate.lineage.get("record_artifact_hash")
        != source.get("record_artifact_hash")
    ):
        return False
    input_projection = row.get("input_projection")
    target_projection = row.get("target_projection")
    if not isinstance(input_projection, Mapping) or not isinstance(
        target_projection, Mapping
    ):
        return False
    if row.get("profile_id") == "instruction_dataset":
        return (
            input_projection.get("policy_id") == "instruction-context-v1"
            and input_projection.get("projected_input") == candidate.input
            and target_projection.get("policy_id") == "authored-output-v1"
            and target_projection.get("target_content_sha256")
            == _hash_text(str(candidate.target))
        )
    if row.get("profile_id") == "parallel_book_dataset":
        target = target_records[0]
        return (
            row.get("mapping_status") == "matched"
            and len(source_records) == 1
            and len(target_records) == 1
            and input_projection.get("policy_id") == "record-content-v1"
            and target_projection.get("policy_id") == "record-content-v1"
            and source.get("record_content_sha256") == _hash_text(candidate.input)
            and target.get("record_content_sha256") == _hash_text(str(candidate.target))
        )
    return False


def _accepted_source_pair(
    candidate: TrainingCandidate,
    qa_result_id: str,
) -> AcceptedTrainingRecord:
    evidence_id = str(candidate.lineage["source_pair_evidence_id"])
    identity = {
        "schema": "dataforge.training-record.v2",
        "candidate_id": candidate.candidate_id,
        "qa_result_id": qa_result_id,
        "source_record_id": candidate.source_record_id,
        "source_group_id": candidate.source_group_id,
        "mode": "source_pair",
        "input": candidate.input,
        "output": candidate.target,
        "teacher_request_id": None,
        "source_pair_evidence_id": evidence_id,
    }
    return AcceptedTrainingRecord(
        training_record_id=digest_id("training-record", identity),
        candidate_id=candidate.candidate_id,
        qa_result_id=qa_result_id,
        source_record_id=candidate.source_record_id,
        source_group_id=candidate.source_group_id,
        mode="source_pair",
        input=candidate.input,
        output=candidate.target,
        teacher_request_id=None,
        source_pair_evidence_id=evidence_id,
    )


def _iter_m11_artifact_rows(stream: Any, code: str) -> Iterator[tuple[bytes, dict[str, Any]]]:
    while True:
        raw = stream.readline(MAX_PROFILE_LINE_BYTES + 1)
        if raw == b"":
            return
        row = _read_bounded_json_line(io.BytesIO(raw), code)
        if row is None or canonical_bytes(row) + b"\n" != raw:
            raise DatasetStageError(code, "review proof row is not canonical")
        yield raw, row


def _index_human_edit_proofs(
    store: ArtifactStore,
    value: M11CandidateInput,
    spool: Any,
    index: TemporaryRecordIndex,
) -> None:
    from dataforge_workbench.reviews.wire import evidence_from_dict, qa_identity

    original_candidates = value.source_pair_original_candidates
    original_qa = value.source_pair_original_qa_results
    decisions = value.source_pair_decisions
    if original_candidates is None or original_qa is None or decisions is None:
        raise DatasetStageError("DF813", "human-edit proof inputs are incomplete")
    counts = {"candidate": 0, "qa": 0, "decision": 0}
    for side, wrapped in (
        ("candidate", original_candidates),
        ("qa", original_qa),
        ("decision", decisions),
    ):
        # All payload bytes are copied to the transient spool; SQLite keeps only IDs/offsets.
        with store.open(wrapped.ref) as stream:
            for ordinal, (raw, row) in enumerate(_iter_m11_artifact_rows(stream, "DF813")):
                try:
                    if side == "candidate":
                        parsed = candidate_from_dict(row, schema_version="2")
                        key = parsed.candidate_id
                    elif side == "qa":
                        from .wire import qa_from_dict

                        parsed = qa_from_dict(row)
                        if parsed.qa_result_id != qa_identity(parsed):
                            raise ValueError("QA identity")
                        key = parsed.candidate_id
                    else:
                        parsed = evidence_from_dict(row)
                        key = parsed.decision_id
                    offset = spool.tell()
                    spool.write(raw)
                    if not index.add(side, key, "", ordinal, offset, len(raw)):
                        raise ValueError("duplicate proof identity")
                except (TypeError, ValueError, KeyError) as exc:
                    raise DatasetStageError("DF813", "human-edit proof row is invalid") from exc
                counts[side] += 1
    if (
        counts["candidate"] != original_candidates.candidate_count
        or counts["qa"] != original_qa.candidate_count
        or counts["decision"] != decisions.decision_count
    ):
        raise DatasetStageError("DF813", "human-edit proof counts do not match")


def _spooled_json_row(spool: Any, index: TemporaryRecordIndex, side: str, key: str) -> dict[str, Any] | None:
    location = index.location(side, key)
    if location is None:
        return None
    return _evidence_row_at(spool, location)


def _validate_human_edited_candidate(
    candidate: TrainingCandidate,
    source_evidence: Mapping[str, Any],
    value: M11CandidateInput,
    spool: Any,
    index: TemporaryRecordIndex,
) -> bool:
    from dataforge_workbench.domain.review import ReviewAction
    from dataforge_workbench.reviews.wire import evidence_from_dict, qa_identity

    edit_decision_id = candidate.lineage.get("source_pair_edit_decision_id")
    evidence_id = candidate.lineage.get("source_pair_evidence_id")
    if not isinstance(edit_decision_id, str) or not isinstance(evidence_id, str):
        return False
    original_row = _spooled_json_row(spool, index, "candidate", candidate.candidate_id)
    if original_row is None:
        # Candidate identity changes on edit; locate its original through the exact DecisionEvidence row.
        decision_row = _spooled_json_row(spool, index, "decision", edit_decision_id)
        if decision_row is None:
            return False
        try:
            decision = evidence_from_dict(decision_row)
        except (TypeError, ValueError, KeyError):
            return False
        original_row = _spooled_json_row(spool, index, "candidate", decision.candidate_id)
    if original_row is None:
        return False
    try:
        original = candidate_from_dict(original_row, schema_version="2")
        if (
            original.lineage.get("source_pair_target_origin") != "source_authored"
            or original.lineage.get("source_pair_evidence_id") != evidence_id
            or not _validate_source_pair_evidence(original, source_evidence)
        ):
            return False
        original_qa_row = _spooled_json_row(spool, index, "qa", original.candidate_id)
        decision_row = _spooled_json_row(spool, index, "decision", edit_decision_id)
        if original_qa_row is None or decision_row is None:
            return False
        from .wire import qa_from_dict

        original_qa = qa_from_dict(original_qa_row)
        decision = evidence_from_dict(decision_row)
    except (TypeError, ValueError, KeyError):
        return False
    expected_edit = {"input": candidate.input, "target": candidate.target}
    return (
        original_qa.qa_result_id == qa_identity(original_qa)
        and original_qa.candidate_id == original.candidate_id
        and original_qa.source_record_id == original.source_record_id
        and original_qa.source_group_id == original.source_group_id
        and original_qa.status in {"REJECT", "SUSPICIOUS"}
        and decision.action is ReviewAction.EDIT
        and decision.decision_id == edit_decision_id
        and bool(decision.review_id)
        and decision.candidate_id == original.candidate_id
        and decision.qa_result_id == original_qa.qa_result_id
        and decision.expected_item_version >= 1
        and decision.edit_value == expected_edit
        and candidate.candidate_id != original.candidate_id
        and candidate.mode == original.mode == "source_pair"
        and candidate.source_record_id == original.source_record_id
        and candidate.source_asset_id == original.source_asset_id
        and candidate.source_group_id == original.source_group_id
        and candidate.lineage.get("source_pair_evidence_id")
        == original.lineage.get("source_pair_evidence_id")
        and candidate.lineage.get("source_pair_target_origin") == "human_edited"
        and candidate.lineage.get("source_pair_edit_decision_id") == decision.decision_id
        and candidate.lineage.get("record_artifact_id")
        == original.lineage.get("record_artifact_id")
        and candidate.lineage.get("record_artifact_hash")
        == original.lineage.get("record_artifact_hash")
    )


class M11DeterministicQAStage(ProcessingStage):
    """M11 Candidate V2 QA; M7's version-1 Stage and bytes remain untouched."""

    def __init__(
        self,
        store: ArtifactStore,
        config: DeterministicQAConfig | None = None,
    ) -> None:
        self.store = store
        self.config = config or DeterministicQAConfig()
        self.qa_policy_id = qa_policy_id(self.config)

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="m11_deterministic_qa",
            stage_class="dataforge.datasets.m11.M11DeterministicQAStage",
            stage_version="1",
            input=IOContract("dataforge.training-candidate.ndjson", "2"),
            output=IOContract("dataforge.qa-result.ndjson", "1"),
            resources=ResourceSpec(cpu=1, memory_mb=768, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: M11CandidateInput) -> str:
        parameters: dict[str, Any] = {
            "qa_policy_id": self.qa_policy_id,
            "candidate_schema": "dataforge.training-candidate.ndjson@2",
            "candidate_artifact_id": value.candidates.artifact.artifact_id,
            "evidence_artifact_id": value.evidence.artifact.artifact_id,
        }
        input_hashes = [value.candidates.ref.content_hash, value.evidence.ref.content_hash]
        proof_inputs = (
            value.source_pair_original_candidates,
            value.source_pair_original_qa_results,
            value.source_pair_decisions,
        )
        if any(item is not None for item in proof_inputs):
            if any(item is None for item in proof_inputs):
                raise DatasetStageError("DF813", "human-edit proof inputs are incomplete")
            parameters["human_edit_proof_artifact_ids"] = [
                item.artifact.artifact_id for item in proof_inputs
            ]
            input_hashes.extend(item.ref.content_hash for item in proof_inputs)
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            parameters,
            input_hashes,
        )

    stage_signature = signature

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        value = _single_input(inputs, "DF805")
        if not isinstance(value, M11CandidateInput):
            raise DatasetStageError(
                "DF805", "M11 QA requires Candidate and evidence Artifacts"
            )
        candidate_input = value.candidates
        evidence = value.evidence
        for artifact, ref, code in (
            (candidate_input.artifact, candidate_input.ref, "DF805"),
            (evidence.artifact, evidence.ref, "DF806"),
        ):
            try:
                validate_artifact(self.store, artifact, ref, code)
            except ValueError as exc:
                raise DatasetStageError(
                    code, "M11 QA input Artifact is invalid"
                ) from exc
        if (
            candidate_input.artifact.schema_id != "dataforge.training-candidate.ndjson"
            or candidate_input.artifact.schema_version != "2"
            or evidence.artifact.schema_id != PROFILE_EVIDENCE_SCHEMA
            or evidence.artifact.schema_version != PROFILE_EVIDENCE_VERSION
            or candidate_input.artifact.provenance.get(
                "source_pair_evidence_artifact_id"
            )
            != evidence.artifact.artifact_id
            or candidate_input.artifact.provenance.get(
                "source_pair_evidence_artifact_hash"
            )
            != evidence.ref.content_hash
        ):
            raise DatasetStageError("DF806", "Candidate/evidence bindings are invalid")
        proof_inputs = (
            value.source_pair_original_candidates,
            value.source_pair_original_qa_results,
            value.source_pair_decisions,
        )
        if any(item is not None for item in proof_inputs):
            if any(item is None for item in proof_inputs):
                raise DatasetStageError("DF813", "human-edit proof inputs are incomplete")
            original_candidates, original_qa, decisions = proof_inputs
            if original_candidates is None or original_qa is None or decisions is None:
                raise DatasetStageError("DF813", "human-edit proof inputs are incomplete")
            for artifact, ref, schema, version, code in (
                (
                    original_candidates.artifact,
                    original_candidates.ref,
                    "dataforge.training-candidate.ndjson",
                    "2",
                    "DF813",
                ),
                (
                    original_qa.artifact,
                    original_qa.ref,
                    "dataforge.qa-result.ndjson",
                    "1",
                    "DF813",
                ),
                (
                    decisions.artifact,
                    decisions.ref,
                    "dataforge.review-decision-evidence.ndjson",
                    "1",
                    "DF813",
                ),
            ):
                try:
                    validate_artifact(self.store, artifact, ref, code)
                except ValueError as exc:
                    raise DatasetStageError(code, "human-edit proof Artifact is invalid") from exc
                if artifact.schema_id != schema or artifact.schema_version != version:
                    raise DatasetStageError(code, "human-edit proof schema is invalid")
            provenance = candidate_input.artifact.provenance
            if (
                provenance.get("original_candidate_artifact_id")
                != original_candidates.artifact.artifact_id
                or provenance.get("original_candidate_artifact_hash")
                != original_candidates.ref.content_hash
                or provenance.get("original_qa_artifact_id") != original_qa.artifact.artifact_id
                or provenance.get("original_qa_artifact_hash") != original_qa.ref.content_hash
                or provenance.get("review_decision_evidence_artifact_id")
                != decisions.artifact.artifact_id
                or provenance.get("review_decision_evidence_artifact_hash")
                != decisions.ref.content_hash
            ):
                raise DatasetStageError("DF813", "human-edit proof bindings do not match")
        elif (
            candidate_input.artifact.provenance.get("original_candidate_artifact_id")
            or candidate_input.artifact.provenance.get("original_qa_artifact_id")
            or candidate_input.artifact.provenance.get("review_decision_evidence_artifact_id")
        ):
            raise DatasetStageError("DF813", "replacement Candidate is missing human-edit proof")
        signature = self.signature(value)
        qa_temp = self.store.put_temp()
        training_temp = self.store.put_temp()
        evidence_spool = tempfile.TemporaryFile(  # noqa: SIM115 - spool spans validation and join
            mode="w+b"
        )
        repair_spool = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115 - spool spans validation and join
        candidate_count = accepted_count = rejected_count = suspicious_count = 0
        try:
            with (
                TemporaryRecordIndex() as evidence_index,
                TemporaryRecordIndex() as repair_index,
                TemporaryExternalIndex() as duplicate_index,
            ):
                with self.store.open(evidence.ref) as evidence_stream:
                    for ordinal in range(evidence.record_count):
                        raw = evidence_stream.readline(MAX_PROFILE_LINE_BYTES + 1)
                        if len(raw) > MAX_PROFILE_LINE_BYTES or not raw.endswith(b"\n"):
                            raise DatasetStageError(
                                "DF806", "source-pair evidence line is invalid"
                            )
                        row = _read_bounded_json_line(io.BytesIO(raw), "DF806")
                        if row is None or not isinstance(row.get("evidence_id"), str):
                            raise DatasetStageError(
                                "DF806", "source-pair evidence identity is invalid"
                            )
                        if row["evidence_id"] != source_pair_evidence_id(row):
                            raise DatasetStageError(
                                "DF806", "source-pair evidence identity does not match"
                            )
                        offset = evidence_spool.tell()
                        evidence_spool.write(raw)
                        if not evidence_index.add(
                            "evidence",
                            row["evidence_id"],
                            "",
                            ordinal,
                            offset,
                            len(raw),
                        ):
                            raise DatasetStageError(
                                "DF806", "source-pair evidence ID is duplicated"
                            )
                if value.source_pair_original_candidates is not None:
                    _index_human_edit_proofs(
                        self.store, value, repair_spool, repair_index
                    )
                with self.store.open(candidate_input.ref) as candidates_stream:
                    for row in _iter_bounded_candidate_rows(candidates_stream):
                        try:
                            candidate = candidate_from_dict(row, schema_version="2")
                        except (TypeError, ValueError, KeyError) as exc:
                            raise DatasetStageError(
                                "DF805", "Candidate V2 row is invalid"
                            ) from exc
                        evidence_id = candidate.lineage.get("source_pair_evidence_id")
                        if not isinstance(evidence_id, str):
                            raise DatasetStageError(
                                "DF806", "Candidate evidence identity is missing"
                            )
                        location = evidence_index.location("evidence", evidence_id)
                        if location is None:
                            raise DatasetStageError(
                                "DF806", "Candidate references unknown evidence"
                            )
                        evidence_row = _evidence_row_at(evidence_spool, location)
                        origin = candidate.lineage["source_pair_target_origin"]
                        if origin == "source_authored":
                            valid_source = _validate_source_pair_evidence(
                                candidate, evidence_row
                            )
                        elif origin == "human_edited":
                            valid_source = _validate_human_edited_candidate(
                                candidate,
                                evidence_row,
                                value,
                                repair_spool,
                                repair_index,
                            )
                        else:
                            valid_source = False
                        if not valid_source:
                            raise DatasetStageError(
                                "DF813" if origin == "human_edited" else "DF806",
                                "Candidate does not match source-pair evidence",
                            )
                        findings = _m11_findings(
                            candidate, duplicate_index, self.config
                        )
                        result = _m11_qa_result(candidate, findings, self.qa_policy_id)
                        write_json_line(qa_temp, qa_dict(result))
                        candidate_count += 1
                        if result.status == "REJECT":
                            rejected_count += 1
                        elif result.status == "SUSPICIOUS":
                            suspicious_count += 1
                        else:
                            accepted = _accepted_source_pair(
                                candidate, result.qa_result_id
                            )
                            write_json_line(training_temp, accepted_dict(accepted))
                            accepted_count += 1
                if candidate_count != candidate_input.candidate_count:
                    raise DatasetStageError(
                        "DF805", "Candidate count does not match rows"
                    )
            qa_temp.close()
            training_temp.close()
            qa_ref = self.store.publish_atomic(
                qa_temp, artifact_id=_physical_artifact_id("m11-qa")
            )
            training_ref = self.store.publish_atomic(
                training_temp, artifact_id=_physical_artifact_id("m11-training-records")
            )
        except Exception:
            evidence_spool.close()
            repair_spool.close()
            for temp in (qa_temp, training_temp):
                try:
                    temp.close()
                except (OSError, ValueError):
                    pass
            raise
        evidence_spool.close()
        repair_spool.close()
        qa_artifact = Artifact(
            qa_ref.artifact_id,
            qa_ref.content_hash,
            self.store.stat(qa_ref).size_bytes,
            "application/x-ndjson",
            "dataforge.qa-result.ndjson",
            "1",
            producer_stage_signature=signature,
            metadata={
                "candidate": candidate_count,
                "accepted": accepted_count,
                "rejected": rejected_count,
                "suspicious": suspicious_count,
                "qa_policy_id": self.qa_policy_id,
            },
            provenance={
                "candidate_artifact_id": candidate_input.artifact.artifact_id,
                "candidate_artifact_hash": candidate_input.ref.content_hash,
                "source_pair_evidence_artifact_id": evidence.artifact.artifact_id,
                "source_pair_evidence_artifact_hash": evidence.ref.content_hash,
                "candidate_count": candidate_count,
                "accepted_count": accepted_count,
                "rejected_count": rejected_count,
                "suspicious_count": suspicious_count,
                "qa_policy_id": self.qa_policy_id,
            },
        )
        training_artifact = Artifact(
            training_ref.artifact_id,
            training_ref.content_hash,
            self.store.stat(training_ref).size_bytes,
            "application/x-ndjson",
            "dataforge.training-record.ndjson",
            "2",
            producer_stage_signature=signature,
            metadata={
                "record_count": accepted_count,
                "training_record_schema_version": "2",
            },
            provenance={
                "candidate_artifact_id": candidate_input.artifact.artifact_id,
                "candidate_artifact_hash": candidate_input.ref.content_hash,
                "qa_result_artifact_id": qa_artifact.artifact_id,
                "qa_result_artifact_hash": qa_artifact.content_hash,
                "source_pair_evidence_artifact_id": evidence.artifact.artifact_id,
                "source_pair_evidence_artifact_hash": evidence.ref.content_hash,
                "candidate_count": candidate_count,
                "accepted_count": accepted_count,
                "rejected_count": rejected_count,
                "suspicious_count": suspicious_count,
                "qa_policy_id": self.qa_policy_id,
            },
        )
        yield QAResultArtifact(
            qa_artifact,
            qa_ref,
            candidate_count,
            accepted_count,
            rejected_count,
            suspicious_count,
        )
        yield TrainingRecordArtifact(
            training_artifact,
            training_ref,
            accepted_count,
            candidate_input.artifact,
            qa_artifact,
        )


class M11DatasetSplitStage(ProcessingStage):
    def __init__(
        self,
        store: ArtifactStore,
        config: DatasetSplitConfig | None = None,
    ) -> None:
        self.store = store
        self.config = config or DatasetSplitConfig()

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="m11_dataset_split",
            stage_class="dataforge.datasets.m11.M11DatasetSplitStage",
            stage_version="1",
            input=IOContract("dataforge.training-record.ndjson", "2"),
            output=IOContract("dataforge.dataset-split.ndjson", "1"),
            resources=ResourceSpec(cpu=0.5, memory_mb=256, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: M11SplitInput) -> str:
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "algorithm": "sha256-first8-mod10000-v1",
                "seed": self.config.seed,
                "group_policy": "m11-semantic-source-group-v1",
                "train_basis_points": self.config.train_basis_points,
                "validation_basis_points": self.config.validation_basis_points,
                "test_basis_points": self.config.test_basis_points,
                "input_artifact_ids": [
                    value.training.artifact.artifact_id,
                    value.qa_results.artifact.artifact_id,
                    value.candidates.artifact.artifact_id,
                    value.evidence.artifact.artifact_id,
                ],
            },
            [
                value.training.ref.content_hash,
                value.qa_results.ref.content_hash,
                value.candidates.ref.content_hash,
                value.evidence.ref.content_hash,
            ],
        )

    stage_signature = signature

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        value = _single_input(inputs, "DF807")
        if not isinstance(value, M11SplitInput):
            raise DatasetStageError("DF807", "M11 split inputs are invalid")
        training = value.training
        try:
            validate_artifact(self.store, training.artifact, training.ref, "DF807")
            validate_artifact(
                self.store, value.qa_results.artifact, value.qa_results.ref, "DF807"
            )
            validate_artifact(
                self.store, value.candidates.artifact, value.candidates.ref, "DF807"
            )
            validate_artifact(
                self.store, value.evidence.artifact, value.evidence.ref, "DF807"
            )
        except ValueError as exc:
            raise DatasetStageError(
                "DF807", "M11 split input integrity check failed"
            ) from exc
        if (
            training.artifact.schema_id != "dataforge.training-record.ndjson"
            or training.artifact.schema_version != "2"
            or training.artifact.provenance.get("qa_result_artifact_id")
            != value.qa_results.artifact.artifact_id
            or training.artifact.provenance.get("candidate_artifact_id")
            != value.candidates.artifact.artifact_id
            or training.artifact.provenance.get("source_pair_evidence_artifact_id")
            != value.evidence.artifact.artifact_id
        ):
            raise DatasetStageError(
                "DF807", "M11 split provenance does not match inputs"
            )
        signature = self.signature(value)
        temp = self.store.put_temp()
        count = 0
        try:
            with self.store.open(training.ref) as stream:
                for row in _iter_bounded_candidate_rows(stream):
                    try:
                        accepted = accepted_from_dict(row, schema_version="2")
                    except (TypeError, ValueError, KeyError) as exc:
                        raise DatasetStageError(
                            "DF807", "M11 training row is invalid"
                        ) from exc
                    bucket = split_bucket(accepted.source_group_id, self.config)
                    split = _split_for_bucket(bucket, self.config)
                    assignment = _make_m11_assignment(
                        accepted.training_record_id,
                        accepted.source_record_id,
                        accepted.source_group_id,
                        split,
                        self.config,
                    )
                    write_json_line(temp, split_dict(assignment))
                    count += 1
            if count != training.record_count:
                raise DatasetStageError(
                    "DF807", "M11 training count does not match rows"
                )
            temp.close()
            ref = self.store.publish_atomic(
                temp, artifact_id=_physical_artifact_id("m11-split")
            )
        except Exception:
            try:
                temp.close()
            except (OSError, ValueError):
                pass
            raise
        artifact = Artifact(
            ref.artifact_id,
            ref.content_hash,
            self.store.stat(ref).size_bytes,
            "application/x-ndjson",
            "dataforge.dataset-split.ndjson",
            "1",
            producer_stage_signature=signature,
            metadata={"record_count": count},
            provenance={
                "accepted_training_artifact_id": training.artifact.artifact_id,
                "accepted_training_artifact_hash": training.ref.content_hash,
                "qa_result_artifact_id": value.qa_results.artifact.artifact_id,
                "qa_result_artifact_hash": value.qa_results.ref.content_hash,
                "candidate_artifact_id": value.candidates.artifact.artifact_id,
                "candidate_artifact_hash": value.candidates.ref.content_hash,
                "source_pair_evidence_artifact_id": value.evidence.artifact.artifact_id,
                "source_pair_evidence_artifact_hash": value.evidence.ref.content_hash,
                "split_algorithm": "sha256-first8-mod10000-v1",
                "split_policy_id": m11_split_policy_id(self.config),
                "seed": self.config.seed,
                "source_group_policy": "m11-semantic-source-group-v1",
                "train_basis_points": self.config.train_basis_points,
                "validation_basis_points": self.config.validation_basis_points,
                "test_basis_points": self.config.test_basis_points,
            },
        )
        yield SplitAssignmentArtifact(artifact, ref, count, training.artifact)


def _make_m11_assignment(
    training_record_id: str,
    source_record_id: str,
    source_group_id: str,
    split: str,
    config: DatasetSplitConfig,
):
    from .models import SplitAssignment

    policy_id = m11_split_policy_id(config)
    return SplitAssignment(
        split_assignment_id=digest_id(
            "split-assignment",
            {
                "schema": "dataforge.split-assignment.v1",
                "training_record_id": training_record_id,
                "source_group_id": source_group_id,
                "split": split,
                "split_policy_id": policy_id,
            },
        ),
        training_record_id=training_record_id,
        source_record_id=source_record_id,
        source_group_id=source_group_id,
        split=split,
        split_policy_id=policy_id,
    )


def m11_split_policy_id(config: DatasetSplitConfig) -> str:
    return digest_id(
        "m11-split-policy",
        {
            "schema": "dataforge.m11-split-policy.v1",
            "algorithm": "sha256-first8-mod10000-v1",
            "seed": config.seed,
            "train_basis_points": config.train_basis_points,
            "validation_basis_points": config.validation_basis_points,
            "test_basis_points": config.test_basis_points,
        },
    )


def _iter_bounded_candidate_rows(stream: Any) -> Iterator[dict[str, Any]]:
    while True:
        row = _read_bounded_json_line(stream, "DF805")
        if row is None:
            return
        yield row


def _m11_findings(
    candidate: TrainingCandidate,
    duplicate_index: TemporaryExternalIndex,
    config: DeterministicQAConfig,
) -> list[Any]:
    findings: list[Any] = []
    input_size = len(candidate.input.encode("utf-8"))
    target_size = (
        len(canonical_bytes(candidate.target)) if candidate.target is not None else 0
    )
    if not candidate.input.strip():
        findings.append(_finding("M7-QA-001", "REJECT", "empty_input"))
    if input_size > config.input_hard_limit_bytes:
        findings.append(_finding("M7-QA-002", "REJECT", "input_over_hard_limit"))
    elif input_size > config.input_soft_limit_bytes:
        findings.append(_finding("M7-QA-003", "SUSPICIOUS", "input_over_soft_limit"))
    if _has_forbidden(candidate.input):
        findings.append(_finding("M7-QA-004", "REJECT", "input_forbidden_control"))
    if _has_other_control(candidate.input):
        findings.append(_finding("M7-QA-005", "SUSPICIOUS", "input_other_control"))
    if candidate.target is None:
        findings.append(_finding("M7-QA-006", "REJECT", "target_missing"))
    if isinstance(candidate.target, str) and not candidate.target.strip():
        findings.append(_finding("M7-QA-007", "REJECT", "target_empty"))
    if target_size > config.target_hard_limit_bytes:
        findings.append(_finding("M7-QA-008", "REJECT", "target_over_hard_limit"))
    elif target_size > config.target_soft_limit_bytes:
        findings.append(_finding("M7-QA-009", "SUSPICIOUS", "target_over_soft_limit"))
    if _has_forbidden(candidate.target):
        findings.append(_finding("M7-QA-010", "REJECT", "target_forbidden_control"))
    if _has_other_control(candidate.target):
        findings.append(_finding("M7-QA-011", "SUSPICIOUS", "target_other_control"))
    if _placeholder(candidate.input) or (
        isinstance(candidate.target, str) and _placeholder(candidate.target)
    ):
        findings.append(_finding("M7-QA-012", "SUSPICIOUS", "error_placeholder"))
    if not duplicate_index.add_seen(_payload_hash(candidate)):
        findings.append(
            _finding("M7-QA-013", "SUSPICIOUS", "duplicate_payload_after_first")
        )
    if not candidate.lineage.get("source_pair_evidence_id"):
        findings.append(_finding("M7-QA-014", "REJECT", "candidate_lineage_invalid"))
    return findings


def _m11_qa_result(candidate: TrainingCandidate, findings: list[Any], policy: str):
    return _qa_result(candidate, findings, policy)


def _m11_ref(artifact: Artifact | None) -> dict[str, str] | None:
    if artifact is None:
        return None
    return {"artifact_id": artifact.artifact_id, "content_hash": artifact.content_hash}


def _m11_export_row(value: Any) -> dict[str, Any]:
    return {
        "schema": "dataforge.m11-training-example.v1",
        "training_record_id": value.training_record_id,
        "input": value.input,
        "output": value.output,
        "source_group_id": value.source_group_id,
        "source_record_id": value.source_record_id,
        "source_pair_evidence_id": value.source_pair_evidence_id,
    }


def _m11_manifest_semantics(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "dataforge.m11-dataset-id.v1",
        "profile_id": value["profile_id"],
        "profile_version": value["profile_version"],
        "policies": value["policies"],
        "split": value["split"],
        "inputs": {
            key: item["content_hash"] if item else None
            for key, item in value["inputs"].items()
        },
        "intermediates": {
            key: item["content_hash"] for key, item in value["intermediates"].items()
        },
        "counts": value["counts"],
        "exports": {
            key: {
                "content_hash": item["content_hash"],
                "record_count": item["record_count"],
            }
            for key, item in value["exports"].items()
        },
    }


def _valid_m11_manifest_shape(value: Mapping[str, Any]) -> bool:
    if value.get("profile_id") not in {"instruction_dataset", "parallel_book_dataset"}:
        return False
    policies = value.get("policies")
    split = value.get("split")
    inputs = value.get("inputs")
    intermediates = value.get("intermediates")
    counts = value.get("counts")
    exports = value.get("exports")
    if (
        not isinstance(policies, dict)
        or set(policies) != {"candidate_policy_id", "qa_policy_id", "split_policy_id", "export_policy_id"}
        or any(not isinstance(item, str) or not item for item in policies.values())
        or not isinstance(split, dict)
        or set(split)
        != {
            "algorithm",
            "seed",
            "source_group_policy",
            "train_basis_points",
            "validation_basis_points",
            "test_basis_points",
        }
        or not isinstance(split.get("algorithm"), str)
        or not isinstance(split.get("seed"), str)
        or not isinstance(split.get("source_group_policy"), str)
        or not isinstance(inputs, dict)
        or set(inputs) != {"source_record_artifact", "target_record_artifact"}
        or not isinstance(intermediates, dict)
        or set(intermediates)
        != {
            "candidate_artifact",
            "source_pair_evidence_artifact",
            "qa_result_artifact",
            "accepted_training_artifact",
            "split_assignment_artifact",
        }
        or not isinstance(counts, dict)
        or set(counts) != {"candidate", "accepted", "rejected", "suspicious", "evidence"}
        or not isinstance(exports, dict)
        or set(exports) != {"train", "validation", "test"}
    ):
        return False
    basis_points = (
        split["train_basis_points"],
        split["validation_basis_points"],
        split["test_basis_points"],
    )
    if any(type(item) is not int or item < 0 for item in basis_points) or sum(basis_points) != 10_000:
        return False
    if any(type(item) is not int or item < 0 for item in counts.values()):
        return False
    if counts["accepted"] + counts["rejected"] + counts["suspicious"] != counts["candidate"]:
        return False
    if counts["evidence"] < counts["candidate"]:
        return False

    def valid_ref(item: Any, *, export: bool = False) -> bool:
        expected = {"artifact_id", "content_hash", "record_count"} if export else {"artifact_id", "content_hash"}
        if not isinstance(item, dict) or set(item) != expected:
            return False
        if not all(isinstance(item.get(key), str) and item[key] for key in ("artifact_id", "content_hash")):
            return False
        return not export or (type(item.get("record_count")) is int and item["record_count"] >= 0)

    source_ref = inputs["source_record_artifact"]
    target_ref = inputs["target_record_artifact"]
    if not valid_ref(source_ref) or (target_ref is not None and not valid_ref(target_ref)):
        return False
    if any(not valid_ref(item) for item in intermediates.values()):
        return False
    return not any(not valid_ref(item, export=True) for item in exports.values()) and sum(
        item["record_count"] for item in exports.values()
    ) == counts["accepted"]


class M11DatasetExportStage(ProcessingStage):
    def __init__(self, store: ArtifactStore) -> None:
        self.store = store

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="m11_dataset_export",
            stage_class="dataforge.datasets.m11.M11DatasetExportStage",
            stage_version="1",
            input=IOContract("dataforge.training-record.ndjson", "2"),
            output=IOContract("dataforge.m11-training-example.ndjson", "1"),
            resources=ResourceSpec(cpu=1, memory_mb=512, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: M11ExportInput) -> str:
        return stage_signature(
            self.spec.stage_class,
            self.spec.stage_version,
            {
                "export_schema": "dataforge.m11-training-example.jsonl@1",
                "input_artifact_ids": [
                    value.training.artifact.artifact_id,
                    value.split.artifact.artifact_id,
                    value.qa_results.artifact.artifact_id,
                    value.candidates.artifact.artifact_id,
                    value.evidence.artifact.artifact_id,
                ],
            },
            [
                value.training.ref.content_hash,
                value.split.ref.content_hash,
                value.qa_results.ref.content_hash,
                value.candidates.ref.content_hash,
                value.evidence.ref.content_hash,
            ],
        )

    stage_signature = signature

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        value = _single_input(inputs, "DF808")
        if not isinstance(value, M11ExportInput):
            raise DatasetStageError("DF808", "M11 export inputs are invalid")
        pairs = (
            (value.training.artifact, value.training.ref),
            (value.split.artifact, value.split.ref),
            (value.qa_results.artifact, value.qa_results.ref),
            (value.candidates.artifact, value.candidates.ref),
            (value.evidence.artifact, value.evidence.ref),
        )
        try:
            for artifact, ref in pairs:
                validate_artifact(self.store, artifact, ref, "DF808")
        except ValueError as exc:
            raise DatasetStageError(
                "DF808", "M11 export input integrity check failed"
            ) from exc
        if (
            value.training.artifact.schema_version != "2"
            or value.split.artifact.schema_id != "dataforge.dataset-split.ndjson"
            or value.split.artifact.schema_version != "1"
            or value.qa_results.artifact.provenance.get("candidate_artifact_id")
            != value.candidates.artifact.artifact_id
            or value.qa_results.artifact.provenance.get(
                "source_pair_evidence_artifact_id"
            )
            != value.evidence.artifact.artifact_id
        ):
            raise DatasetStageError("DF808", "M11 export artifact lineage is invalid")
        signature = self.signature(value)
        temps = {
            split: self.store.put_temp() for split in ("train", "validation", "test")
        }
        counts = {split: 0 for split in temps}
        training_count = 0
        try:
            with (
                self.store.open(value.training.ref) as training_stream,
                self.store.open(value.split.ref) as split_stream,
            ):
                while True:
                    training_row = _read_bounded_json_line(training_stream, "DF808")
                    split_row = _read_bounded_json_line(split_stream, "DF808")
                    if training_row is None or split_row is None:
                        if training_row is not None or split_row is not None:
                            raise DatasetStageError(
                                "DF808", "training and split row counts differ"
                            )
                        break
                    try:
                        training = accepted_from_dict(training_row, schema_version="2")
                        assignment = split_from_dict(split_row)
                    except (TypeError, ValueError, KeyError) as exc:
                        raise DatasetStageError(
                            "DF808", "M11 export row is invalid"
                        ) from exc
                    if (
                        training.training_record_id != assignment.training_record_id
                        or training.source_record_id != assignment.source_record_id
                        or training.source_group_id != assignment.source_group_id
                    ):
                        raise DatasetStageError(
                            "DF808", "M11 training/split identity differs"
                        )
                    write_json_line(temps[assignment.split], _m11_export_row(training))
                    counts[assignment.split] += 1
                    training_count += 1
            if training_count != value.training.record_count:
                raise DatasetStageError(
                    "DF808", "M11 training metadata count is invalid"
                )
            for temp in temps.values():
                temp.close()
            refs = {
                split: self.store.publish_atomic(
                    temp, artifact_id=_physical_artifact_id(f"m11-export-{split}")
                )
                for split, temp in temps.items()
            }
        except Exception:
            for temp in temps.values():
                try:
                    temp.close()
                except (OSError, ValueError):
                    pass
            raise
        profile_id = str(value.candidates.artifact.metadata.get("profile_id", ""))
        export_policy = digest_id(
            "m11-export-policy",
            {
                "schema": "dataforge.m11-export-policy.v1",
                "row_schema": "dataforge.m11-training-example.jsonl@1",
                "fields": [
                    "training_record_id",
                    "input",
                    "output",
                    "source_group_id",
                    "source_record_id",
                    "source_pair_evidence_id",
                ],
                "ordering": "accepted-record-order-within-split",
            },
        )
        policies = {
            "candidate_policy_id": str(
                value.candidates.artifact.provenance["candidate_policy_id"]
            ),
            "qa_policy_id": str(value.qa_results.artifact.metadata["qa_policy_id"]),
            "split_policy_id": str(
                value.split.artifact.provenance.get("split_policy_id", "")
            ),
            "export_policy_id": export_policy,
        }
        export_artifacts: dict[str, Artifact] = {}
        manifest_exports: dict[str, dict[str, Any]] = {}
        for split, ref in refs.items():
            artifact = Artifact(
                ref.artifact_id,
                ref.content_hash,
                self.store.stat(ref).size_bytes,
                "application/x-ndjson",
                "dataforge.m11-training-example.ndjson",
                "1",
                producer_stage_signature=signature,
                metadata={"record_count": counts[split], "split": split},
                provenance={
                    "accepted_training_artifact_id": value.training.artifact.artifact_id,
                    "accepted_training_artifact_hash": value.training.ref.content_hash,
                    "split_assignment_artifact_id": value.split.artifact.artifact_id,
                    "split_assignment_artifact_hash": value.split.ref.content_hash,
                },
            )
            export_artifacts[split] = artifact
            manifest_exports[split] = {
                "artifact_id": artifact.artifact_id,
                "content_hash": artifact.content_hash,
                "record_count": counts[split],
            }
        split_provenance = value.split.artifact.provenance
        manifest: dict[str, Any] = {
            "schema_id": "dataforge.m11-dataset-manifest.json",
            "schema_version": "1",
            "dataset_id": "",
            "profile_id": profile_id,
            "profile_version": "1",
            "policies": policies,
            "split": {
                "algorithm": "sha256-first8-mod10000-v1",
                "seed": str(split_provenance["seed"]),
                "source_group_policy": str(split_provenance["source_group_policy"]),
                "train_basis_points": int(split_provenance["train_basis_points"]),
                "validation_basis_points": int(
                    split_provenance["validation_basis_points"]
                ),
                "test_basis_points": int(split_provenance["test_basis_points"]),
            },
            "inputs": {
                "source_record_artifact": _m11_ref(value.source_record_artifact),
                "target_record_artifact": _m11_ref(value.target_record_artifact),
            },
            "intermediates": {
                "candidate_artifact": _m11_ref(value.candidates.artifact),
                "source_pair_evidence_artifact": _m11_ref(value.evidence.artifact),
                "qa_result_artifact": _m11_ref(value.qa_results.artifact),
                "accepted_training_artifact": _m11_ref(value.training.artifact),
                "split_assignment_artifact": _m11_ref(value.split.artifact),
            },
            "counts": {
                "candidate": int(value.qa_results.candidate_count),
                "accepted": int(value.training.record_count),
                "rejected": int(value.qa_results.rejected_count),
                "suspicious": int(value.qa_results.suspicious_count),
                "evidence": int(value.evidence.record_count),
            },
            "exports": manifest_exports,
        }
        dataset_id = digest_id("dataset", _m11_manifest_semantics(manifest))
        manifest["dataset_id"] = dataset_id
        if not verify_m11_dataset_manifest(self.store, manifest).ok:
            raise DatasetStageError("DF809", "M11 manifest deep verification failed")
        manifest_temp = self.store.put_temp()
        try:
            manifest_temp.write(canonical_bytes(manifest) + b"\n")
            manifest_temp.close()
            manifest_ref = self.store.publish_atomic(
                manifest_temp, artifact_id=_physical_artifact_id("m11-manifest")
            )
        except Exception:
            try:
                manifest_temp.close()
            except (OSError, ValueError):
                pass
            raise
        manifest_artifact = Artifact(
            manifest_ref.artifact_id,
            manifest_ref.content_hash,
            self.store.stat(manifest_ref).size_bytes,
            "application/json",
            "dataforge.m11-dataset-manifest.json",
            "1",
            producer_stage_signature=signature,
            metadata={"dataset_id": dataset_id, "accepted_count": training_count},
            provenance={
                "profile_id": profile_id,
                "candidate_artifact_id": value.candidates.artifact.artifact_id,
                "qa_result_artifact_id": value.qa_results.artifact.artifact_id,
                "accepted_training_artifact_id": value.training.artifact.artifact_id,
                "split_assignment_artifact_id": value.split.artifact.artifact_id,
            },
        )
        for split in ("train", "validation", "test"):
            yield M11DatasetExportArtifact(
                export_artifacts[split], refs[split], split, counts[split]
            )
        yield M11DatasetManifestArtifact(
            manifest_artifact, manifest_ref, dataset_id, manifest["counts"]
        )


def _verify_m11_record_chain(store: ArtifactStore, refs: Mapping[str, ArtifactRef], manifest: Mapping[str, Any]) -> None:
    """Join evidence, candidates, QA and accepted rows without retaining payloads in RAM."""
    from .wire import qa_from_dict

    counts = {key: 0 for key in manifest["counts"]}
    qa_count = 0
    with tempfile.TemporaryFile(mode="w+b") as spool, TemporaryRecordIndex() as index:
        for side, key in (
            ("evidence", "source_pair_evidence_artifact"),
            ("candidate", "candidate_artifact"),
            ("qa", "qa_result_artifact"),
        ):
            with store.open(refs[f"intermediates.{key}"]) as stream:
                for ordinal, (raw, row) in enumerate(_iter_m11_artifact_rows(stream, "DF809")):
                    if side == "evidence":
                        if (
                            set(row) != {"schema", "profile_id", "profile_version", "group_id", "mapping_status", "source_records", "target_records", "input_projection", "target_projection", "segmentation_policy", "alignment_policy", "origin", "generation_evidence_id", "evidence_id"}
                            or row["schema"] != "dataforge.source-pair-evidence.v1"
                            or row["profile_id"] != manifest["profile_id"]
                            or row["profile_version"] != "1"
                            or not isinstance(row["group_id"], str) or not row["group_id"]
                            or row["mapping_status"] not in ("matched", "missing_side", "unsupported_cardinality")
                            or row["origin"] != "source_authored"
                            or row["generation_evidence_id"] is not None
                            or row["evidence_id"] != source_pair_evidence_id(row)
                            or any(not isinstance(row[field], dict) for field in ("input_projection", "target_projection", "segmentation_policy", "alignment_policy"))
                        ):
                            raise ValueError("invalid source-pair evidence schema")
                        for field, binding in (
                            ("source_records", manifest["inputs"]["source_record_artifact"]),
                            ("target_records", manifest["inputs"]["target_record_artifact"] or manifest["inputs"]["source_record_artifact"]),
                        ):
                            records = row[field]
                            if not isinstance(records, list) or len(records) > MAX_PAIR_SIDE_RECORDS:
                                raise ValueError("invalid evidence record references")
                            for record in records:
                                if (
                                    not isinstance(record, dict)
                                    or set(record) != {"ordinal", "source_asset_id", "record_id", "record_content_sha256", "record_artifact_id", "record_artifact_hash"}
                                    or type(record["ordinal"]) is not int or record["ordinal"] < 0
                                    or any(not isinstance(record[k], str) or not record[k] for k in record if k != "ordinal")
                                    or record["record_artifact_id"] != binding["artifact_id"]
                                    or record["record_artifact_hash"] != binding["content_hash"]
                                ):
                                    raise ValueError("invalid evidence artifact binding")
                        key_id = row["evidence_id"]
                        counts["evidence"] += 1
                    elif side == "candidate":
                        candidate = candidate_from_dict(row, schema_version="2")
                        evidence = _spooled_json_row(spool, index, "evidence", candidate.lineage["source_pair_evidence_id"])
                        if evidence is None or evidence["group_id"] != candidate.source_group_id:
                            raise ValueError("unknown candidate evidence")
                        sources = evidence["source_records"]
                        if not sources or any(
                            sources[0][field] != expected
                            for field, expected in (
                                ("record_id", candidate.source_record_id),
                                ("source_asset_id", candidate.source_asset_id),
                                ("record_artifact_id", candidate.lineage["record_artifact_id"]),
                                ("record_artifact_hash", candidate.lineage["record_artifact_hash"]),
                            )
                        ):
                            raise ValueError("candidate source does not match evidence")
                        if candidate.lineage["source_pair_target_origin"] == "source_authored" and not _validate_source_pair_evidence(candidate, evidence):
                            raise ValueError("candidate differs from its evidence")
                        key_id = candidate.candidate_id
                        counts["candidate"] += 1
                    else:
                        qa = qa_from_dict(row)
                        candidate_row = _spooled_json_row(spool, index, "candidate", qa.candidate_id)
                        if candidate_row is None or any(
                            not isinstance(item, dict)
                            or set(item) != {"validator_id", "severity", "detail_code"}
                            or item["severity"] not in ("REJECT", "SUSPICIOUS")
                            for item in row["findings"]
                        ):
                            raise ValueError("invalid QA candidate or findings")
                        candidate = candidate_from_dict(candidate_row, schema_version="2")
                        expected = _m11_qa_result(candidate, list(qa.findings), manifest["policies"]["qa_policy_id"])
                        if row != qa_dict(expected):
                            raise ValueError("QA schema or identity differs")
                        counts[{"ACCEPT": "accepted", "REJECT": "rejected", "SUSPICIOUS": "suspicious"}[qa.status]] += 1
                        qa_count += 1
                        key_id = qa.candidate_id
                    spool.seek(0, io.SEEK_END)
                    offset = spool.tell()
                    spool.write(raw)
                    if not index.add(side, key_id, "", ordinal, offset, len(raw)):
                        raise ValueError("duplicate intermediate record")
        if counts != manifest["counts"] or qa_count != counts["candidate"]:
            raise ValueError("intermediate artifact counts differ")
        accepted_count = 0
        with store.open(refs["intermediates.accepted_training_artifact"]) as stream:
            for _, row in _iter_m11_artifact_rows(stream, "DF809"):
                accepted = accepted_from_dict(row, schema_version="2")
                candidate_row = _spooled_json_row(spool, index, "candidate", accepted.candidate_id)
                qa_row = _spooled_json_row(spool, index, "qa", accepted.candidate_id)
                if candidate_row is None or qa_row is None or qa_row["status"] != "ACCEPT":
                    raise ValueError("accepted record has no accepted QA")
                candidate = candidate_from_dict(candidate_row, schema_version="2")
                if accepted != _accepted_source_pair(candidate, qa_row["qa_result_id"]):
                    raise ValueError("accepted record differs from candidate or QA")
                if not index.add("accepted", accepted.candidate_id, "", accepted_count, 0, 0):
                    raise ValueError("duplicate accepted candidate")
                accepted_count += 1
        if accepted_count != counts["accepted"]:
            raise ValueError("accepted artifact count differs")


def verify_m11_dataset_manifest(store: ArtifactStore, manifest: Any):
    from .verify import VerificationResult

    findings: list[str] = []
    if isinstance(manifest, M11DatasetManifestArtifact):
        artifact, ref = manifest.artifact, manifest.ref
        try:
            validate_artifact(store, artifact, ref, "DF809")
            with store.open(ref) as stream:
                value = json.loads(stream.read(1024 * 1024 + 1).decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return VerificationResult(False, ("DF809",))
        if len(canonical_bytes(value)) > 1024 * 1024:
            return VerificationResult(False, ("DF809",))
    elif isinstance(manifest, Mapping):
        value = dict(manifest)
    else:
        return VerificationResult(False, ("DF809",))
    required = {
        "schema_id",
        "schema_version",
        "dataset_id",
        "profile_id",
        "profile_version",
        "policies",
        "split",
        "inputs",
        "intermediates",
        "counts",
        "exports",
    }
    if set(value) != required or (
        value.get("schema_id") != "dataforge.m11-dataset-manifest.json"
        or value.get("schema_version") != "1"
        or value.get("profile_version") != "1"
    ):
        return VerificationResult(False, ("DF809",))
    if not _valid_m11_manifest_shape(value):
        return VerificationResult(False, ("DF809",))
    try:
        expected_dataset_id = digest_id("dataset", _m11_manifest_semantics(value))
    except (KeyError, TypeError, ValueError):
        return VerificationResult(False, ("DF809",))
    if value.get("dataset_id") != expected_dataset_id:
        findings.append("DF809")
    refs: dict[str, ArtifactRef] = {}
    try:
        for section in ("inputs", "intermediates", "exports"):
            if not isinstance(value[section], dict):
                raise TypeError("manifest section is not an object")
            for key, row in value[section].items():
                if row is None:
                    continue
                if not isinstance(row, dict) or set(row) not in (
                    {"artifact_id", "content_hash"},
                    {"artifact_id", "content_hash", "record_count"},
                ):
                    raise ValueError
                ref = ArtifactRef(row["artifact_id"], row["content_hash"])
                if not store.exists(ref) or store.hash(ref) != ref.content_hash:
                    findings.append("DF810")
                refs[f"{section}.{key}"] = ref
    except (OSError, TypeError, ValueError, KeyError):
        return VerificationResult(False, tuple(dict.fromkeys(findings + ["DF809"])))
    training_ref = refs.get("intermediates.accepted_training_artifact")
    split_ref = refs.get("intermediates.split_assignment_artifact")
    if training_ref is None or split_ref is None:
        return VerificationResult(False, tuple(dict.fromkeys(findings + ["DF809"])))
    try:
        split_config = DatasetSplitConfig(
            train_basis_points=value["split"]["train_basis_points"],
            validation_basis_points=value["split"]["validation_basis_points"],
            test_basis_points=value["split"]["test_basis_points"],
            seed=value["split"]["seed"],
        )
        if (
            value["split"]["algorithm"] != "sha256-first8-mod10000-v1"
            or value["split"]["source_group_policy"] != "m11-semantic-source-group-v1"
            or value["policies"]["split_policy_id"] != m11_split_policy_id(split_config)
        ):
            raise ValueError("unsupported split policy")
        _verify_m11_record_chain(store, refs, value)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, DatasetStageError):
        return VerificationResult(False, tuple(dict.fromkeys(findings + ["DF809"])))
    export_streams: dict[str, Any] = {}
    export_counts = {split: 0 for split in ("train", "validation", "test")}
    try:
        for split in export_counts:
            ref = refs.get(f"exports.{split}")
            if ref is None:
                raise ValueError
            export_streams[split] = store.open(ref)
        with (
            store.open(training_ref) as training_stream,
            store.open(split_ref) as split_stream,
        ):
            while True:
                training_raw = training_stream.readline(MAX_PROFILE_LINE_BYTES + 1)
                split_raw = split_stream.readline(MAX_PROFILE_LINE_BYTES + 1)
                if training_raw == b"" or split_raw == b"":
                    if training_raw != split_raw:
                        findings.append("DF812")
                    break
                training_row = _read_bounded_json_line(
                    io.BytesIO(training_raw), "DF809"
                )
                split_row = _read_bounded_json_line(io.BytesIO(split_raw), "DF809")
                accepted = accepted_from_dict(training_row or {}, schema_version="2")
                assignment = split_from_dict(split_row or {})
                expected_split = _split_for_bucket(split_bucket(accepted.source_group_id, split_config), split_config)
                expected_assignment = _make_m11_assignment(
                    accepted.training_record_id, accepted.source_record_id,
                    accepted.source_group_id, expected_split, split_config,
                )
                if assignment != expected_assignment:
                    findings.append("DF812")
                if (
                    accepted.training_record_id != assignment.training_record_id
                    or accepted.source_record_id != assignment.source_record_id
                    or accepted.source_group_id != assignment.source_group_id
                ):
                    findings.append("DF812")
                    continue
                export_row = canonical_bytes(_m11_export_row(accepted)) + b"\n"
                actual = export_streams[assignment.split].readline(
                    MAX_PROFILE_LINE_BYTES + 1
                )
                if actual != export_row:
                    findings.append("DF812")
                export_counts[assignment.split] += 1
        for split, stream in export_streams.items():
            if stream.readline(1):
                findings.append("DF812")
        for stream in export_streams.values():
            stream.close()
    except (OSError, ValueError, TypeError, KeyError, DatasetStageError):
        for stream in export_streams.values():
            stream.close()
        findings.append("DF812")
    for split, count in export_counts.items():
        expected = value.get("exports", {}).get(split, {}).get("record_count")
        if count != expected:
            findings.append("DF812")
    return VerificationResult(
        not findings,
        tuple(dict.fromkeys(findings)),
        {"dataset_id": value["dataset_id"]},
    )
