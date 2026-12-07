from __future__ import annotations

import hashlib
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.datasets.common import (
    canonical_bytes,
    close_temp,
    digest_id,
    iter_jsonl,
    stage_signature,
    validate_artifact,
)
from dataforge_workbench.datasets.models import DatasetStageError
from dataforge_workbench.datasets.wire import candidate_dict, candidate_from_dict, qa_from_dict
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext
from dataforge_workbench.state._transient_sqlite import transient_sqlite

from .models import (
    ReplacementCandidateArtifact,
    ReplacementCandidateConfig,
    ReplacementCandidateInput,
)
from .wire import evidence_from_dict, qa_identity


def repair_policy_id(config: ReplacementCandidateConfig | None = None) -> str:
    config = config or ReplacementCandidateConfig()
    return digest_id("repair-policy", {"schema": "dataforge.review-repair-policy.v1", "repair_policy": config.repair_policy, "editable_fields": ["input", "target"], "decision_action": "EDIT", "candidate_schema": "dataforge.training-candidate.ndjson@1", "qa_reentry": "dataforge.datasets.DeterministicQAStage@1"})


class ReplacementCandidateStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: ReplacementCandidateConfig | None = None) -> None:
        self.store = store
        self.config = config or ReplacementCandidateConfig()
        if self.config.repair_policy != "manual-candidate-edit-v1":
            raise ValueError("unsupported repair policy")
        self.repair_policy_id = repair_policy_id(self.config)

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="replacement_candidate",
            stage_class="dataforge.reviews.ReplacementCandidateStage",
            stage_version="1",
            input=IOContract("dataforge.replacement_candidate_input", "1"),
            output=IOContract("dataforge.training_candidate_artifact", "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=512, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: ReplacementCandidateInput) -> str:
        return stage_signature(self.spec.stage_class, self.spec.stage_version, {"repair_policy_id": self.repair_policy_id, "candidate_schema": f"dataforge.training-candidate.ndjson@{value.candidates.artifact.schema_version}"}, [value.candidates.ref.content_hash, value.qa_results.ref.content_hash, value.decisions.ref.content_hash])

    stage_signature = signature

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, ReplacementCandidateInput):
            raise DatasetStageError("DF445", "replacement input is invalid")
        for wrapped, schema, versions in (
            (item.candidates, "dataforge.training-candidate.ndjson", {"1", "2"}),
            (item.qa_results, "dataforge.qa-result.ndjson", {"1"}),
            (item.decisions, "dataforge.review-decision-evidence.ndjson", {"1"}),
        ):
            try:
                validate_artifact(self.store, wrapped.artifact, wrapped.ref, "DF445")
            except ValueError as exc:
                raise DatasetStageError("DF445", "replacement Artifact is invalid") from exc
            if wrapped.artifact.schema_id != schema or wrapped.artifact.schema_version not in versions:
                raise DatasetStageError("DF445", "replacement schema is invalid")
        version = item.candidates.artifact.schema_version
        if (
            (version == "1" and item.candidates.mode not in {"source_only", "teacher_pair"})
            or (version == "2" and item.candidates.mode != "source_pair")
        ):
            raise DatasetStageError("DF445", "replacement candidate mode is invalid")

    def process(self, inputs: Iterable[Any], ctx: StageContext) -> Iterator[Any]:
        del ctx
        iterator = iter(inputs)
        value = next(iterator, None)
        if value is None or next(iterator, None) is not None:
            raise DatasetStageError("DF445", "replacement input cardinality is invalid")
        self.validate_input(value, StageContext())
        temp = self.store.put_temp()
        candidate_version = value.candidates.artifact.schema_version
        candidate_parser = _candidate_parser(candidate_version)
        emitted = 0
        try:
            with (
                tempfile.TemporaryFile() as decision_spool,
                tempfile.TemporaryFile() as qa_spool,
                tempfile.TemporaryFile() as candidate_spool,
                transient_sqlite() as index,
            ):
                index.execute("CREATE TABLE edits(ordinal INTEGER PRIMARY KEY, candidate_id TEXT UNIQUE NOT NULL, offset INTEGER NOT NULL, length INTEGER NOT NULL)")
                index.execute("CREATE TABLE qa(candidate_id TEXT PRIMARY KEY, offset INTEGER NOT NULL, length INTEGER NOT NULL)")
                index.execute("CREATE TABLE candidates(candidate_id TEXT PRIMARY KEY, offset INTEGER NOT NULL, length INTEGER NOT NULL)")
                _index_edits(self.store, value.decisions.ref, decision_spool, index)
                _index_rows(self.store, value.qa_results.ref, qa_spool, index, "qa", _parse_qa)
                _index_rows(self.store, value.candidates.ref, candidate_spool, index, "candidates", candidate_parser)
                lineage = _LineageHasher()
                for ordinal, candidate_id, decision_offset, decision_length in index.execute("SELECT ordinal,candidate_id,offset,length FROM edits ORDER BY ordinal"):
                    evidence = _read_spooled(decision_spool, decision_offset, decision_length, evidence_from_dict)
                    candidate_location = index.execute("SELECT offset,length FROM candidates WHERE candidate_id=?", (candidate_id,)).fetchone()
                    qa_location = index.execute("SELECT offset,length FROM qa WHERE candidate_id=?", (candidate_id,)).fetchone()
                    if candidate_location is None or qa_location is None:
                        raise DatasetStageError("DF446", "replacement lineage is invalid")
                    candidate = _read_spooled(candidate_spool, candidate_location[0], candidate_location[1], candidate_parser)
                    qa = _read_spooled(qa_spool, qa_location[0], qa_location[1], _parse_qa)
                    if qa.qa_result_id != evidence.qa_result_id:
                        raise DatasetStageError("DF446", "replacement lineage is invalid")
                    row = candidate_dict(candidate)
                    row["input"] = evidence.edit_value["input"]
                    row["target"] = evidence.edit_value["target"]
                    if candidate_version == "1":
                        identity = {
                            "schema": "dataforge.training-candidate.v1",
                            "mode": row["mode"],
                            "source_record_id": row["source_record_id"],
                            "source_asset_id": row["source_asset_id"],
                            "source_group_id": row["source_group_id"],
                            "input": row["input"],
                            "target": row["target"],
                            "teacher_request_id": row["teacher_request_id"],
                        }
                    else:
                        row["lineage"]["source_pair_target_origin"] = "human_edited"
                        row["lineage"]["source_pair_edit_decision_id"] = evidence.decision_id
                        identity = {
                            "schema": "dataforge.training-candidate.v2",
                            "mode": row["mode"],
                            "source_record_id": row["source_record_id"],
                            "source_asset_id": row["source_asset_id"],
                            "source_group_id": row["source_group_id"],
                            "input": row["input"],
                            "target": row["target"],
                            "teacher_request_id": row["teacher_request_id"],
                            "source_pair_evidence_id": row["lineage"]["source_pair_evidence_id"],
                            "source_pair_target_origin": "human_edited",
                            "source_pair_edit_decision_id": evidence.decision_id,
                        }
                    row["candidate_id"] = digest_id("training-candidate", identity)
                    try:
                        replacement = candidate_parser(row)
                    except (TypeError, ValueError, KeyError) as exc:
                        raise DatasetStageError("DF445", "replacement candidate is invalid") from exc
                    if replacement.candidate_id == candidate.candidate_id:
                        raise DatasetStageError("DF445", "replacement does not change candidate identity")
                    temp.write(canonical_bytes(candidate_dict(replacement)) + b"\n")
                    lineage.add({"original_candidate_id": candidate.candidate_id, "original_qa_result_id": qa.qa_result_id, "review_id": evidence.review_id, "decision_id": evidence.decision_id, "replacement_candidate_id": replacement.candidate_id, "repair_policy_id": self.repair_policy_id})
                    emitted += 1
                lineage_hash = lineage.hexdigest()
            temp.close()
            signature = self.signature(value)
            artifact_id = f"training-candidate-replacement-artifact:{uuid.uuid4().hex}"
            ref = self.store.publish_atomic(temp, artifact_id=artifact_id)
            artifact = Artifact(
                ref.artifact_id, ref.content_hash, self.store.stat(ref).size_bytes,
                "application/x-ndjson", "dataforge.training-candidate.ndjson", candidate_version,
                signature,
                metadata=dict(value.candidates.artifact.metadata) | {"candidate_count": emitted, "mode": value.candidates.mode},
                provenance=dict(value.candidates.artifact.provenance) | {"original_candidate_artifact_id": value.candidates.artifact.artifact_id, "original_candidate_artifact_hash": value.candidates.ref.content_hash, "original_qa_artifact_id": value.qa_results.artifact.artifact_id, "original_qa_artifact_hash": value.qa_results.ref.content_hash, "review_decision_evidence_artifact_id": value.decisions.artifact.artifact_id, "review_decision_evidence_artifact_hash": value.decisions.ref.content_hash, "repair_policy_id": self.repair_policy_id, "replacement_lineage_hash": lineage_hash},
            )
        except DatasetStageError:
            close_temp(temp)
            raise
        except Exception as exc:
            close_temp(temp)
            raise DatasetStageError("DF449", "replacement stage failed") from exc
        yield ReplacementCandidateArtifact(artifact, ref, emitted, value.candidates.artifact, value.qa_results.artifact, value.decisions.artifact)

    def _rows(self, ref):
        with self.store.open(ref) as stream:
            yield from iter_jsonl(stream)

    def _candidates(self, value):
        parser = _candidate_parser(value.artifact.schema_version)
        for row in self._rows(value.ref):
            yield parser(row)

    def _qa(self, value):
        for row in self._rows(value.ref):
            result = qa_from_dict(row)
            if result.qa_result_id != qa_identity(result):
                raise DatasetStageError("DF446", "QA identity is invalid")
            yield result


def _read_spooled(spool: Any, offset: int, length: int, parser: Any) -> Any:
    spool.seek(offset)
    raw = spool.read(length)
    try:
        value = next(iter_jsonl((raw,)))
        return parser(value)
    except (StopIteration, TypeError, ValueError, KeyError) as exc:
        raise DatasetStageError("DF446", "spooled review row is invalid") from exc


def _index_edits(store: ArtifactStore, ref: Any, spool: Any, index: Any) -> None:
    with store.open(ref) as stream:
        for ordinal, raw in enumerate(stream):
            offset = spool.tell()
            evidence = _read_wire(raw, evidence_from_dict)
            spool.write(raw)
            if evidence.action.value != "EDIT":
                continue
            try:
                index.execute(
                    "INSERT INTO edits(ordinal,candidate_id,offset,length) VALUES(?,?,?,?)",
                    (ordinal, evidence.candidate_id, offset, len(raw)),
                )
            except Exception as exc:
                raise DatasetStageError("DF445", "duplicate replacement decision") from exc


def _index_rows(store: ArtifactStore, ref: Any, spool: Any, index: Any, table: str, parser: Any) -> None:
    with store.open(ref) as stream:
        for raw in stream:
            offset = spool.tell()
            value = _read_wire(raw, parser)
            spool.write(raw)
            try:
                index.execute(
                    f"INSERT INTO {table}(candidate_id,offset,length) VALUES(?,?,?)",
                    (value.candidate_id, offset, len(raw)),
                )
            except Exception as exc:
                code = "DF446" if table == "qa" else "DF445"
                raise DatasetStageError(code, "duplicate Artifact identity") from exc


def _read_wire(raw: bytes, parser: Any) -> Any:
    try:
        value = next(iter_jsonl((raw,)))
        return parser(value)
    except (StopIteration, TypeError, ValueError, KeyError) as exc:
        raise DatasetStageError("DF445", "review Artifact row is invalid") from exc


def _parse_qa(value: dict[str, Any]) -> Any:
    result = qa_from_dict(value)
    if result.qa_result_id != qa_identity(result):
        raise DatasetStageError("DF446", "QA identity is invalid")
    return result


def _candidate_parser(schema_version: str):
    if schema_version not in {"1", "2"}:
        raise DatasetStageError("DF445", "candidate schema version is invalid")
    return lambda row: candidate_from_dict(row, schema_version=schema_version)


class _LineageHasher:
    def __init__(self) -> None:
        self.digest = hashlib.sha256()
        self.digest.update(b"[")
        self.first = True

    def add(self, value: dict[str, str]) -> None:
        if not self.first:
            self.digest.update(b",")
        self.first = False
        self.digest.update(canonical_bytes(value))

    def hexdigest(self) -> str:
        self.digest.update(b"]")
        return f"replacement-lineage:sha256:{self.digest.hexdigest()}"


def replacement_lineage_hash(entries: Iterable[dict[str, str]]) -> str:
    hasher = _LineageHasher()
    for entry in entries:
        hasher.add(entry)
    return hasher.hexdigest()
