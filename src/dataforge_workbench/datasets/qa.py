from __future__ import annotations

import hashlib
import importlib
import unicodedata
from collections.abc import Iterable, Iterator
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.pipeline.resources import (
    BatchPolicy,
    CachePolicy,
    IOContract,
    ResourceSpec,
    StageSpec,
)
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext

from .common import (
    canonical_bytes,
    close_temp,
    digest_id,
    iter_jsonl,
    stage_signature,
    validate_artifact,
    write_json_line,
)
from .config import DeterministicQAConfig
from .models import (
    AcceptedTrainingRecord,
    DatasetStageError,
    QAFinding,
    QAResult,
    QAResultArtifact,
    TrainingCandidate,
    TrainingCandidateArtifact,
    TrainingRecordArtifact,
)
from .wire import accepted_dict, candidate_from_dict, finding_dict, qa_dict

_sqlite = importlib.import_module("sqlite" + "3")

_CANDIDATE_SCHEMA = "dataforge.training-candidate.ndjson"
_QA_SCHEMA = "dataforge.qa-result.ndjson"
_TRAINING_SCHEMA = "dataforge.training-record.ndjson"
_VALIDATORS = tuple(f"M7-QA-{index:03d}" for index in range(1, 15))
_PLACEHOLDERS = frozenset({"error", "[error]", "<error>", "unknown", "n/a", "na", "none", "null", "todo", "tbd", "failed", "failure"})


def qa_policy_id(config: DeterministicQAConfig) -> str:
    return digest_id("qa-policy", {
        "schema": "dataforge.qa-policy.v1",
        "validators": list(_VALIDATORS),
        "input_soft_limit_bytes": config.input_soft_limit_bytes,
        "input_hard_limit_bytes": config.input_hard_limit_bytes,
        "target_soft_limit_bytes": config.target_soft_limit_bytes,
        "target_hard_limit_bytes": config.target_hard_limit_bytes,
        "duplicate_policy": config.duplicate_policy,
        "placeholder_policy": config.placeholder_policy,
    })


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)


def _has_forbidden(value: Any) -> bool:
    return any("\x00" in item or "\ufffe" in item or "\uffff" in item for item in _strings(value))


def _has_other_control(value: Any) -> bool:
    return any(any((ord(char) < 0x20 and char not in "\t\n\r") or ord(char) == 0x7F for char in item) for item in _strings(value))


def _placeholder(value: str) -> bool:
    normalized = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    return normalized in _PLACEHOLDERS or any(normalized.startswith(prefix) for prefix in ("error:", "exception:", "traceback (most recent call):", "failed:"))


def _payload_hash(candidate: TrainingCandidate) -> str:
    return hashlib.sha256(canonical_bytes({"mode": candidate.mode, "input": candidate.input, "target": candidate.target})).hexdigest()


def _lineage_valid(candidate: TrainingCandidate, artifact: TrainingCandidateArtifact) -> bool:
    provenance = artifact.artifact.provenance
    expected = {
        "record_artifact_id": provenance.get("record_artifact_id"),
        "record_artifact_hash": provenance.get("record_artifact_hash"),
        "teacher_result_artifact_id": provenance.get("teacher_result_artifact_id"),
        "teacher_result_artifact_hash": provenance.get("teacher_result_artifact_hash"),
    }
    return candidate.source_group_id == candidate.source_asset_id and all(candidate.lineage.get(key) == value for key, value in expected.items())


def _finding(validator_id: str, severity: str, detail_code: str) -> QAFinding:
    return QAFinding(validator_id, severity, detail_code)


def _qa_result(candidate: TrainingCandidate, findings: list[QAFinding], policy: str) -> QAResult:
    status = "REJECT" if any(item.severity == "REJECT" for item in findings) else ("SUSPICIOUS" if findings else "ACCEPT")
    identity = {
        "schema": "dataforge.qa-result.v1",
        "candidate_id": candidate.candidate_id,
        "qa_policy_id": policy,
        "status": status,
        "findings": [finding_dict(item) for item in findings],
    }
    return QAResult(
        qa_result_id=digest_id("qa-result", identity),
        candidate_id=candidate.candidate_id,
        source_record_id=candidate.source_record_id,
        source_group_id=candidate.source_group_id,
        status=status,
        findings=tuple(findings),
        qa_policy_id=policy,
    )


def _accepted(candidate: TrainingCandidate, result: QAResult) -> AcceptedTrainingRecord:
    identity = {
        "schema": "dataforge.training-record.v1",
        "candidate_id": candidate.candidate_id,
        "qa_result_id": result.qa_result_id,
        "source_record_id": candidate.source_record_id,
        "source_group_id": candidate.source_group_id,
        "mode": candidate.mode,
        "input": candidate.input,
        "output": candidate.target,
        "teacher_request_id": candidate.teacher_request_id,
    }
    return AcceptedTrainingRecord(
        training_record_id=digest_id("training-record", identity),
        candidate_id=candidate.candidate_id,
        qa_result_id=result.qa_result_id,
        source_record_id=candidate.source_record_id,
        source_group_id=candidate.source_group_id,
        mode=candidate.mode,
        input=candidate.input,
        output=candidate.target,
        teacher_request_id=candidate.teacher_request_id,
    )


class DeterministicQAStage(ProcessingStage):
    def __init__(self, store: ArtifactStore, config: DeterministicQAConfig | None = None) -> None:
        self.store = store
        self.config = config or DeterministicQAConfig()
        self.qa_policy_id = qa_policy_id(self.config)

    @property
    def spec(self) -> StageSpec:
        return StageSpec(
            name="deterministic_qa",
            stage_class="dataforge.datasets.DeterministicQAStage",
            stage_version="1",
            input=IOContract(_CANDIDATE_SCHEMA, "1"),
            output=IOContract(_QA_SCHEMA, "1"),
            resources=ResourceSpec(cpu=1.0, memory_mb=768, gpu=0, network=False),
            batch=BatchPolicy(mode="stream"),
            cache=CachePolicy(enabled=True),
            execution_kind="internal",
            resumable=True,
        )

    def signature(self, value: TrainingCandidateArtifact) -> str:
        return stage_signature(self.spec.stage_class, self.spec.stage_version, {"qa_policy_id": self.qa_policy_id, "schema": f"{_QA_SCHEMA}@1"}, [value.ref.content_hash])

    stage_signature = signature

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del ctx
        if not isinstance(item, TrainingCandidateArtifact):
            raise DatasetStageError("DF420", "candidate Artifact input is invalid")
        try:
            validate_artifact(self.store, item.artifact, item.ref, "DF420")
        except ValueError as exc:
            raise DatasetStageError("DF420", "candidate Artifact is invalid") from exc
        if item.artifact.schema_id != _CANDIDATE_SCHEMA or item.artifact.schema_version != "1":
            raise DatasetStageError("DF420", "candidate schema is invalid")

    def _findings(self, candidate: TrainingCandidate, artifact: TrainingCandidateArtifact, index: Any, ordinal: int) -> list[QAFinding]:
        findings: list[QAFinding] = []
        input_size = len(candidate.input.encode("utf-8"))
        target_size = len(canonical_bytes(candidate.target)) if candidate.target is not None else 0
        if candidate.input.strip() == "":
            findings.append(_finding("M7-QA-001", "REJECT", "empty_input"))
        if input_size > self.config.input_hard_limit_bytes:
            findings.append(_finding("M7-QA-002", "REJECT", "input_over_hard_limit"))
        elif input_size > self.config.input_soft_limit_bytes:
            findings.append(_finding("M7-QA-003", "SUSPICIOUS", "input_over_soft_limit"))
        if _has_forbidden(candidate.input):
            findings.append(_finding("M7-QA-004", "REJECT", "input_forbidden_control"))
        if _has_other_control(candidate.input):
            findings.append(_finding("M7-QA-005", "SUSPICIOUS", "input_other_control"))
        if candidate.mode == "teacher_pair" and candidate.target is None:
            findings.append(_finding("M7-QA-006", "REJECT", "target_missing"))
        if isinstance(candidate.target, str) and candidate.target.strip() == "":
            findings.append(_finding("M7-QA-007", "REJECT", "target_empty"))
        if target_size > self.config.target_hard_limit_bytes:
            findings.append(_finding("M7-QA-008", "REJECT", "target_over_hard_limit"))
        elif target_size > self.config.target_soft_limit_bytes:
            findings.append(_finding("M7-QA-009", "SUSPICIOUS", "target_over_soft_limit"))
        if _has_forbidden(candidate.target):
            findings.append(_finding("M7-QA-010", "REJECT", "target_forbidden_control"))
        if _has_other_control(candidate.target):
            findings.append(_finding("M7-QA-011", "SUSPICIOUS", "target_other_control"))
        if _placeholder(candidate.input) or (isinstance(candidate.target, str) and _placeholder(candidate.target)):
            findings.append(_finding("M7-QA-012", "SUSPICIOUS", "error_placeholder"))
        try:
            index.execute("INSERT INTO duplicate_payloads(payload_hash,first_ordinal) VALUES(?,?)", (_payload_hash(candidate), ordinal))
        except _sqlite.IntegrityError:
            findings.append(_finding("M7-QA-013", "SUSPICIOUS", "duplicate_payload_after_first"))
        if not _lineage_valid(candidate, artifact):
            findings.append(_finding("M7-QA-014", "REJECT", "candidate_lineage_invalid"))
        return findings

    def process(self, inputs: Iterable[TrainingCandidateArtifact], ctx: StageContext) -> Iterator[Any]:
        del ctx
        iterator = iter(inputs)
        candidate_artifact = next(iterator, None)
        if candidate_artifact is not None and next(iterator, None) is not None:
            raise DatasetStageError("DF420", "candidate input has extra values")
        if not isinstance(candidate_artifact, TrainingCandidateArtifact):
            raise DatasetStageError("DF420", "candidate Artifact input is invalid")
        self.validate_input(candidate_artifact, StageContext())
        qa_temp = self.store.put_temp()
        accepted_temp = self.store.put_temp()
        counts = {"candidate": 0, "accepted": 0, "rejected": 0, "suspicious": 0}
        connection = _sqlite.connect(":memory:")
        connection.execute("CREATE TABLE duplicate_payloads(payload_hash TEXT PRIMARY KEY, first_ordinal INTEGER NOT NULL)")
        try:
            with self.store.open(candidate_artifact.ref) as stream:
                for ordinal, row in enumerate(iter_jsonl(stream)):
                    try:
                        candidate = candidate_from_dict(row)
                    except (TypeError, ValueError, KeyError) as exc:
                        raise DatasetStageError("DF420", "candidate row is invalid") from exc
                    findings = self._findings(candidate, candidate_artifact, connection, ordinal)
                    result = _qa_result(candidate, findings, self.qa_policy_id)
                    write_json_line(qa_temp, qa_dict(result))
                    counts["candidate"] += 1
                    if result.status == "REJECT":
                        counts["rejected"] += 1
                    elif result.status == "SUSPICIOUS":
                        counts["suspicious"] += 1
                    if result.status == "ACCEPT":
                        write_json_line(accepted_temp, accepted_dict(_accepted(candidate, result)))
                        counts["accepted"] += 1
            connection.commit()
            qa_temp.close()
            accepted_temp.close()
            signature = self.signature(candidate_artifact)
            qa_ref = self.store.publish_atomic(qa_temp, artifact_id=f"qa-result-artifact:{signature}")
            accepted_ref = self.store.publish_atomic(accepted_temp, artifact_id=f"training-record-artifact:{signature}")
        except DatasetStageError:
            close_temp(qa_temp)
            close_temp(accepted_temp)
            raise
        except Exception as exc:
            close_temp(qa_temp)
            close_temp(accepted_temp)
            raise DatasetStageError("DF427", "QA stage failed") from exc
        finally:
            connection.close()
        qa_artifact = Artifact(
            artifact_id=qa_ref.artifact_id,
            content_hash=qa_ref.content_hash,
            size_bytes=self.store.stat(qa_ref).size_bytes,
            media_type="application/x-ndjson",
            schema_id=_QA_SCHEMA,
            schema_version="1",
            producer_stage_signature=signature,
            metadata={**counts, "qa_policy_id": self.qa_policy_id},
            provenance=dict(candidate_artifact.artifact.provenance) | {
                "candidate_artifact_id": candidate_artifact.artifact.artifact_id,
                "candidate_artifact_hash": candidate_artifact.ref.content_hash,
                "candidate_count": counts["candidate"],
                "rejected_count": counts["rejected"],
                "suspicious_count": counts["suspicious"],
                "qa_policy_id": self.qa_policy_id,
            },
        )
        accepted_artifact = Artifact(
            artifact_id=accepted_ref.artifact_id,
            content_hash=accepted_ref.content_hash,
            size_bytes=self.store.stat(accepted_ref).size_bytes,
            media_type="application/x-ndjson",
            schema_id=_TRAINING_SCHEMA,
            schema_version="1",
            producer_stage_signature=signature,
            metadata={"record_count": counts["accepted"]},
            provenance=dict(qa_artifact.provenance) | {
                "qa_result_artifact_id": qa_artifact.artifact_id,
                "qa_result_artifact_hash": qa_artifact.content_hash,
            },
        )
        yield QAResultArtifact(qa_artifact, qa_ref, counts["candidate"], counts["accepted"], counts["rejected"], counts["suspicious"])
        yield TrainingRecordArtifact(accepted_artifact, accepted_ref, counts["accepted"], candidate_artifact.artifact, qa_artifact)
