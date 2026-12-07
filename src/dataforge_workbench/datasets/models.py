from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.diagnostic import JsonValue
from dataforge_workbench.media.models import RecordArtifact
from dataforge_workbench.teachers.models import TeacherResultArtifact

QAStatus = Literal["ACCEPT", "REJECT", "SUSPICIOUS"]
DatasetSplit = Literal["train", "validation", "test"]


class DatasetStageError(RuntimeError):
    def __init__(self, diagnostic_code: str, detail: str = "") -> None:
        self.diagnostic_code = diagnostic_code
        self.detail = detail
        super().__init__(detail or diagnostic_code)

    def __str__(self) -> str:
        return self.detail or self.diagnostic_code


@dataclass(frozen=True)
class TrainingCandidate:
    candidate_id: str
    mode: Literal["source_only", "teacher_pair", "source_pair"]
    source_record_id: str
    source_asset_id: str
    source_group_id: str
    input: str
    target: JsonValue | None
    teacher_request_id: str | None
    teacher_provider_id: str | None
    teacher_model_id: str | None
    teacher_prompt_id: str | None
    teacher_prompt_version: str | None
    lineage: dict[str, JsonValue]


@dataclass(frozen=True)
class QAFinding:
    validator_id: str
    severity: Literal["REJECT", "SUSPICIOUS"]
    detail_code: str


@dataclass(frozen=True)
class QAResult:
    qa_result_id: str
    candidate_id: str
    source_record_id: str
    source_group_id: str
    status: QAStatus
    findings: tuple[QAFinding, ...]
    qa_policy_id: str


@dataclass(frozen=True)
class AcceptedTrainingRecord:
    training_record_id: str
    candidate_id: str
    qa_result_id: str
    source_record_id: str
    source_group_id: str
    mode: Literal["source_only", "teacher_pair", "source_pair"]
    input: str
    output: JsonValue | None
    teacher_request_id: str | None
    source_pair_evidence_id: str | None = None


@dataclass(frozen=True)
class SplitAssignment:
    split_assignment_id: str
    training_record_id: str
    source_record_id: str
    source_group_id: str
    split: DatasetSplit
    split_policy_id: str


@dataclass(frozen=True)
class DatasetManifest:
    schema_id: str
    schema_version: str
    dataset_id: str
    policies: dict[str, str]
    split: dict[str, Any]
    inputs: dict[str, Any]
    intermediates: dict[str, Any]
    counts: dict[str, int]
    exports: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "policies": dict(self.policies),
            "split": dict(self.split),
            "inputs": dict(self.inputs),
            "intermediates": dict(self.intermediates),
            "counts": dict(self.counts),
            "exports": dict(self.exports),
        }


@dataclass(frozen=True)
class TrainingCandidateInput:
    record: RecordArtifact
    teacher_result: TeacherResultArtifact | None = None


@dataclass(frozen=True)
class QAStageOutput:
    qa_result: QAResultArtifact
    accepted_training: TrainingRecordArtifact

    def __iter__(self):
        yield self.qa_result
        yield self.accepted_training


@dataclass(frozen=True)
class DatasetExportInput:
    accepted_training: TrainingRecordArtifact
    split_assignment: SplitAssignmentArtifact
    record_artifact: Artifact | None = None
    teacher_result_artifact: Artifact | None = None
    candidate_artifact: Artifact | None = None
    qa_result_artifact: Artifact | None = None


@dataclass(frozen=True)
class TrainingCandidateArtifact:
    artifact: Artifact
    ref: ArtifactRef
    candidate_count: int
    mode: Literal["source_only", "teacher_pair", "source_pair"]
    record_artifact: Artifact
    teacher_result_artifact: Artifact | None
    source_pair_evidence_artifact: Artifact | None = None


@dataclass(frozen=True)
class QAResultArtifact:
    artifact: Artifact
    ref: ArtifactRef
    candidate_count: int
    accepted_count: int
    rejected_count: int
    suspicious_count: int


@dataclass(frozen=True)
class TrainingRecordArtifact:
    artifact: Artifact
    ref: ArtifactRef
    record_count: int
    source_candidate_artifact: Artifact
    qa_result_artifact: Artifact


@dataclass(frozen=True)
class SplitAssignmentArtifact:
    artifact: Artifact
    ref: ArtifactRef
    record_count: int
    source_training_artifact: Artifact


@dataclass(frozen=True)
class DatasetExportArtifact:
    artifact: Artifact
    ref: ArtifactRef
    split: DatasetSplit
    record_count: int


@dataclass(frozen=True)
class DatasetManifestArtifact:
    artifact: Artifact
    ref: Artifact
    manifest: DatasetManifest
