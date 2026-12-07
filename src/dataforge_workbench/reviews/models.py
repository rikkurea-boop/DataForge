from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from dataforge_workbench.datasets.models import QAResultArtifact, TrainingCandidateArtifact
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.review import ReviewAction

REVIEW_CONTRACT_VERSION = "dataforge.review-repair.v1"
SELECTION_SCHEMA = "dataforge.review-selection.ndjson"
DECISION_EVIDENCE_SCHEMA = "dataforge.review-decision-evidence.ndjson"
PACKAGE_SCHEMA = "dataforge.review-package.ndjson"
DECISION_FILE_SCHEMA = "dataforge.review-decision-file.ndjson"


@dataclass(frozen=True)
class ReviewSelectionConfig:
    policy: Literal["reject-and-suspicious-v1"] = "reject-and-suspicious-v1"


@dataclass(frozen=True)
class ReviewSelectionInput:
    candidates: TrainingCandidateArtifact
    qa_results: QAResultArtifact


@dataclass(frozen=True)
class ReviewSelectionRow:
    selection_id: str
    selection_policy_id: str
    candidate_id: str
    qa_result_id: str
    source_record_id: str
    source_group_id: str
    qa_status: Literal["REJECT", "SUSPICIOUS"]
    findings: tuple[dict[str, str], ...]
    candidate_ordinal: int


@dataclass(frozen=True)
class ReviewSelectionArtifact:
    artifact: Artifact
    ref: ArtifactRef
    candidate_count: int
    selection_count: int
    selection_policy_id: str


@dataclass(frozen=True)
class DecisionEvidence:
    decision_id: str
    review_id: str
    candidate_id: str
    qa_result_id: str
    expected_item_version: int
    action: ReviewAction
    edit_value: dict[str, Any] | None
    reason_codes: tuple[str, ...]
    review_contract_version: str = REVIEW_CONTRACT_VERSION


@dataclass(frozen=True)
class DecisionEvidenceArtifact:
    artifact: Artifact
    ref: ArtifactRef
    decision_count: int
    review_package_id: str
    selection_artifact: Artifact | None = None
    candidate_artifact: Artifact | None = None
    qa_artifact: Artifact | None = None


@dataclass(frozen=True)
class ReplacementCandidateConfig:
    repair_policy: Literal["manual-candidate-edit-v1"] = "manual-candidate-edit-v1"


@dataclass(frozen=True)
class ReplacementCandidateInput:
    candidates: TrainingCandidateArtifact
    qa_results: QAResultArtifact
    decisions: DecisionEvidenceArtifact


@dataclass(frozen=True)
class ReplacementCandidateArtifact:
    artifact: Artifact
    ref: ArtifactRef
    replacement_count: int
    source_candidate_artifact: Artifact
    source_qa_artifact: Artifact
    decision_evidence_artifact: Artifact


@dataclass(frozen=True)
class ReviewPackage:
    artifact: Artifact
    ref: ArtifactRef
    package_id: str
    item_count: int
    selection_artifact_hash: str
    candidate_artifact_hash: str
    qa_artifact_hash: str
    items: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class StoredReviewItem:
    review_id: str
    selection_id: str
    candidate_id: str
    candidate_artifact_id: str
    candidate_artifact_hash: str
    qa_result_id: str
    qa_artifact_id: str
    qa_artifact_hash: str
    selection_artifact_id: str
    selection_artifact_hash: str
    qa_status: str
    state: str
    claim_actor_ref: str | None
    decision_id: str | None
    decision_evidence_artifact_id: str | None
    decision_evidence_artifact_hash: str | None
    replacement_candidate_id: str | None
    replacement_artifact_id: str | None
    replacement_artifact_hash: str | None
    reqa_result_id: str | None
    reqa_artifact_id: str | None
    reqa_artifact_hash: str | None
    accepted_artifact_id: str | None
    accepted_artifact_hash: str | None
    created_at: str
    updated_at: str
    version: int


@dataclass(frozen=True)
class ReviewEvent:
    review_id: str
    event_seq: int
    event_type: str
    item_version: int
    state_after: str
    decision_id: str | None
    related_candidate_id: str | None
    artifact_id: str | None
    artifact_hash: str | None
    secondary_artifact_id: str | None
    secondary_artifact_hash: str | None
    reason_code: str | None
    actor_ref: str | None
    created_at: str


@dataclass(frozen=True)
class AcceptedDecision:
    evidence: DecisionEvidence
    review_decision: Any
    review_item: StoredReviewItem
