from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class JobState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    CANCELLING = "CANCELLING"
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class TaskKind(StrEnum):
    SOURCE_PROFILE = "SOURCE_PROFILE"
    REVIEW_REPLACEMENT = "REVIEW_REPLACEMENT"


class TaskState(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    RETRYABLE = "RETRYABLE"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class AttemptOutcome(StrEnum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    RETRYABLE_FAILURE = "RETRYABLE_FAILURE"
    TERMINAL_FAILURE = "TERMINAL_FAILURE"
    INTERRUPTED = "INTERRUPTED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class WorkerTaskSpec:
    task_id: str
    task_kind: TaskKind
    work_identity_hash: str
    work_spec_artifact_id: str | None = None
    review_id: str | None = None
    decision_id: str | None = None


@dataclass(frozen=True)
class WorkerClaim:
    job_id: str
    task_id: str
    task_kind: TaskKind
    owner_instance_id: str
    process_id: int
    fencing_generation: int
    task_state_version: int
    job_state_version: int
    work_spec_artifact_id: str | None
    review_id: str | None
    decision_id: str | None
    resumed_run_id: str | None = None


@dataclass(frozen=True)
class JobSnapshot:
    job_id: str
    submission_key: str
    state: JobState
    state_version: int
    expected_task_count: int
    expected_task_set_hash: str
    retry_policy_id: str
    counts: dict[str, int]
