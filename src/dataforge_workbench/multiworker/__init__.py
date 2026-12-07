"""Local multi-process task coordination for one shared DataForge workspace."""

from .identity import (
    expected_task_set_hash,
    job_id_for,
    profile_identity_hash,
    source_work_identity_hash,
    submission_key_for,
    task_id_for,
)
from .models import (
    AttemptOutcome,
    JobState,
    TaskKind,
    TaskState,
    WorkerClaim,
    WorkerTaskSpec,
)
from .repository import SQLiteMultiworkerRepository

__all__ = [
    "AttemptOutcome",
    "JobState",
    "SQLiteMultiworkerRepository",
    "TaskKind",
    "TaskState",
    "WorkerClaim",
    "WorkerTaskSpec",
    "expected_task_set_hash",
    "job_id_for",
    "profile_identity_hash",
    "source_work_identity_hash",
    "submission_key_for",
    "task_id_for",
]
