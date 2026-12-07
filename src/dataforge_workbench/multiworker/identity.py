from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

from dataforge_workbench.datasets.common import canonical_bytes, digest_id


def profile_identity_hash(projection: Mapping[str, Any]) -> str:
    _require_object(projection, "profile projection")
    return digest_id(
        "m8-profile",
        {"schema": "dataforge.m8.profile-identity.v1", "profile": dict(projection)},
    )


def source_work_identity_hash(
    *, source_asset_id: str, source_content_hash: str, profile_hash: str
) -> str:
    if not all(
        isinstance(value, str) and value
        for value in (source_asset_id, source_content_hash, profile_hash)
    ):
        raise ValueError("source work identity fields must be non-empty strings")
    if not source_content_hash.startswith("sha256:"):
        raise ValueError("source content hash is invalid")
    return digest_id(
        "m8-work",
        {
            "schema": "dataforge.m8.work-identity.v1",
            "task_kind": "SOURCE_PROFILE",
            "source_asset_id": source_asset_id,
            "source_content_hash": source_content_hash,
            "profile_identity_hash": profile_hash,
        },
    )


def review_replacement_work_identity_hash(
    *,
    review_id: str,
    decision_id: str,
    candidate_id: str,
    candidate_content_hash: str,
    qa_result_id: str,
    qa_content_hash: str,
    repair_policy_id: str,
) -> str:
    values = (
        review_id,
        decision_id,
        candidate_id,
        candidate_content_hash,
        qa_result_id,
        qa_content_hash,
        repair_policy_id,
    )
    if not all(isinstance(value, str) and value for value in values):
        raise ValueError("review work identity fields must be non-empty strings")
    return digest_id(
        "m8-work",
        {
            "schema": "dataforge.m8.work-identity.v1",
            "task_kind": "REVIEW_REPLACEMENT",
            "review_id": review_id,
            "decision_id": decision_id,
            "candidate_id": candidate_id,
            "candidate_content_hash": candidate_content_hash,
            "qa_result_id": qa_result_id,
            "qa_content_hash": qa_content_hash,
            "repair_policy_id": repair_policy_id,
        },
    )


def task_id_for(work_identity_hash: str) -> str:
    if not isinstance(work_identity_hash, str) or not work_identity_hash.startswith(
        "m8-work:sha256:"
    ):
        raise ValueError("work identity hash is invalid")
    return digest_id(
        "m8-task",
        {"schema": "dataforge.m8.task-id.v1", "work_identity_hash": work_identity_hash},
    )


def expected_task_set_hash(task_ids: Iterable[str]) -> str:
    values = tuple(task_ids)
    if not values:
        raise ValueError("expected task set must not be empty")
    if any(
        not isinstance(value, str) or not value.startswith("m8-task:sha256:")
        for value in values
    ):
        raise ValueError("task id is invalid")
    if len(set(values)) != len(values):
        raise ValueError("duplicate task id")
    ordered = sorted(values, key=lambda value: value.encode("utf-8"))
    payload = {
        "schema": "dataforge.m8.expected-task-set.v1",
        "count": len(ordered),
        "task_ids": ordered,
    }
    return f"sha256:{hashlib.sha256(canonical_bytes(payload)).hexdigest()}"


def submission_key_for(task_set_hash: str, retry_policy_id: str) -> str:
    if not isinstance(task_set_hash, str) or not task_set_hash.startswith("sha256:"):
        raise ValueError("task set hash is invalid")
    if not isinstance(retry_policy_id, str) or not retry_policy_id:
        raise ValueError("retry policy id is invalid")
    return digest_id(
        "m8-submission",
        {
            "schema": "dataforge.m8.submission-key.v1",
            "expected_task_set_hash": task_set_hash,
            "retry_policy_id": retry_policy_id,
        },
    )


def job_id_for(submission_key: str) -> str:
    if not isinstance(submission_key, str) or not submission_key.startswith(
        "m8-submission:sha256:"
    ):
        raise ValueError("submission key is invalid")
    return digest_id(
        "m8-job", {"schema": "dataforge.m8.job-id.v1", "submission_key": submission_key}
    )


def _require_object(value: Any, label: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object")
    try:
        canonical_bytes(dict(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not canonical JSON data") from exc
