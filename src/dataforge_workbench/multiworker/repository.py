from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.datasets.common import canonical_bytes
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.state.repository import StateError, utc_now
from dataforge_workbench.state.source import SQLiteSourceStateRepository

from .identity import (
    expected_task_set_hash,
    job_id_for,
    submission_key_for,
)
from .models import (
    AttemptOutcome,
    JobSnapshot,
    JobState,
    TaskKind,
    TaskState,
    WorkerClaim,
    WorkerTaskSpec,
)

RETRY_POLICY_ID = "local-transient-v1"
MAX_RETRY_EXECUTIONS = 2


class MultiworkerError(StateError):
    def __init__(self, diagnostic_code: str, safe_summary: str) -> None:
        super().__init__(safe_summary)
        self.diagnostic_code = diagnostic_code
        self.safe_summary = safe_summary


class ClaimConflict(MultiworkerError):
    def __init__(self, safe_summary: str = "task is not claimable") -> None:
        super().__init__("DF021", safe_summary)


class StaleCompletion(MultiworkerError):
    def __init__(self) -> None:
        super().__init__("DF022", "stale worker completion was rejected")


class AccountingInconsistency(MultiworkerError):
    def __init__(
        self, safe_summary: str = "persisted task accounting is inconsistent"
    ) -> None:
        super().__init__("DF026", safe_summary)


class SQLiteMultiworkerRepository(SQLiteSourceStateRepository):
    """Durable local scheduler state layered on the accepted M1/M3 repository."""

    def __init__(
        self,
        path: str | Path,
        *,
        busy_timeout_ms: int = 5_000,
        migrations_dir: str | Path | None = None,
    ) -> None:
        super().__init__(
            path, busy_timeout_ms=busy_timeout_ms, migrations_dir=migrations_dir
        )

    def submit_tasks(
        self,
        tasks: tuple[WorkerTaskSpec, ...] | list[WorkerTaskSpec],
        *,
        retry_policy_id: str = RETRY_POLICY_ID,
    ) -> tuple[str, bool]:
        if retry_policy_id != RETRY_POLICY_ID:
            raise ValueError("unsupported M8 retry policy")
        task_values = tuple(tasks)
        if not task_values:
            raise ValueError("M8 does not create empty jobs")
        task_ids = [item.task_id for item in task_values]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("duplicate task id")
        identities = [item.work_identity_hash for item in task_values]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate work identity")
        if any(
            item.task_id.startswith("m8-task:sha256:") is False for item in task_values
        ):
            raise ValueError("task id is invalid")
        if any(
            item.work_identity_hash.startswith("m8-work:sha256:") is False
            for item in task_values
        ):
            raise ValueError("work identity hash is invalid")
        task_set_hash = expected_task_set_hash(task_ids)
        submission_key = submission_key_for(task_set_hash, retry_policy_id)
        job_id = job_id_for(submission_key)
        now = utc_now()
        with self.transaction():
            existing = self._connection.execute(
                "SELECT job_id, expected_task_count, expected_task_set_hash, retry_policy_id FROM worker_jobs WHERE submission_key=?",
                (submission_key,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["job_id"] != job_id
                    or existing["expected_task_count"] != len(task_values)
                    or existing["expected_task_set_hash"] != task_set_hash
                    or existing["retry_policy_id"] != retry_policy_id
                ):
                    raise AccountingInconsistency(
                        "submission key conflicts with persisted job"
                    )
                persisted = self._connection.execute(
                    "SELECT task_id, task_kind, work_identity_hash FROM worker_tasks WHERE job_id=? ORDER BY task_id",
                    (job_id,),
                ).fetchall()
                supplied = sorted(
                    (task.task_id, task.task_kind.value, task.work_identity_hash)
                    for task in task_values
                )
                if [tuple(row) for row in persisted] != supplied:
                    raise AccountingInconsistency(
                        "persisted task set differs from submission"
                    )
                return job_id, True

            self._connection.execute(
                """INSERT INTO worker_jobs(
                    job_id, submission_key, submission_schema_id, expected_task_count,
                    expected_task_set_hash, retry_policy_id, state, state_version,
                    created_at, updated_at
                ) VALUES (?, ?, 'dataforge.m8.submission.v1', ?, ?, ?, 'QUEUED', 1, ?, ?)""",
                (
                    job_id,
                    submission_key,
                    len(task_values),
                    task_set_hash,
                    retry_policy_id,
                    now,
                    now,
                ),
            )
            for task in sorted(
                task_values, key=lambda item: item.task_id.encode("utf-8")
            ):
                if task.task_kind is TaskKind.SOURCE_PROFILE:
                    if (
                        not task.work_spec_artifact_id
                        or task.review_id
                        or task.decision_id
                    ):
                        raise ValueError("SOURCE_PROFILE task binding is invalid")
                elif task.task_kind is TaskKind.REVIEW_REPLACEMENT:
                    if (
                        task.work_spec_artifact_id
                        or not task.review_id
                        or not task.decision_id
                    ):
                        raise ValueError("REVIEW_REPLACEMENT task binding is invalid")
                else:
                    raise ValueError("task kind is invalid")
                self._connection.execute(
                    """INSERT INTO worker_tasks(
                        job_id, task_id, task_kind, work_identity_hash,
                        work_spec_artifact_id, review_id, decision_id, state,
                        result_artifact_id, state_version, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', NULL, 1, ?, ?)""",
                    (
                        job_id,
                        task.task_id,
                        task.task_kind.value,
                        task.work_identity_hash,
                        task.work_spec_artifact_id,
                        task.review_id,
                        task.decision_id,
                        now,
                        now,
                    ),
                )
                self._insert_event(
                    job_id, task.task_id, None, "TASK_CREATED", None, now
                )
        return job_id, False

    def get_job(self, job_id: str) -> JobSnapshot:
        row = self._connection.execute(
            "SELECT * FROM worker_jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if row is None:
            raise StateError("unknown M8 job")
        counts = {
            item["state"]: item["n"]
            for item in self._connection.execute(
                "SELECT state, COUNT(*) AS n FROM worker_tasks WHERE job_id=? GROUP BY state",
                (job_id,),
            )
        }
        actual = sum(counts.values())
        if actual != row["expected_task_count"]:
            raise AccountingInconsistency(
                "persisted task count does not match expected count"
            )
        task_hash = hashlib.sha256()
        task_hash.update(
            b'{"count":' + str(row["expected_task_count"]).encode("ascii")
            + b',"schema":"dataforge.m8.expected-task-set.v1","task_ids":['
        )
        task_count = 0
        for task_row in self._connection.execute(
            "SELECT task_id FROM worker_tasks WHERE job_id=? ORDER BY task_id",
            (job_id,),
        ):
            if task_count:
                task_hash.update(b",")
            task_hash.update(canonical_bytes(task_row["task_id"]))
            task_count += 1
        task_hash.update(b"]}")
        if (
            task_count != row["expected_task_count"]
            or f"sha256:{task_hash.hexdigest()}" != row["expected_task_set_hash"]
        ):
            raise AccountingInconsistency(
                "persisted task identities do not match expected set"
            )
        return JobSnapshot(
            job_id=row["job_id"],
            submission_key=row["submission_key"],
            state=JobState(row["state"]),
            state_version=row["state_version"],
            expected_task_count=row["expected_task_count"],
            expected_task_set_hash=row["expected_task_set_hash"],
            retry_policy_id=row["retry_policy_id"],
            counts={state.value: counts.get(state.value, 0) for state in TaskState},
        )

    def list_jobs_page(self, *, limit: int = 20) -> list[Any]:
        """Read a fixed-size newest-first page for local application surfaces."""
        if not 1 <= limit <= 20:
            raise ValueError("job page limit is outside its fixed bound")
        return self._connection.execute(
            "SELECT job_id, created_at, updated_at FROM worker_jobs "
            "ORDER BY created_at DESC, job_id DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def list_tasks(self, job_id: str) -> list[Any]:
        return self._connection.execute(
            "SELECT * FROM worker_tasks WHERE job_id=? ORDER BY task_id", (job_id,)
        ).fetchall()

    def get_task(self, job_id: str, task_id: str) -> Any:
        row = self._connection.execute(
            "SELECT * FROM worker_tasks WHERE job_id=? AND task_id=?", (job_id, task_id)
        ).fetchone()
        if row is None:
            raise StateError("unknown M8 task")
        return row

    def get_task_status(self, job_id: str, task_id: str) -> dict[str, Any]:
        """Return bounded task accounting without exposing the raw persisted row."""
        return self.get_task_statuses(job_id, [task_id])[0]

    def get_task_statuses(self, job_id: str, task_ids: list[str]) -> list[dict[str, Any]]:
        if not task_ids:
            return []
        if len(task_ids) > 1001:
            raise ValueError("task status batch exceeds fixed bound")
        placeholders = ",".join("?" for _ in task_ids)
        params = (job_id, *task_ids)
        rows = self._connection.execute(
            "SELECT t.*, a.content_hash AS result_artifact_hash FROM worker_tasks t "
            "LEFT JOIN artifacts a ON a.artifact_id=t.result_artifact_id "
            f"WHERE t.job_id=? AND t.task_id IN ({placeholders})", params,
        ).fetchall()
        by_id = {row["task_id"]: row for row in rows}
        if any(task_id not in by_id for task_id in task_ids):
            raise StateError("unknown M8 task")
        counts: dict[str, dict[str, int]] = {}
        for item in self._connection.execute(
            "SELECT task_id, outcome, COUNT(*) AS n FROM worker_task_attempts "
            f"WHERE job_id=? AND task_id IN ({placeholders}) GROUP BY task_id, outcome", params,
        ):
            counts.setdefault(item["task_id"], {})[item["outcome"]] = item["n"]
        latest = {item["task_id"]: item for item in self._connection.execute(
            "SELECT task_id, run_id, diagnostic_code FROM ("
            "SELECT task_id, run_id, diagnostic_code, ROW_NUMBER() OVER ("
            "PARTITION BY task_id ORDER BY fencing_generation DESC) AS rank "
            f"FROM worker_task_attempts WHERE job_id=? AND task_id IN ({placeholders})) WHERE rank=1", params,
        )}
        return [{
            "job_id": job_id, "task_id": task_id,
            "task_kind": by_id[task_id]["task_kind"], "state": by_id[task_id]["state"],
            "state_version": by_id[task_id]["state_version"],
            "result_artifact_id": by_id[task_id]["result_artifact_id"],
            "result_artifact_hash": by_id[task_id]["result_artifact_hash"],
            "attempt_count": sum(counts.get(task_id, {}).values()),
            "attempt_outcomes": counts.get(task_id, {}),
            "run_id": latest[task_id]["run_id"] if task_id in latest else None,
            "diagnostic_code": latest[task_id]["diagnostic_code"] if task_id in latest else None,
        } for task_id in task_ids]

    def claim_task(
        self,
        job_id: str,
        task_id: str,
        *,
        owner_instance_id: str,
        process_id: int,
        expected_task_version: int | None = None,
    ) -> WorkerClaim:
        if not owner_instance_id or process_id < 1:
            raise ValueError("worker process identity is invalid")
        now = utc_now()
        with self.transaction():
            job = self._connection.execute(
                "SELECT state, state_version FROM worker_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            task = self.get_task(job_id, task_id)
            if (
                job is None
                or job["state"] not in (JobState.QUEUED.value, JobState.RUNNING.value)
                or task["state"]
                not in (TaskState.PENDING.value, TaskState.RETRYABLE.value)
                or (
                    expected_task_version is not None
                    and task["state_version"] != expected_task_version
                )
            ):
                raise ClaimConflict()
            retry_count = self._connection.execute(
                "SELECT COUNT(*) FROM worker_task_attempts WHERE job_id=? AND task_id=? AND outcome='RETRYABLE_FAILURE'",
                (job_id, task_id),
            ).fetchone()[0]
            if retry_count > MAX_RETRY_EXECUTIONS:
                raise AccountingInconsistency("task exceeds retry policy")
            previous = self._connection.execute(
                "SELECT MAX(fencing_generation) FROM worker_task_attempts WHERE job_id=? AND task_id=?",
                (job_id, task_id),
            ).fetchone()[0]
            generation = int(previous or 0) + 1
            self._connection.execute(
                """INSERT INTO worker_task_attempts(
                    job_id, task_id, fencing_generation, owner_instance_id, process_id,
                    run_id, outcome, diagnostic_code, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, NULL, 'RUNNING', NULL, ?, NULL)""",
                (job_id, task_id, generation, owner_instance_id, process_id, now),
            )
            updated = self._connection.execute(
                """UPDATE worker_tasks
                   SET state='RUNNING', state_version=state_version+1, updated_at=?
                   WHERE job_id=? AND task_id=? AND state_version=?
                     AND state IN ('PENDING','RETRYABLE')""",
                (now, job_id, task_id, task["state_version"]),
            )
            if updated.rowcount != 1:
                raise ClaimConflict()
            job_version = job["state_version"]
            if job["state"] == JobState.QUEUED.value:
                changed = self._connection.execute(
                    "UPDATE worker_jobs SET state='RUNNING', state_version=state_version+1, updated_at=? WHERE job_id=? AND state='QUEUED' AND state_version=?",
                    (now, job_id, job_version),
                )
                if changed.rowcount != 1:
                    raise ClaimConflict()
                job_version += 1
            was_recovered = self._connection.execute(
                "SELECT 1 FROM worker_task_attempts WHERE job_id=? AND task_id=? AND fencing_generation<? AND outcome='INTERRUPTED' LIMIT 1",
                (job_id, task_id, generation),
            ).fetchone()
            if was_recovered:
                self._insert_event(
                    job_id, task_id, generation, "REASSIGNED", "DF023", now
                )
            self._insert_event(job_id, task_id, generation, "CLAIMED", None, now)
            resumed = self._connection.execute(
                "SELECT run_id FROM worker_task_attempts WHERE job_id=? AND task_id=? AND outcome='INTERRUPTED' AND run_id IS NOT NULL ORDER BY fencing_generation DESC LIMIT 1",
                (job_id, task_id),
            ).fetchone()
            return WorkerClaim(
                job_id=job_id,
                task_id=task_id,
                task_kind=TaskKind(task["task_kind"]),
                owner_instance_id=owner_instance_id,
                process_id=process_id,
                fencing_generation=generation,
                task_state_version=task["state_version"] + 1,
                job_state_version=job_version,
                work_spec_artifact_id=task["work_spec_artifact_id"],
                review_id=task["review_id"],
                decision_id=task["decision_id"],
                resumed_run_id=None if resumed is None else resumed["run_id"],
            )

    def set_attempt_run_id(self, claim: WorkerClaim, run_id: str) -> None:
        with self.transaction():
            changed = self._connection.execute(
                """UPDATE worker_task_attempts SET run_id=?
                   WHERE job_id=? AND task_id=? AND fencing_generation=?
                     AND owner_instance_id=? AND outcome='RUNNING'""",
                (
                    run_id,
                    claim.job_id,
                    claim.task_id,
                    claim.fencing_generation,
                    claim.owner_instance_id,
                ),
            )
            if changed.rowcount != 1:
                raise StaleCompletion()

    def complete_task(
        self,
        claim: WorkerClaim,
        *,
        result_artifact_id: str,
        store: ArtifactStore,
    ) -> bool:
        task_kind = TaskKind(self.get_task(claim.job_id, claim.task_id)["task_kind"])
        artifact = self.get_artifact(result_artifact_id)
        ref = ArtifactRef(artifact.artifact_id, artifact.content_hash)
        try:
            if (
                not store.exists(ref)
                or store.hash(ref) != artifact.content_hash
                or store.stat(ref).size_bytes != artifact.size_bytes
            ):
                raise ValueError("artifact integrity mismatch")
        except (OSError, ValueError) as exc:
            raise MultiworkerError(
                "DF026", "published result Artifact failed integrity validation"
            ) from exc
        expected_schema = (
            "dataforge.dataset-manifest.json"
            if task_kind is TaskKind.SOURCE_PROFILE
            else "dataforge.qa-result.ndjson"
        )

        if artifact.schema_id != expected_schema or artifact.schema_version != "1":
            raise MultiworkerError(
                "DF026", "M8 task result Artifact has an invalid schema"
            )

        now = utc_now()
        with self.transaction():
            current = self._connection.execute(
                """SELECT t.state AS task_state, t.state_version, j.state AS job_state
                   FROM worker_tasks t JOIN worker_jobs j ON j.job_id=t.job_id
                   WHERE t.job_id=? AND t.task_id=?""",
                (claim.job_id, claim.task_id),
            ).fetchone()
            attempt = self._connection.execute(
                """SELECT owner_instance_id, outcome FROM worker_task_attempts
                   WHERE job_id=? AND task_id=? AND fencing_generation=?""",
                (claim.job_id, claim.task_id, claim.fencing_generation),
            ).fetchone()
            if (
                current is None
                or current["task_state"] != TaskState.RUNNING.value
                or attempt is None
                or attempt["owner_instance_id"] != claim.owner_instance_id
                or attempt["outcome"] != AttemptOutcome.RUNNING.value
            ):
                if current is not None and attempt is not None:
                    self._insert_event(
                        claim.job_id,
                        claim.task_id,
                        claim.fencing_generation,
                        "STALE_COMPLETION_REJECTED",
                        "DF022",
                        now,
                    )
                return False
            if current["job_state"] not in (
                JobState.RUNNING.value,
                JobState.CANCELLING.value,
            ):
                self._insert_event(
                    claim.job_id,
                    claim.task_id,
                    claim.fencing_generation,
                    "STALE_COMPLETION_REJECTED",
                    "DF022",
                    now,
                )
                return False
            changed = self._connection.execute(
                """UPDATE worker_tasks SET state='SUCCEEDED', result_artifact_id=?,
                       state_version=state_version+1, updated_at=?
                   WHERE job_id=? AND task_id=? AND state='RUNNING' AND state_version=?""",
                (
                    result_artifact_id,
                    now,
                    claim.job_id,
                    claim.task_id,
                    current["state_version"],
                ),
            )
            if changed.rowcount != 1:
                self._insert_event(
                    claim.job_id,
                    claim.task_id,
                    claim.fencing_generation,
                    "STALE_COMPLETION_REJECTED",
                    "DF022",
                    now,
                )
                return False
            self._connection.execute(
                "UPDATE worker_task_attempts SET outcome='SUCCEEDED', finished_at=? WHERE job_id=? AND task_id=? AND fencing_generation=? AND outcome='RUNNING'",
                (now, claim.job_id, claim.task_id, claim.fencing_generation),
            )
            self._insert_event(
                claim.job_id,
                claim.task_id,
                claim.fencing_generation,
                "SUCCEEDED",
                None,
                now,
            )
            self._recompute_job(claim.job_id, now)
            return True

    def list_tasks_page(
        self, job_id: str, *, after_task_id: str | None = None, limit: int = 101
    ) -> list[Any]:
        """Additive keyset reader for callers that must bound row materialization."""
        if not 1 <= limit <= 1001:
            raise ValueError("task page limit is outside its fixed bound")
        if after_task_id is None:
            return self._connection.execute(
                "SELECT * FROM worker_tasks WHERE job_id=? ORDER BY task_id LIMIT ?",
                (job_id, limit),
            ).fetchall()
        return self._connection.execute(
            "SELECT * FROM worker_tasks WHERE job_id=? AND task_id>? ORDER BY task_id LIMIT ?",
            (job_id, after_task_id, limit),
        ).fetchall()

    def fail_task(
        self,
        claim: WorkerClaim,
        *,
        diagnostic_code: str,
        failure: BaseException | None = None,
        source_ingestion_boundary: bool = False,
    ) -> TaskState:
        if not _valid_diagnostic(diagnostic_code):
            diagnostic_code = "DF025"
        now = utc_now()
        stale_completion = False
        state = TaskState.FAILED
        with self.transaction():
            current = self._connection.execute(
                """SELECT t.state AS task_state, t.state_version, j.state AS job_state
                   FROM worker_tasks t JOIN worker_jobs j ON j.job_id=t.job_id
                   WHERE t.job_id=? AND t.task_id=?""",
                (claim.job_id, claim.task_id),
            ).fetchone()
            attempt = self._connection.execute(
                "SELECT owner_instance_id, outcome FROM worker_task_attempts WHERE job_id=? AND task_id=? AND fencing_generation=?",
                (claim.job_id, claim.task_id, claim.fencing_generation),
            ).fetchone()
            if (
                current is None
                or attempt is None
                or current["task_state"] != "RUNNING"
                or attempt["owner_instance_id"] != claim.owner_instance_id
                or attempt["outcome"] != "RUNNING"
            ):
                if current is not None and attempt is not None:
                    self._insert_event(
                        claim.job_id,
                        claim.task_id,
                        claim.fencing_generation,
                        "STALE_COMPLETION_REJECTED",
                        "DF022",
                        now,
                    )
                stale_completion = True
            else:
                failures = self._connection.execute(
                    "SELECT COUNT(*) FROM worker_task_attempts WHERE job_id=? AND task_id=? AND outcome='RETRYABLE_FAILURE'",
                    (claim.job_id, claim.task_id),
                ).fetchone()[0]
                can_retry = (
                    _is_direct_source_lock_failure(failure, source_ingestion_boundary)
                    and current["job_state"] != JobState.CANCELLING.value
                    and failures < MAX_RETRY_EXECUTIONS
                )
                state = TaskState.RETRYABLE if can_retry else TaskState.FAILED
                outcome = (
                    AttemptOutcome.RETRYABLE_FAILURE
                    if can_retry
                    else AttemptOutcome.TERMINAL_FAILURE
                )
                event = "RETRYABLE_FAILURE" if can_retry else "TERMINAL_FAILURE"
                event_code = "DF024" if can_retry else "DF025"
                attempt_changed = self._connection.execute(
                    "UPDATE worker_task_attempts SET outcome=?, diagnostic_code=?, finished_at=? WHERE job_id=? AND task_id=? AND fencing_generation=? AND outcome='RUNNING'",
                    (
                        outcome.value,
                        diagnostic_code,
                        now,
                        claim.job_id,
                        claim.task_id,
                        claim.fencing_generation,
                    ),
                )
                if attempt_changed.rowcount != 1:
                    raise StaleCompletion()
                changed = self._connection.execute(
                    "UPDATE worker_tasks SET state=?, state_version=state_version+1, updated_at=? WHERE job_id=? AND task_id=? AND state='RUNNING' AND state_version=?",
                    (
                        state.value,
                        now,
                        claim.job_id,
                        claim.task_id,
                        current["state_version"],
                    ),
                )
                if changed.rowcount != 1:
                    raise StaleCompletion()
                self._insert_event(
                    claim.job_id,
                    claim.task_id,
                    claim.fencing_generation,
                    event,
                    event_code,
                    now,
                )
                self._recompute_job(claim.job_id, now)
        if stale_completion:
            raise StaleCompletion()
        return state

    def recover_interrupted_task(
        self, job_id: str, task_id: str, *, safety_lock: Any
    ) -> bool:
        """Recover only while holding the canonical M8 task lock for this Task."""
        expected_key = hashlib.sha256(f"{job_id}\0{task_id}".encode()).hexdigest()
        lock_path = getattr(safety_lock, "path", None)
        if (
            getattr(safety_lock, "_file", None) is None
            or not isinstance(lock_path, Path)
            or lock_path.name != f"{expected_key}.lock"
            or lock_path.parent.name != "task-locks"
            or lock_path.parent.parent.name != "m8"
        ):
            raise ValueError("recovery requires the task safety lock")
        now = utc_now()
        with self.transaction():
            task = self.get_task(job_id, task_id)
            if task["state"] != TaskState.RUNNING.value:
                return False
            attempt = self._connection.execute(
                "SELECT * FROM worker_task_attempts WHERE job_id=? AND task_id=? AND outcome='RUNNING' ORDER BY fencing_generation DESC LIMIT 1",
                (job_id, task_id),
            ).fetchone()
            if attempt is None:
                raise AccountingInconsistency("RUNNING task lacks active attempt")
            self._connection.execute(
                "UPDATE worker_task_attempts SET outcome='INTERRUPTED', finished_at=? WHERE job_id=? AND task_id=? AND fencing_generation=? AND outcome='RUNNING'",
                (now, job_id, task_id, attempt["fencing_generation"]),
            )
            job = self._connection.execute(
                "SELECT state FROM worker_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            new_state = (
                TaskState.CANCELLED
                if job["state"] == JobState.CANCELLING.value
                else TaskState.RETRYABLE
            )
            changed = self._connection.execute(
                "UPDATE worker_tasks SET state=?, state_version=state_version+1, updated_at=? WHERE job_id=? AND task_id=? AND state='RUNNING' AND state_version=?",
                (new_state.value, now, job_id, task_id, task["state_version"]),
            )
            if changed.rowcount != 1:
                raise StaleCompletion()
            if new_state == TaskState.CANCELLED:
                self._insert_event(
                    job_id,
                    task_id,
                    attempt["fencing_generation"],
                    "CANCELLED",
                    None,
                    now,
                )
            self._recompute_job(job_id, now)
            return True

    def cancel_job(
        self, job_id: str, *, expected_version: int | None = None
    ) -> JobSnapshot:
        now = utc_now()
        with self.transaction():
            job = self._connection.execute(
                "SELECT * FROM worker_jobs WHERE job_id=?", (job_id,)
            ).fetchone()
            if job is None:
                raise StateError("unknown M8 job")
            if job["state"] in {
                JobState.COMPLETE.value,
                JobState.PARTIAL.value,
                JobState.FAILED.value,
                JobState.CANCELLED.value,
            }:
                raise MultiworkerError("DF021", "terminal M8 job cannot be cancelled")
            if (
                expected_version is not None
                and job["state_version"] != expected_version
            ):
                raise ClaimConflict("job state changed before cancellation")
            if job["state"] != JobState.CANCELLING.value:
                changed = self._connection.execute(
                    "UPDATE worker_jobs SET state='CANCELLING', state_version=state_version+1, updated_at=? WHERE job_id=? AND state_version=? AND state IN ('QUEUED','RUNNING')",
                    (now, job_id, job["state_version"]),
                )
                if changed.rowcount != 1:
                    raise ClaimConflict("job state changed before cancellation")
            rows = self._connection.execute(
                "SELECT task_id, state, state_version FROM worker_tasks WHERE job_id=? AND state IN ('PENDING','RETRYABLE') ORDER BY task_id",
                (job_id,),
            ).fetchall()
            for row in rows:
                changed = self._connection.execute(
                    "UPDATE worker_tasks SET state='CANCELLED', state_version=state_version+1, updated_at=? WHERE job_id=? AND task_id=? AND state_version=? AND state IN ('PENDING','RETRYABLE')",
                    (now, job_id, row["task_id"], row["state_version"]),
                )
                if changed.rowcount != 1:
                    raise ClaimConflict("task state changed during cancellation")
                self._insert_event(job_id, row["task_id"], None, "CANCELLED", None, now)
            self._recompute_job(job_id, now)
        return self.get_job(job_id)

    def metrics(self, job_id: str) -> dict[str, int]:
        job = self._connection.execute(
            "SELECT expected_task_count FROM worker_jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if job is None:
            raise StateError("unknown M8 job")
        states = {
            row["state"]: row["count"]
            for row in self._connection.execute(
                "SELECT state, COUNT(*) AS count FROM worker_tasks WHERE job_id=? GROUP BY state",
                (job_id,),
            )
        }
        if sum(states.values()) != job["expected_task_count"]:
            raise AccountingInconsistency()
        attempts = self._connection.execute(
            "SELECT outcome, COUNT(*) AS count FROM worker_task_attempts WHERE job_id=? GROUP BY outcome",
            (job_id,),
        ).fetchall()
        events = self._connection.execute(
            "SELECT event_type, COUNT(*) AS count FROM worker_task_events WHERE job_id=? GROUP BY event_type",
            (job_id,),
        ).fetchall()
        return {
            **{
                f"task_{state.lower()}": states.get(state, 0)
                for state in (item.value for item in TaskState)
            },
            **{f"attempt_{row['outcome'].lower()}": row["count"] for row in attempts},
            **{f"event_{row['event_type'].lower()}": row["count"] for row in events},
        }

    def _recompute_job(self, job_id: str, now: str) -> None:
        job = self._connection.execute(
            "SELECT state, state_version, expected_task_count FROM worker_jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if job is None:
            raise AccountingInconsistency("task refers to missing job")
        counts = {
            row["state"]: row["task_count"]
            for row in self._connection.execute(
                "SELECT state, task_count FROM m8_task_counts WHERE job_id=?", (job_id,)
            )
        }
        total = sum(counts.values())
        if not total or total != job["expected_task_count"]:
            raise AccountingInconsistency("job task count does not match expected count")
        active = counts.get(TaskState.RUNNING.value, 0)
        claimable = counts.get(TaskState.PENDING.value, 0) + counts.get(TaskState.RETRYABLE.value, 0)
        if job["state"] == JobState.CANCELLING.value:
            if active:
                return
            if claimable:
                raise AccountingInconsistency("cancelling job retains claimable tasks")
        elif active or claimable:
            return

        succeeded = counts.get(TaskState.SUCCEEDED.value, 0)
        failed = counts.get(TaskState.FAILED.value, 0)
        cancelled = counts.get(TaskState.CANCELLED.value, 0)
        if succeeded == total:
            final = JobState.COMPLETE
        elif succeeded and failed + cancelled:
            final = JobState.PARTIAL
        elif failed:
            final = JobState.FAILED
        elif cancelled == total:
            final = JobState.CANCELLED
        else:
            raise AccountingInconsistency("job has no derivable terminal outcome")
        if job["state"] != final.value:
            changed = self._connection.execute(
                "UPDATE worker_jobs SET state=?, state_version=state_version+1, updated_at=? WHERE job_id=? AND state_version=?",
                (final.value, now, job_id, job["state_version"]),
            )
            if changed.rowcount != 1:
                raise ClaimConflict("job state changed during accounting")

    def _insert_event(
        self,
        job_id: str,
        task_id: str,
        generation: int | None,
        event_type: str,
        diagnostic_code: str | None,
        created_at: str,
    ) -> None:
        self._connection.execute(
            "INSERT INTO worker_task_events(job_id, task_id, fencing_generation, event_type, diagnostic_code, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (job_id, task_id, generation, event_type, diagnostic_code, created_at),
        )


def _valid_diagnostic(code: str) -> bool:
    if len(code) != 5 or not code.startswith("DF") or not code[2:].isdigit():
        return False
    from dataforge_workbench.diagnostics.catalog import CATALOG

    return code in CATALOG


def _is_direct_source_lock_failure(
    exc: BaseException | None, source_boundary: bool
) -> bool:
    if not source_boundary or exc is None:
        return False
    from dataforge_workbench.connectors.errors import ConnectorError
    from dataforge_workbench.state.locks import RunLockBusyError

    return (
        type(exc) is ConnectorError
        and exc.diagnostic_code == "DF108"
        and type(exc.__cause__) is RunLockBusyError
    )
