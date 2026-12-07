from __future__ import annotations

import hashlib
import os
import uuid
from argparse import Namespace
from pathlib import Path
from typing import Any, Self

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.datasets.common import validate_artifact
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.domain.asset import SourceAsset
from dataforge_workbench.state import LocalFileLock, RunLockBusyError, RunState, StateError

from .identity import (
    expected_task_set_hash,
    job_id_for,
    profile_identity_hash,
    review_replacement_work_identity_hash,
    source_work_identity_hash,
    submission_key_for,
    task_id_for,
)
from .models import TaskKind, TaskState, WorkerClaim, WorkerTaskSpec
from .repository import (
    ClaimConflict,
    MultiworkerError,
    SQLiteMultiworkerRepository,
)
from .work_spec import build_work_spec, publish_work_spec, read_work_spec

_PROFILE_STAGES = {
    "text": (
        "dataforge.documents.DocumentParseStage@1",
        "dataforge.documents.DocumentSegmentStage@1",
        "dataforge.datasets.TrainingCandidateStage@1",
        "dataforge.datasets.DeterministicQAStage@1",
        "dataforge.datasets.DatasetSplitStage@1",
        "dataforge.datasets.DatasetExportStage@1",
    ),
    "document": (
        "dataforge.documents.DocumentParseStage@1",
        "dataforge.documents.DocumentSegmentStage@1",
        "dataforge.datasets.TrainingCandidateStage@1",
        "dataforge.datasets.DeterministicQAStage@1",
        "dataforge.datasets.DatasetSplitStage@1",
        "dataforge.datasets.DatasetExportStage@1",
    ),
    "subtitle": (
        "dataforge.subtitles.SubtitleImportStage@1",
        "dataforge.datasets.TrainingCandidateStage@1",
        "dataforge.datasets.DeterministicQAStage@1",
        "dataforge.datasets.DatasetSplitStage@1",
        "dataforge.datasets.DatasetExportStage@1",
    ),
    "media": (
        "dataforge.media.AudioExtractStage@1",
        "dataforge.media.ASRStage@1",
        "dataforge.segmenters.ConversationSegmentStage@1",
        "dataforge.datasets.TrainingCandidateStage@1",
        "dataforge.datasets.DeterministicQAStage@1",
        "dataforge.datasets.DatasetSplitStage@1",
        "dataforge.datasets.DatasetExportStage@1",
    ),
}
_ALLOWED_OPTIONS = {
    "document_policy",
    "docling_artifacts",
    "ffmpeg",
    "ffprobe",
    "asr_model",
    "asr_device",
    "compute_type",
    "asr_language",
    "teacher_model_root",
    "teacher_model_id",
    "teacher_memory_mb",
    "source_language",
    "target_language",
}
_MAX_TASKS_PER_WORKER_RUN = 1000


def classify_retryable_failure(
    exc: BaseException, *, source_ingestion_boundary: bool
) -> bool:
    """Only the direct M3 source-lock path is retryable; DF108 alone is insufficient."""
    if not source_ingestion_boundary:
        return False
    from dataforge_workbench.connectors.errors import ConnectorError

    return (
        type(exc) is ConnectorError
        and exc.diagnostic_code == "DF108"
        and type(exc.__cause__) is RunLockBusyError
    )


class MultiworkerService:
    """M8 local-v1 submit, run, recover and account operations."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        state_db: str | Path | None = None,
        artifact_root: str | Path | None = None,
        owner_instance_id: str | None = None,
    ) -> None:
        from dataforge_workbench.cli.single_node import _require_initialized, workspace_paths

        self.root, self.state_path, self.artifact_path = workspace_paths(
            workspace, state_db=state_db, artifact_root=artifact_root
        )
        _require_initialized(self.root, self.state_path, self.artifact_path)
        self.store = LocalArtifactStore(self.artifact_path, create=False)
        self.repository = SQLiteMultiworkerRepository(self.state_path)
        self.owner_instance_id = owner_instance_id or str(uuid.uuid4())
        self.process_id = os.getpid()
        self.lock_root = self.root / ".dataforge" / "m8" / "task-locks"

    def close(self) -> None:
        self.repository.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def submit_source_profiles(
        self,
        materialization_ids: list[str] | tuple[str, ...],
        *,
        profile: str,
        teacher: str = "none",
        runtime_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if profile not in _PROFILE_STAGES:
            raise ValueError("unsupported M8 source profile")
        if teacher not in {"none", "nllb"}:
            raise ValueError("unsupported M8 teacher profile")
        if not materialization_ids:
            raise ValueError(
                "M8 submission requires at least one pinned materialization"
            )
        options = _normalize_runtime_options(profile, teacher, runtime_options or {})
        from dataforge_workbench.cli.single_node import _prepare_runtime

        pending: list[tuple[WorkerTaskSpec, dict[str, Any]]] = []
        for materialization_id in materialization_ids:
            materialization = self.repository.get_source_materialization(
                materialization_id
            )
            source_artifact = self.repository.get_artifact(materialization.artifact_id)
            source_ref = ArtifactRef(
                materialization.artifact_id, materialization.content_hash
            )
            try:
                validate_artifact(self.store, source_artifact, source_ref, "DF106")
            except ValueError as exc:
                raise MultiworkerError(
                    "DF026", "pinned source Artifact failed integrity validation"
                ) from exc
            args = _runtime_args(options)
            runtime_identity, _media_backend, _teacher_adapter = _prepare_runtime(
                profile,
                teacher,
                args,
                suffix=str(materialization.metadata.get("logical_suffix", "")),
            )
            projection = {
                "profile_id": profile,
                "profile_contract_version": "dataforge.single-node-profile.v1",
                "stages": list(_PROFILE_STAGES[profile])
                + (
                    [
                        "dataforge.teachers.TeacherRequestStage@1",
                        "dataforge.external.ExternalTeacherStage@1",
                    ]
                    if teacher == "nllb"
                    else []
                ),
                "teacher": teacher,
                "effective_config": {
                    "runtime_options": options,
                    "runtime_identity": runtime_identity,
                },
            }
            profile_hash = profile_identity_hash(projection)
            work_hash = source_work_identity_hash(
                source_asset_id=materialization.source_asset_id,
                source_content_hash=materialization.content_hash,
                profile_hash=profile_hash,
            )
            task_id = task_id_for(work_hash)
            spec = build_work_spec(
                work_identity_hash=work_hash,
                profile_identity_hash=profile_hash,
                profile_projection=projection,
                runtime_options=options,
                materialization=materialization,
            )
            pending.append(
                (
                    WorkerTaskSpec(
                        task_id=task_id,
                        task_kind=TaskKind.SOURCE_PROFILE,
                        work_identity_hash=work_hash,
                    ),
                    spec,
                )
            )

        task_ids = [item[0].task_id for item in pending]
        task_set = expected_task_set_hash(task_ids)
        submission_key = submission_key_for(task_set, "local-transient-v1")
        job_id = job_id_for(submission_key)
        existing_job = self.repository._connection.execute(
            "SELECT 1 FROM worker_jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        task_specs: list[WorkerTaskSpec] = []
        if existing_job is not None:
            old_by_id = {
                row["task_id"]: row for row in self.repository.list_tasks(job_id)
            }
            for task, _spec in pending:
                old = old_by_id.get(task.task_id)
                if old is None or old["work_identity_hash"] != task.work_identity_hash:
                    raise MultiworkerError(
                        "DF026", "resubmission differs from persisted task set"
                    )
                task_specs.append(
                    WorkerTaskSpec(
                        task_id=task.task_id,
                        task_kind=TaskKind(old["task_kind"]),
                        work_identity_hash=task.work_identity_hash,
                        work_spec_artifact_id=old["work_spec_artifact_id"],
                    )
                )
        else:
            for task, spec in pending:
                artifact, _ref = publish_work_spec(self.store, spec)
                self.repository.register_artifact(artifact)
                task_specs.append(
                    WorkerTaskSpec(
                        task_id=task.task_id,
                        task_kind=task.task_kind,
                        work_identity_hash=task.work_identity_hash,
                        work_spec_artifact_id=artifact.artifact_id,
                    )
                )
        registered_job, reused = self.repository.submit_tasks(task_specs)
        return {
            "job_id": registered_job,
            "reused": reused,
            "task_ids": sorted(task_ids),
        }

    def submit_review_replacements(
        self, review_ids: list[str] | tuple[str, ...]
    ) -> dict[str, Any]:
        if not review_ids or len(set(review_ids)) != len(review_ids):
            raise ValueError("M8 replacement submission requires unique review IDs")
        from dataforge_workbench.reviews import ReviewCoordinator
        from dataforge_workbench.reviews.replacement import repair_policy_id

        review = ReviewCoordinator(self.repository, self.store)
        tasks: list[WorkerTaskSpec] = []
        for review_id in review_ids:
            item = review.repository.get_item(review_id)
            if item.state != "DECIDED" or not item.decision_id:
                raise MultiworkerError(
                    "DF027", "replacement task requires an accepted decision"
                )
            context = self._review_context(review_id, item.decision_id)
            _review, stored, decision, _candidates, _qas, _evidence = context
            if decision.action != "EDIT" or stored.candidate_id != item.candidate_id:
                raise MultiworkerError(
                    "DF027", "replacement task is not an accepted EDIT"
                )
            work_hash = review_replacement_work_identity_hash(
                review_id=stored.review_id,
                decision_id=decision.decision_id,
                candidate_id=stored.candidate_id,
                candidate_content_hash=stored.candidate_artifact_hash,
                qa_result_id=stored.qa_result_id,
                qa_content_hash=stored.qa_artifact_hash,
                repair_policy_id=repair_policy_id(),
            )
            tasks.append(
                WorkerTaskSpec(
                    task_id=task_id_for(work_hash),
                    task_kind=TaskKind.REVIEW_REPLACEMENT,
                    work_identity_hash=work_hash,
                    review_id=stored.review_id,
                    decision_id=decision.decision_id,
                )
            )
        job_id, reused = self.repository.submit_tasks(tasks)
        return {
            "job_id": job_id,
            "reused": reused,
            "task_ids": sorted(task.task_id for task in tasks),
        }

    def run_available(self, job_id: str, *, max_tasks: int = 1) -> dict[str, Any]:
        if (
            not isinstance(max_tasks, int)
            or isinstance(max_tasks, bool)
            or not 1 <= max_tasks <= _MAX_TASKS_PER_WORKER_RUN
        ):
            raise ValueError("max_tasks must be between 1 and 1000")
        completed: list[dict[str, str]] = []
        after_task_id = None
        while len(completed) < max_tasks:
            rows = self.repository.list_tasks_page(
                job_id, after_task_id=after_task_id, limit=100
            )
            if not rows:
                break
            for row in rows:
                if len(completed) >= max_tasks:
                    break
                if row["state"] not in (TaskState.PENDING.value, TaskState.RETRYABLE.value):
                    continue
                lock = self._task_lock(job_id, row["task_id"])
                try:
                    lock.acquire()
                except RunLockBusyError:
                    continue
                try:
                    try:
                        claim = self.repository.claim_task(
                            job_id,
                            row["task_id"],
                            owner_instance_id=self.owner_instance_id,
                            process_id=self.process_id,
                        )
                    except ClaimConflict:
                        continue
                    try:
                        result_artifact_id = self._execute_claim(claim)
                    except Exception as exc:  # noqa: BLE001 - persist deterministic task outcome
                        code = _safe_failure_code(exc)
                        state = self.repository.fail_task(
                            claim,
                            diagnostic_code=code,
                            failure=exc,
                            source_ingestion_boundary=(
                                claim.task_kind is TaskKind.SOURCE_PROFILE
                            ),
                        )
                        completed.append(
                            {
                                "task_id": claim.task_id,
                                "state": state.value,
                                "diagnostic_code": code,
                            }
                        )
                        continue
                    succeeded = self.repository.complete_task(
                        claim, result_artifact_id=result_artifact_id, store=self.store
                    )
                    completed.append(
                        {
                            "task_id": claim.task_id,
                            "state": "SUCCEEDED" if succeeded else "STALE",
                            "diagnostic_code": "" if succeeded else "DF022",
                        }
                    )
                finally:
                    lock.release()
            after_task_id = rows[-1]["task_id"]
        snapshot = self.repository.get_job(job_id)
        return {
            "job_id": job_id,
            "job_state": snapshot.state.value,
            "state_version": snapshot.state_version,
            "counts": snapshot.counts,
            "completed_this_process": completed,
        }

    def recover_interrupted(self, job_id: str) -> dict[str, Any]:
        recovered: list[str] = []
        after_task_id = None
        while True:
            rows = self.repository.list_tasks_page(
                job_id, after_task_id=after_task_id, limit=100
            )
            if not rows:
                break
            for row in rows:
                if row["state"] != TaskState.RUNNING.value:
                    continue
                lock = self._task_lock(job_id, row["task_id"])
                try:
                    lock.acquire()
                except RunLockBusyError:
                    continue
                try:
                    if self.repository.recover_interrupted_task(
                        job_id, row["task_id"], safety_lock=lock
                    ):
                        recovered.append(row["task_id"])
                finally:
                    lock.release()
            after_task_id = rows[-1]["task_id"]
        snapshot = self.repository.get_job(job_id)
        return {
            "job_id": job_id,
            "job_state": snapshot.state.value,
            "recovered_task_ids": recovered,
        }

    def cancel(self, job_id: str) -> dict[str, Any]:
        snapshot = self.repository.cancel_job(job_id)
        return {
            "job_id": job_id,
            "state": snapshot.state.value,
            "state_version": snapshot.state_version,
            "counts": snapshot.counts,
        }

    def status(self, job_id: str) -> dict[str, Any]:
        snapshot = self.repository.get_job(job_id)
        return {
            "job_id": job_id,
            "state": snapshot.state.value,
            "state_version": snapshot.state_version,
            "expected_task_count": snapshot.expected_task_count,
            "expected_task_set_hash": snapshot.expected_task_set_hash,
            "retry_policy_id": snapshot.retry_policy_id,
            "counts": snapshot.counts,
            "metrics": self.repository.metrics(job_id),
        }

    def desktop_job_detail(self, job_id: str, *, task_limit: int = 100) -> dict[str, Any]:
        """Bounded additive read model for the Desktop job surface."""
        if not 1 <= task_limit <= 100:
            raise ValueError("desktop task detail limit is outside its fixed bound")
        result = self.status(job_id)
        rows = self.repository.list_tasks_page(job_id, limit=task_limit + 1)
        result["tasks_truncated"] = len(rows) > task_limit
        result["tasks"] = [
            {
                "task_id": detail["task_id"],
                "task_kind": detail["task_kind"],
                "state": detail["state"],
                "state_version": detail["state_version"],
                "attempt_count": detail["attempt_count"],
                "attempt_outcomes": detail["attempt_outcomes"],
                "run_id": detail["run_id"],
                "diagnostic_code": detail["diagnostic_code"],
            }
            for detail in self.repository.get_task_statuses(job_id, [row["task_id"] for row in rows[:task_limit]])
        ]
        return result

    def desktop_recent_jobs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """Newest-first bounded job summaries backed by canonical M8 rows."""
        if not 1 <= limit <= 20:
            raise ValueError("desktop job summary limit is outside its fixed bound")
        results: list[dict[str, Any]] = []
        for row in self.repository.list_jobs_page(limit=limit):
            detail = self.desktop_job_detail(str(row["job_id"]), task_limit=20)
            detail["created_at"] = row["created_at"]
            detail["updated_at"] = row["updated_at"]
            results.append(detail)
        return results

    def _execute_claim(self, claim: WorkerClaim) -> str:
        if claim.task_kind is TaskKind.SOURCE_PROFILE:
            return self._run_source_profile(claim)
        if claim.task_kind is TaskKind.REVIEW_REPLACEMENT:
            return self._run_review_replacement(claim)
        raise MultiworkerError("DF027", "unsupported M8 task kind")

    def _review_context(self, review_id: str, decision_id: str):
        """Reconstruct the existing Review/Repair contract from durable rows and Artifacts."""
        from dataforge_workbench.datasets.common import (
            canonical_bytes,
            iter_jsonl,
            validate_artifact,
        )
        from dataforge_workbench.datasets.models import (
            QAResultArtifact,
            TrainingCandidateArtifact,
        )
        from dataforge_workbench.datasets.wire import candidate_from_dict, qa_from_dict
        from dataforge_workbench.domain.review import ReviewAction
        from dataforge_workbench.reviews import ReviewCoordinator
        from dataforge_workbench.reviews.models import DecisionEvidenceArtifact
        from dataforge_workbench.reviews.wire import evidence_from_dict, qa_identity

        review = ReviewCoordinator(self.repository, self.store)
        item = review.repository.get_item(review_id)
        decision = review.repository.decision(decision_id)
        if (
            item.state != "DECIDED"
            or item.decision_id != decision_id
            or decision.review_id != review_id
            or decision.action != ReviewAction.EDIT.value
            or decision.candidate_id != item.candidate_id
            or decision.qa_result_id != item.qa_result_id
            or item.decision_evidence_artifact_id
            != decision.decision_evidence_artifact_id
            or item.decision_evidence_artifact_hash
            != decision.decision_evidence_artifact_hash
        ):
            raise MultiworkerError(
                "DF027", "durable Review/Repair binding is inconsistent"
            )

        candidate_artifact = self.repository.get_artifact(item.candidate_artifact_id)
        candidate_ref = ArtifactRef(
            item.candidate_artifact_id, item.candidate_artifact_hash
        )
        qa_artifact = self.repository.get_artifact(item.qa_artifact_id)
        qa_ref = ArtifactRef(item.qa_artifact_id, item.qa_artifact_hash)
        evidence_artifact = self.repository.get_artifact(
            decision.decision_evidence_artifact_id
        )
        evidence_ref = ArtifactRef(
            decision.decision_evidence_artifact_id,
            decision.decision_evidence_artifact_hash,
        )
        for artifact, ref, schema in (
            (candidate_artifact, candidate_ref, "dataforge.training-candidate.ndjson"),
            (qa_artifact, qa_ref, "dataforge.qa-result.ndjson"),
            (
                evidence_artifact,
                evidence_ref,
                "dataforge.review-decision-evidence.ndjson",
            ),
        ):
            try:
                validate_artifact(self.store, artifact, ref, "DF027")
            except ValueError as exc:
                raise MultiworkerError(
                    "DF027", "pinned Review/Repair Artifact failed integrity validation"
                ) from exc
            if artifact.schema_id != schema or artifact.schema_version != "1":
                raise MultiworkerError(
                    "DF027", "pinned Review/Repair Artifact schema is invalid"
                )

        candidate_count = candidate_artifact.metadata.get("candidate_count")
        qa_count = qa_artifact.metadata.get(
            "candidate", qa_artifact.metadata.get("candidate_count")
        )
        if (
            not isinstance(candidate_count, int)
            or isinstance(candidate_count, bool)
            or candidate_count < 1
            or not isinstance(qa_count, int)
            or isinstance(qa_count, bool)
            or qa_count != candidate_count
        ):
            raise MultiworkerError(
                "DF027", "Review/Repair Artifact row counts are invalid"
            )
        candidate = None
        candidate_rows = 0
        with self.store.open(candidate_ref) as stream:
            for raw in iter_jsonl(stream):
                row = candidate_from_dict(raw)
                if row.candidate_id == item.candidate_id:
                    candidate = row
                    candidate_rows += 1
        if candidate_rows != 1 or candidate is None:
            raise MultiworkerError(
                "DF027", "reviewed Candidate row is missing or duplicated"
            )

        qa = None
        qa_rows = 0
        qa_counts = {"ACCEPT": 0, "REJECT": 0, "SUSPICIOUS": 0}
        with self.store.open(qa_ref) as stream:
            for raw in iter_jsonl(stream):
                row = qa_from_dict(raw)
                if row.qa_result_id != qa_identity(row) or row.status not in qa_counts:
                    raise MultiworkerError("DF027", "original QA identity is invalid")
                qa_counts[row.status] += 1
                qa_rows += 1
                if row.candidate_id == item.candidate_id:
                    qa = row
        if (
            qa_rows != candidate_count
            or qa is None
            or qa.qa_result_id != item.qa_result_id
            or qa.candidate_id != candidate.candidate_id
            or qa.source_record_id != candidate.source_record_id
            or qa.source_group_id != candidate.source_group_id
            or item.qa_status != qa.status
        ):
            raise MultiworkerError(
                "DF027", "reviewed Candidate and QA relation is invalid"
            )

        matched_evidence = None
        evidence_count = 0
        with self.store.open(evidence_ref) as stream:
            for raw in iter_jsonl(stream):
                row = evidence_from_dict(raw)
                evidence_count += 1
                if row.decision_id == decision_id:
                    if matched_evidence is not None:
                        raise MultiworkerError(
                            "DF027", "DecisionEvidence row is duplicated"
                        )
                    matched_evidence = row
        if (
            matched_evidence is None
            or matched_evidence.action is not ReviewAction.EDIT
            or matched_evidence.review_id != review_id
            or matched_evidence.candidate_id != item.candidate_id
            or matched_evidence.qa_result_id != item.qa_result_id
            or matched_evidence.decision_id != decision.semantic_hash
            or matched_evidence.expected_item_version != decision.expected_item_version
            or matched_evidence.reason_codes != decision.reason_codes
            or decision.edit_value_hash
            != hashlib.sha256(canonical_bytes(matched_evidence.edit_value)).hexdigest()
        ):
            raise MultiworkerError(
                "DF027", "DecisionEvidence does not match accepted review state"
            )

        record_id = candidate_artifact.provenance.get("record_artifact_id")
        record_hash = candidate_artifact.provenance.get("record_artifact_hash")
        if not isinstance(record_id, str) or not isinstance(record_hash, str):
            raise MultiworkerError(
                "DF027", "Candidate source Record binding is missing"
            )
        record_artifact = self.repository.get_artifact(record_id)
        if record_artifact.content_hash != record_hash:
            raise MultiworkerError(
                "DF027", "Candidate source Record binding is invalid"
            )
        teacher_artifact = None
        teacher_id = candidate_artifact.provenance.get("teacher_result_artifact_id")
        teacher_hash = candidate_artifact.provenance.get("teacher_result_artifact_hash")
        if teacher_id is not None:
            teacher_artifact = self.repository.get_artifact(teacher_id)
            if teacher_artifact.content_hash != teacher_hash:
                raise MultiworkerError(
                    "DF027", "Candidate TeacherResult binding is invalid"
                )
        elif teacher_hash is not None:
            raise MultiworkerError(
                "DF027", "Candidate TeacherResult binding is invalid"
            )
        candidates = TrainingCandidateArtifact(
            candidate_artifact,
            candidate_ref,
            candidate_count,
            str(candidate_artifact.metadata.get("mode")),
            record_artifact,
            teacher_artifact,
        )
        qa_results = QAResultArtifact(
            qa_artifact,
            qa_ref,
            qa_count,
            qa_counts["ACCEPT"],
            qa_counts["REJECT"],
            qa_counts["SUSPICIOUS"],
        )
        selection_artifact = self.repository.get_artifact(item.selection_artifact_id)
        decision_evidence = DecisionEvidenceArtifact(
            evidence_artifact,
            evidence_ref,
            evidence_count,
            decision.review_package_id,
            selection_artifact,
            candidate_artifact,
            qa_artifact,
        )
        return review, item, decision, candidates, qa_results, decision_evidence

    def _run_source_profile(self, claim: WorkerClaim) -> str:
        if claim.work_spec_artifact_id is None:
            raise MultiworkerError("DF027", "source task lacks its pinned work-spec")
        work_spec_artifact = self.repository.get_artifact(claim.work_spec_artifact_id)
        spec = read_work_spec(
            self.store,
            work_spec_artifact,
            expected_artifact_id=claim.work_spec_artifact_id,
        )
        task = self.repository.get_task(claim.job_id, claim.task_id)
        if spec["work_identity_hash"] != task["work_identity_hash"]:
            raise MultiworkerError(
                "DF027", "work-spec identity differs from scheduler row"
            )
        profile_projection = spec["profile_projection"]
        options = _normalize_runtime_options(
            str(profile_projection.get("profile_id")),
            str(profile_projection.get("teacher")),
            spec["runtime_options"],
        )
        source = spec["source"]
        physical = spec["physical_binding"]
        materialization = self.repository.get_source_materialization(
            physical["materialization_id"]
        )
        if (
            materialization.source_asset_id != source["source_asset_id"]
            or materialization.content_hash != source["source_content_hash"]
            or materialization.artifact_id != physical["source_artifact_id"]
            or materialization.content_hash != physical["source_artifact_hash"]
        ):
            raise MultiworkerError("DF027", "pinned M3 source binding changed")
        source_artifact = self.repository.get_artifact(materialization.artifact_id)
        source_ref = ArtifactRef(
            materialization.artifact_id, materialization.content_hash
        )
        try:
            validate_artifact(self.store, source_artifact, source_ref, "DF106")
        except ValueError as exc:
            raise MultiworkerError(
                "DF027", "pinned source Artifact failed integrity validation"
            ) from exc

        from dataforge_workbench.cli.single_node import (
            _execute_pipeline,
            _identity_hash,
            _pipeline_identity,
            _prepare_runtime,
        )

        args = _runtime_args(options)
        profile = str(profile_projection["profile_id"])
        teacher = str(profile_projection["teacher"])
        runtime_identity, media_backend, nllb_adapter = _prepare_runtime(
            profile,
            teacher,
            args,
            suffix=str(materialization.metadata.get("logical_suffix", "")),
        )
        recomputed_projection = _profile_projection(
            profile, teacher, options, runtime_identity
        )
        recomputed_hash = profile_identity_hash(recomputed_projection)
        if (
            recomputed_projection != profile_projection
            or recomputed_hash != spec["profile_identity_hash"]
        ):
            raise MultiworkerError(
                "DF027", "M8 runtime no longer matches pinned profile identity"
            )
        work_hash = source_work_identity_hash(
            source_asset_id=materialization.source_asset_id,
            source_content_hash=materialization.content_hash,
            profile_hash=recomputed_hash,
        )
        if work_hash != task["work_identity_hash"]:
            raise MultiworkerError("DF027", "M8 work identity failed reconstruction")
        asset = SourceAsset(
            id=materialization.source_asset_id,
            kind=materialization.connector_kind,
            source_locator=materialization.source_locator,
            source_version=materialization.source_version,
            content_hash=materialization.content_hash,
            metadata=materialization.metadata,
            provenance=materialization.provenance,
        )
        options_hash = _identity_hash(
            {"runtime_identity": runtime_identity, "runtime_options": options}
        )
        pipeline_name = _pipeline_identity(profile, teacher, asset.id, options_hash)
        if claim.resumed_run_id is not None:
            run_id = claim.resumed_run_id
            old_run = self.repository.get_run(run_id)
            if old_run.state is RunState.SUCCEEDED:
                manifest_id = _succeeded_manifest_id(
                    self.repository, self.store, run_id
                )
                if manifest_id is not None:
                    self.repository.set_attempt_run_id(claim, run_id)
                    return manifest_id
                raise MultiworkerError(
                    "DF027", "succeeded M1 run has no verified manifest"
                )
            if old_run.state is RunState.RUNNING:
                self.repository.interrupt_running_stages(run_id)
            else:
                run_id = f"m8-run:{uuid.uuid4().hex}"
                self.repository.create_run(run_id, pipeline_name)
        else:
            run_id = f"m8-run:{uuid.uuid4().hex}"
            self.repository.create_run(run_id, pipeline_name)
        self.repository.set_attempt_run_id(claim, run_id)
        try:
            manifest = _execute_pipeline(
                profile=profile,
                teacher=teacher,
                pipeline_name=pipeline_name,
                run_id=run_id,
                asset=asset,
                source_artifact=source_artifact,
                source_ref=source_ref,
                state=self.repository,
                store=self.store,
                args=args,
                media_backend=media_backend,
                nllb_adapter=nllb_adapter,
            )
        except Exception as exc:
            if not isinstance(exc, StateError):
                try:
                    self.repository.mark_run_failed(run_id)
                except StateError:
                    pass
            raise
        return manifest.artifact.artifact_id

    def _run_review_replacement(self, claim: WorkerClaim) -> str:
        if not claim.review_id or not claim.decision_id:
            raise MultiworkerError(
                "DF027", "replacement task lacks its durable review binding"
            )
        from dataforge_workbench.cli.single_node import _restore_outputs, _run_stage
        from dataforge_workbench.datasets import DeterministicQAStage
        from dataforge_workbench.datasets.common import iter_jsonl
        from dataforge_workbench.datasets.models import (
            QAResultArtifact,
            TrainingCandidateArtifact,
            TrainingRecordArtifact,
        )
        from dataforge_workbench.datasets.wire import accepted_from_dict, qa_from_dict
        from dataforge_workbench.executors._coordinator import StageCommitCoordinator
        from dataforge_workbench.reviews import (
            ReplacementCandidateInput,
            ReplacementCandidateStage,
        )
        from dataforge_workbench.reviews.models import ReplacementCandidateArtifact
        from dataforge_workbench.reviews.replacement import repair_policy_id
        from dataforge_workbench.reviews.wire import qa_identity

        review, item, decision, candidates, qa_results, evidence = self._review_context(
            claim.review_id, claim.decision_id
        )
        task = self.repository.get_task(claim.job_id, claim.task_id)
        expected_identity = review_replacement_work_identity_hash(
            review_id=item.review_id,
            decision_id=decision.decision_id,
            candidate_id=item.candidate_id,
            candidate_content_hash=item.candidate_artifact_hash,
            qa_result_id=item.qa_result_id,
            qa_content_hash=item.qa_artifact_hash,
            repair_policy_id=repair_policy_id(),
        )
        if task["work_identity_hash"] != expected_identity:
            raise MultiworkerError(
                "DF027",
                "replacement task identity differs from accepted review evidence",
            )

        pipeline_name = f"dataforge-m8-review-replacement-v1:{claim.task_id}"
        run_id = claim.resumed_run_id
        run = self.repository.get_run(run_id) if run_id is not None else None
        if run is None or run.state is RunState.FAILED:
            run_id = f"m8-run:{uuid.uuid4().hex}"
            run = self.repository.create_run(run_id, pipeline_name)
        elif run.pipeline_name != pipeline_name:
            raise MultiworkerError(
                "DF027", "recovered M1 run belongs to another replacement task"
            )
        elif run.state is RunState.RUNNING:
            self.repository.interrupt_running_stages(run_id)
        self.repository.set_attempt_run_id(claim, run_id)

        replacement_stage = ReplacementCandidateStage(self.store)
        replacement_input = ReplacementCandidateInput(candidates, qa_results, evidence)
        replacement_candidate_input = None
        qa_stage = DeterministicQAStage(self.store)
        replacement = None
        qa_full = None
        accepted_full = None

        # If M1 already committed the full run but M8 completion did not, restore
        # the two immutable stage outputs directly. A damaged terminal run is
        # preserved; the retry creates a new M1 run instead of repairing it.
        if run.state is RunState.SUCCEEDED:
            try:
                replacement_execution = self.repository.latest_stage_execution(
                    run_id, 0
                )
                qa_execution = self.repository.latest_stage_execution(run_id, 1)
                if (
                    replacement_execution is None
                    or qa_execution is None
                    or replacement_execution.state.value != "SUCCEEDED"
                    or qa_execution.state.value != "SUCCEEDED"
                ):
                    raise StateError("succeeded M1 review run lacks required stages")
                replacement_refs = self.repository.get_stage_outputs(
                    replacement_execution.stage_execution_id
                )
                qa_refs = self.repository.get_stage_outputs(
                    qa_execution.stage_execution_id
                )
                replacement = _restore_outputs(
                    replacement_stage,
                    replacement_refs,
                    replacement_input,
                    item.candidate_id,
                    self.repository,
                    self.store,
                )[0]
                replacement_candidate_input = TrainingCandidateArtifact(
                    replacement.artifact,
                    replacement.ref,
                    replacement.replacement_count,
                    candidates.mode,
                    candidates.record_artifact,
                    candidates.teacher_result_artifact,
                )
                qa_outputs = _restore_outputs(
                    qa_stage,
                    qa_refs,
                    replacement_candidate_input,
                    item.candidate_id,
                    self.repository,
                    self.store,
                )
                qa_full = next(
                    (
                        value
                        for value in qa_outputs
                        if isinstance(value, QAResultArtifact)
                    ),
                    None,
                )
                accepted_full = next(
                    (
                        value
                        for value in qa_outputs
                        if isinstance(value, TrainingRecordArtifact)
                    ),
                    None,
                )
                if qa_full is None or accepted_full is None:
                    raise StateError("succeeded M1 review run has invalid QA outputs")
            except (OSError, StateError, ValueError, TypeError, KeyError):
                run_id = f"m8-run:{uuid.uuid4().hex}"
                run = self.repository.create_run(run_id, pipeline_name)
                self.repository.set_attempt_run_id(claim, run_id)

        if run.state is not RunState.SUCCEEDED:
            self.repository.set_attempt_run_id(claim, run_id)
            stage_coordinator = StageCommitCoordinator(self.repository, self.store)
            try:
                replacement = _run_stage(
                    replacement_stage,
                    replacement_input,
                    index=0,
                    run_id=run_id,
                    pipeline_name=pipeline_name,
                    source_asset_id=item.candidate_id,
                    state=self.repository,
                    store=self.store,
                    coordinator=stage_coordinator,
                )[0]
                if not isinstance(replacement, ReplacementCandidateArtifact):
                    raise MultiworkerError(
                        "DF027", "ReplacementCandidateStage output is invalid"
                    )
                replacement_candidate_input = TrainingCandidateArtifact(
                    replacement.artifact,
                    replacement.ref,
                    replacement.replacement_count,
                    candidates.mode,
                    candidates.record_artifact,
                    candidates.teacher_result_artifact,
                )
                qa_outputs = _run_stage(
                    qa_stage,
                    replacement_candidate_input,
                    index=1,
                    run_id=run_id,
                    pipeline_name=pipeline_name,
                    source_asset_id=item.candidate_id,
                    state=self.repository,
                    store=self.store,
                    coordinator=stage_coordinator,
                )
                qa_full = next(
                    (
                        value
                        for value in qa_outputs
                        if isinstance(value, QAResultArtifact)
                    ),
                    None,
                )
                accepted_full = next(
                    (
                        value
                        for value in qa_outputs
                        if isinstance(value, TrainingRecordArtifact)
                    ),
                    None,
                )
                if qa_full is None or accepted_full is None:
                    raise MultiworkerError(
                        "DF027", "DeterministicQAStage outputs are incomplete"
                    )
                stage_coordinator.mark_run_succeeded(run_id, (0, 1))
            except Exception as exc:
                try:
                    current_run = self.repository.get_run(run_id)
                    if current_run.state is RunState.RUNNING:
                        self.repository.mark_run_failed(run_id)
                except StateError:
                    pass
                if isinstance(exc, MultiworkerError):
                    raise
                raise

        if (
            not isinstance(replacement, ReplacementCandidateArtifact)
            or replacement_candidate_input is None
            or qa_full is None
            or accepted_full is None
        ):
            raise MultiworkerError(
                "DF027", "replacement recovery outputs are incomplete"
            )
        linked = review.link_replacement(
            item.review_id,
            replacement,
            expected_version=review.repository.get_item(item.review_id).version,
            decision_id=decision.decision_id,
            actor_ref=f"m8-worker:{claim.owner_instance_id}",
        )

        qa_line: bytes | None = None
        qa_result = None
        qa_count = 0
        with self.store.open(qa_full.ref) as stream:
            for raw in stream:
                qa_count += 1
                row = qa_from_dict(next(iter_jsonl((raw,))))
                if row.qa_result_id != qa_identity(row):
                    raise MultiworkerError(
                        "DF027", "DeterministicQAStage produced an invalid QA identity"
                    )
                if row.candidate_id == linked.replacement_candidate_id:
                    if qa_line is not None:
                        raise MultiworkerError(
                            "DF027", "replacement QA row is duplicated"
                        )
                    qa_line = raw
                    qa_result = row
        if (
            qa_count != replacement.replacement_count
            or qa_line is None
            or qa_result is None
        ):
            raise MultiworkerError("DF027", "replacement QA output is incomplete")

        accepted_line: bytes | None = None
        with self.store.open(accepted_full.ref) as stream:
            for raw in stream:
                accepted = accepted_from_dict(next(iter_jsonl((raw,))))
                if accepted.candidate_id == linked.replacement_candidate_id:
                    if accepted_line is not None:
                        raise MultiworkerError(
                            "DF027", "replacement accepted row is duplicated"
                        )
                    accepted_line = raw
        if (qa_result.status == "ACCEPT") != (accepted_line is not None):
            raise MultiworkerError("DF027", "QA and accepted-training outputs disagree")

        qa_metadata = {
            "candidate": 1,
            "accepted": int(qa_result.status == "ACCEPT"),
            "rejected": int(qa_result.status == "REJECT"),
            "suspicious": int(qa_result.status == "SUSPICIOUS"),
            "qa_policy_id": qa_full.artifact.metadata["qa_policy_id"],
        }
        qa_provenance = dict(qa_full.artifact.provenance)
        qa_provenance.update(
            candidate_artifact_id=replacement.artifact.artifact_id,
            candidate_artifact_hash=replacement.ref.content_hash,
            candidate_count=1,
            rejected_count=qa_metadata["rejected"],
            suspicious_count=qa_metadata["suspicious"],
            qa_policy_id=qa_metadata["qa_policy_id"],
        )
        projected_qa_artifact, projected_qa_ref = _publish_review_projection(
            self.store,
            self.repository,
            kind="qa",
            parent_artifact=qa_full.artifact,
            parent_ref=qa_full.ref,
            review_id=item.review_id,
            decision_id=decision.decision_id,
            candidate_id=linked.replacement_candidate_id,
            line=qa_line,
            schema_id="dataforge.qa-result.ndjson",
            metadata=qa_metadata,
            provenance=qa_provenance,
        )
        qa_projection = QAResultArtifact(
            projected_qa_artifact,
            projected_qa_ref,
            1,
            qa_metadata["accepted"],
            qa_metadata["rejected"],
            qa_metadata["suspicious"],
        )

        training_provenance = dict(accepted_full.artifact.provenance)
        training_provenance.update(
            candidate_artifact_id=replacement.artifact.artifact_id,
            candidate_artifact_hash=replacement.ref.content_hash,
            qa_result_artifact_id=projected_qa_ref.artifact_id,
            qa_result_artifact_hash=projected_qa_ref.content_hash,
        )
        projected_training_artifact, projected_training_ref = (
            _publish_review_projection(
                self.store,
                self.repository,
                kind="training-record",
                parent_artifact=accepted_full.artifact,
                parent_ref=accepted_full.ref,
                review_id=item.review_id,
                decision_id=decision.decision_id,
                candidate_id=linked.replacement_candidate_id,
                line=accepted_line,
                schema_id="dataforge.training-record.ndjson",
                metadata={"record_count": int(accepted_line is not None)},
                provenance=training_provenance,
            )
        )
        training_projection = TrainingRecordArtifact(
            projected_training_artifact,
            projected_training_ref,
            int(accepted_line is not None),
            replacement.artifact,
            projected_qa_artifact,
        )
        latest = review.repository.get_item(item.review_id)
        review.link_reqa(
            item.review_id,
            qa_projection,
            replacement_candidate_id=linked.replacement_candidate_id,
            expected_version=latest.version,
            decision_id=decision.decision_id,
            accepted_training=training_projection,
            actor_ref=f"m8-worker:{claim.owner_instance_id}",
        )
        return projected_qa_artifact.artifact_id

    def _task_lock(self, job_id: str, task_id: str) -> LocalFileLock:
        key = hashlib.sha256(f"{job_id}\0{task_id}".encode()).hexdigest()
        return LocalFileLock(self.lock_root / f"{key}.lock", timeout=0)


def _normalize_runtime_options(
    profile: str, teacher: str, supplied: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(supplied, dict) or set(supplied) - _ALLOWED_OPTIONS:
        raise ValueError("M8 runtime options contain unsupported fields")
    options: dict[str, Any] = {}
    if profile in {"text", "document"}:
        options.update(
            {
                "document_policy": supplied.get(
                    "document_policy", "docling_then_unstructured"
                ),
                "docling_artifacts": supplied.get("docling_artifacts"),
            }
        )
    if profile == "media":
        options.update(
            {
                "ffmpeg": supplied.get("ffmpeg", "ffmpeg"),
                "ffprobe": supplied.get("ffprobe", "ffprobe"),
                "asr_model": supplied.get("asr_model"),
                "asr_device": supplied.get("asr_device", "cpu"),
                "compute_type": supplied.get("compute_type", "int8"),
                "asr_language": supplied.get("asr_language"),
            }
        )
    if teacher == "nllb":
        options.update(
            {
                "teacher_model_root": supplied.get("teacher_model_root"),
                "teacher_model_id": supplied.get(
                    "teacher_model_id", "facebook/nllb-200-distilled-600M"
                ),
                "teacher_memory_mb": supplied.get("teacher_memory_mb", 4096),
                "source_language": supplied.get("source_language"),
                "target_language": supplied.get("target_language"),
            }
        )
    for name, value in options.items():
        if name.endswith("_mb"):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"M8 option {name} is invalid")
        elif value is not None and not isinstance(value, str):
            raise ValueError(f"M8 option {name} is invalid")
    if options.get("asr_device") not in (None, "cpu", "cuda"):
        raise ValueError("M8 ASR device is invalid")
    if options.get("document_policy") not in (
        None,
        "docling",
        "unstructured",
        "docling_then_unstructured",
    ):
        raise ValueError("M8 document policy is invalid")
    if teacher == "nllb" and not all(
        options.get(name)
        for name in ("teacher_model_root", "source_language", "target_language")
    ):
        raise ValueError("M8 NLLB profile requires a local model and language pair")
    if profile == "media" and not options.get("asr_model"):
        raise ValueError("M8 media profile requires a provisioned local ASR model")
    return options


def _runtime_args(options: dict[str, Any]) -> Namespace:
    values = {
        "document_policy": "docling_then_unstructured",
        "docling_artifacts": None,
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffprobe",
        "asr_model": None,
        "asr_device": "cpu",
        "compute_type": "int8",
        "asr_language": None,
        "teacher_model_root": None,
        "teacher_model_id": "facebook/nllb-200-distilled-600M",
        "teacher_memory_mb": 4096,
        "source_language": None,
        "target_language": None,
    }
    values.update(options)
    return Namespace(**values)


def _profile_projection(
    profile: str,
    teacher: str,
    options: dict[str, Any],
    runtime_identity: dict[str, Any],
) -> dict[str, Any]:
    stages = list(_PROFILE_STAGES[profile])
    if teacher == "nllb":
        stages.extend(
            [
                "dataforge.teachers.TeacherRequestStage@1",
                "dataforge.external.ExternalTeacherStage@1",
            ]
        )
    return {
        "profile_id": profile,
        "profile_contract_version": "dataforge.single-node-profile.v1",
        "stages": stages,
        "teacher": teacher,
        "effective_config": {
            "runtime_options": options,
            "runtime_identity": runtime_identity,
        },
    }


def _safe_failure_code(exc: BaseException) -> str:
    code = getattr(exc, "diagnostic_code", None) or getattr(exc, "code", None)
    if (
        isinstance(code, str)
        and len(code) == 5
        and code.startswith("DF")
        and code[2:].isdigit()
    ):
        from dataforge_workbench.diagnostics.catalog import CATALOG

        if code in CATALOG:
            return code
    if isinstance(exc, MultiworkerError):
        return exc.diagnostic_code
    return "DF025"


def _publish_review_projection(
    store: LocalArtifactStore,
    repository: SQLiteMultiworkerRepository,
    *,
    kind: str,
    parent_artifact: Any,
    parent_ref: ArtifactRef,
    review_id: str,
    decision_id: str,
    candidate_id: str,
    line: bytes | None,
    schema_id: str,
    metadata: dict[str, Any],
    provenance: dict[str, Any],
):
    """Persist one bounded projection of genuine M7 outputs for one ReviewItem."""
    from dataforge_workbench.datasets.common import digest_id
    from dataforge_workbench.domain.artifact import Artifact

    if kind not in {"qa", "training-record"} or (
        line is not None and not line.endswith(b"\n")
    ):
        raise MultiworkerError("DF027", "review output projection is invalid")
    identity = {
        "schema": "dataforge.m8.review-output-projection.v1",
        "kind": kind,
        "parent_artifact_id": parent_artifact.artifact_id,
        "parent_artifact_hash": parent_ref.content_hash,
        "review_id": review_id,
        "decision_id": decision_id,
        "candidate_id": candidate_id,
        "output_schema": schema_id,
    }
    artifact_id = digest_id("m8-review-projection", identity)
    stage_signature = digest_id("m8-review-projection-signature", identity)
    temp = store.put_temp()
    try:
        if line is not None:
            temp.write(line)
        temp.close()
        ref = store.publish_atomic(temp, artifact_id=artifact_id)
    except Exception:
        try:
            temp.close()
        except (OSError, ValueError):
            pass
        raise
    artifact = Artifact(
        artifact_id=ref.artifact_id,
        content_hash=ref.content_hash,
        size_bytes=store.stat(ref).size_bytes,
        media_type="application/x-ndjson",
        schema_id=schema_id,
        schema_version="1",
        producer_stage_signature=stage_signature,
        source_asset_id=parent_artifact.source_asset_id,
        metadata=metadata,
        provenance=provenance,
    )
    repository.register_artifact(artifact)
    return artifact, ref


def _succeeded_manifest_id(
    repository: SQLiteMultiworkerRepository, store: LocalArtifactStore, run_id: str
) -> str | None:
    from dataforge_workbench.datasets.models import DatasetManifest
    from dataforge_workbench.datasets.verify import verify_dataset_manifest

    attempts = repository.list_stage_executions(run_id)
    successes = [
        item
        for item in attempts
        if item.stage_class == "dataforge.datasets.DatasetExportStage"
        and item.state.value == "SUCCEEDED"
    ]
    if not successes:
        return None
    final = max(successes, key=lambda item: (item.stage_index, item.attempt))
    refs = repository.get_stage_outputs(final.stage_execution_id)
    manifest_ref = next(
        (
            ref
            for ref in refs
            if repository.get_artifact(ref.artifact_id).schema_id
            == "dataforge.dataset-manifest.json"
        ),
        None,
    )
    if manifest_ref is None:
        return None
    artifact = repository.get_artifact(manifest_ref.artifact_id)
    if (
        artifact.content_hash != manifest_ref.content_hash
        or not store.exists(manifest_ref)
        or store.hash(manifest_ref) != manifest_ref.content_hash
    ):
        raise MultiworkerError(
            "DF027", "published M1 manifest failed recovery verification"
        )
    import json

    with store.open(manifest_ref) as stream:
        manifest = DatasetManifest(**json.load(stream))
    from dataforge_workbench.datasets.models import DatasetManifestArtifact

    wrapped = DatasetManifestArtifact(artifact, manifest_ref, manifest)
    if not verify_dataset_manifest(store, wrapped).ok:
        raise MultiworkerError("DF027", "M1 manifest failed recovery verification")
    return artifact.artifact_id
