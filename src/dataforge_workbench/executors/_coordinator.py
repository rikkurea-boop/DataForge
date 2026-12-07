from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.cache.sqlite import SQLiteStageCache
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.state import (
    RunState,
    SQLiteStateRepository,
    StageExecutionRecord,
    StageExecutionState,
    StateError,
    run_lock,
)
from dataforge_workbench.state.repository import RunPlanMismatchError


@dataclass(frozen=True)
class StagePlan:
    """Internal durable-boundary computation identity for resume checks."""

    stage_index: int
    stage_class: str
    stage_version: str
    signature_schema_version: str
    stage_signature: str
    input_dependency_hashes: tuple[str, ...]


class StageCommitCoordinator:
    """Executor-owned ordering for published Artifacts and SQLite success."""

    def __init__(
        self,
        repository: SQLiteStateRepository,
        store: ArtifactStore,
        *,
        cache: SQLiteStageCache | None = None,
        lock_root: str | Path | None = None,
    ) -> None:
        self.repository = repository
        self.store = store
        self.cache = cache or SQLiteStageCache(repository, store)
        self.lock_root = Path(lock_root) if lock_root else repository.path.parent / "locks"

    def acquire_run(self, run_id: str, *, timeout: float = 0.0):
        return run_lock(self.lock_root, run_id, timeout=timeout)

    def begin_stage(self, run_id: str, plan: StagePlan) -> StageExecutionRecord:
        return self.repository.begin_stage_execution(
            run_id,
            stage_index=plan.stage_index,
            stage_class=plan.stage_class,
            stage_version=plan.stage_version,
            signature_schema_version=plan.signature_schema_version,
            stage_signature=plan.stage_signature,
            input_dependency_hashes=plan.input_dependency_hashes,
        )

    def reuse_cache(
        self,
        run_id: str,
        plan: StagePlan,
    ) -> tuple[ArtifactRef, ...] | None:
        outputs = self.cache.get_for_dependencies(
            plan.stage_signature, plan.input_dependency_hashes
        )
        if outputs is None:
            return None
        self._verify_outputs(outputs)
        self.repository.insert_cache_hit(
            run_id,
            stage_index=plan.stage_index,
            stage_class=plan.stage_class,
            stage_version=plan.stage_version,
            signature_schema_version=plan.signature_schema_version,
            stage_signature=plan.stage_signature,
            input_dependency_hashes=plan.input_dependency_hashes,
            outputs=outputs,
        )
        return outputs

    def commit_published_outputs(
        self,
        stage_execution_id: str,
        *,
        artifacts: Sequence[Artifact],
        outputs: Sequence[ArtifactRef],
        cache_enabled: bool,
    ) -> StageExecutionRecord:
        """Commit only after all output files were validated and published."""
        verified = set()
        by_id = {artifact.artifact_id: artifact for artifact in artifacts}
        for artifact in artifacts:
            self._verify_artifact_file(
                artifact,
                ArtifactRef(artifact.artifact_id, artifact.content_hash),
                verified=verified,
            )
        for output in outputs:
            artifact = by_id.get(output.artifact_id)
            if artifact is None:
                try:
                    artifact = self.repository.get_artifact(output.artifact_id)
                except StateError as exc:
                    raise StateError(
                        f"published output metadata missing: {output.artifact_id}"
                    ) from exc
            self._verify_artifact_file(artifact, output, verified=verified)
        return self.repository.commit_stage_success(
            stage_execution_id,
            artifacts=artifacts,
            outputs=outputs,
            cache_enabled=cache_enabled,
        )

    def fail_stage(self, stage_execution_id: str) -> StageExecutionRecord:
        return self.repository.transition_stage(stage_execution_id, StageExecutionState.FAILED)

    def prepare_resume(
        self,
        run_id: str,
        pipeline_name: str,
        plans: Sequence[StagePlan],
    ) -> dict[int, tuple[str, tuple[ArtifactRef, ...] | None]]:
        """Mark stale attempts and return per-stage reuse/rerun decisions.

        This method does not execute or serialize a Stage. The caller owns the
        already-defined durable Artifact boundary.
        """
        with self.acquire_run(run_id):
            run = self.repository.get_run(run_id)
            if run.state != RunState.RUNNING or run.pipeline_name != pipeline_name:
                raise StateError(f"run is not resumable: {run_id}")
            self.repository.interrupt_running_stages(run_id)
            decisions: dict[int, tuple[str, tuple[ArtifactRef, ...] | None]] = {}
            for plan in plans:
                previous = self.repository.latest_stage_execution(run_id, plan.stage_index)
                if previous is None:
                    decisions[plan.stage_index] = ("RUN", None)
                    continue
                self._assert_same_plan(previous, plan)
                if previous.state == StageExecutionState.SUCCEEDED:
                    outputs = self.repository.get_stage_outputs(previous.stage_execution_id)
                    if self._outputs_are_valid(outputs):
                        decisions[plan.stage_index] = ("REUSE", outputs)
                        continue
                    self.cache.delete(plan.stage_signature)
                decisions[plan.stage_index] = ("RUN", None)
            return decisions

    def mark_run_succeeded(self, run_id: str, required_stage_indices: Sequence[int]):
        for stage_index in required_stage_indices:
            stage = self.repository.latest_stage_execution(run_id, stage_index)
            if stage is None or stage.state != StageExecutionState.SUCCEEDED:
                raise StateError(f"stage {stage_index} is not durably succeeded")
            self._verify_outputs(self.repository.get_stage_outputs(stage.stage_execution_id))
        return self.repository.mark_run_succeeded(run_id, required_stage_indices)

    def _assert_same_plan(self, previous: StageExecutionRecord, plan: StagePlan) -> None:
        if (
            previous.stage_class != plan.stage_class
            or previous.stage_version != plan.stage_version
            or previous.stage_signature != plan.stage_signature
            or previous.input_dependency_hashes != plan.input_dependency_hashes
            or previous.signature_schema_version != plan.signature_schema_version
        ):
            raise RunPlanMismatchError(
                f"stage plan mismatch at index {plan.stage_index}"
            )

    def _outputs_are_valid(self, outputs: Sequence[ArtifactRef]) -> bool:
        try:
            self._verify_outputs(outputs)
        except (OSError, StateError, ValueError):
            return False
        return True

    def _verify_outputs(self, outputs: Sequence[ArtifactRef]) -> None:
        for output in outputs:
            artifact = self.repository.get_artifact(output.artifact_id)
            self._verify_artifact_file(artifact, output)

    def _verify_artifact_file(
        self, artifact: Artifact, ref: ArtifactRef,
        *, verified: set[tuple[str, str, int, ArtifactRef]] | None = None,
    ) -> None:
        key = (artifact.artifact_id, artifact.content_hash, artifact.size_bytes, ref)
        if verified is not None and key in verified:
            return
        if artifact.artifact_id != ref.artifact_id or artifact.content_hash != ref.content_hash:
            raise StateError(f"Artifact metadata hash mismatch: {ref.artifact_id}")
        if not self.store.exists(ref):
            raise StateError(f"published Artifact is missing: {ref.artifact_id}")
        if self.store.hash(ref) != ref.content_hash:
            raise StateError(f"published Artifact is corrupt: {ref.artifact_id}")
        if self.store.stat(ref).size_bytes != artifact.size_bytes:
            raise StateError(f"published Artifact size mismatch: {ref.artifact_id}")
        if verified is not None:
            verified.add(key)
