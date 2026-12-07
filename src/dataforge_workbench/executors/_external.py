from __future__ import annotations

from contextlib import suppress

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.external_job import ExternalJobState
from dataforge_workbench.external.coordinator import ExternalJobCoordinator
from dataforge_workbench.state import SQLiteStateRepository, StageExecutionState
from dataforge_workbench.teachers.models import TeacherRequestArtifact, TeacherResponseArtifact

from ._coordinator import StageCommitCoordinator, StagePlan


class ExternalStageAttemptRunner:
    """One bounded external action mapped onto the accepted M1 state model."""

    def __init__(
        self,
        repository: SQLiteStateRepository,
        store: ArtifactStore,
        coordinator: ExternalJobCoordinator,
        *,
        commit: StageCommitCoordinator | None = None,
    ):
        self.repository = repository
        self.store = store
        self.coordinator = coordinator
        self.commit = commit or StageCommitCoordinator(repository, store)

    def run_once(
        self,
        run_id: str,
        plan: StagePlan,
        request: TeacherRequestArtifact,
        job=None,
    ):
        stage = self.commit.begin_stage(run_id, plan)
        try:
            result = self.coordinator.run_once(request, job)
            if isinstance(result, TeacherResponseArtifact):
                return self.commit.commit_published_outputs(
                    stage.stage_execution_id,
                    artifacts=(),
                    outputs=(result.ref,),
                    cache_enabled=False,
                )
            if result.status in {ExternalJobState.READY, ExternalJobState.IMPORTED}:
                response = self.coordinator.response_for_job(result)
                return self.commit.commit_published_outputs(
                    stage.stage_execution_id,
                    artifacts=(),
                    outputs=(response.ref,),
                    cache_enabled=False,
                )
            if result.status in {
                ExternalJobState.PREPARED,
                ExternalJobState.PENDING,
                ExternalJobState.PARTIAL,
            }:
                self.repository.transition_stage(
                    stage.stage_execution_id, StageExecutionState.INTERRUPTED
                )
                return result
            if result.status == ExternalJobState.FAILED:
                self.repository.transition_stage(
                    stage.stage_execution_id, StageExecutionState.FAILED
                )
                return result
            return result
        except Exception:
            with suppress(Exception):
                self.repository.transition_stage(
                    stage.stage_execution_id, StageExecutionState.FAILED
                )
            raise
