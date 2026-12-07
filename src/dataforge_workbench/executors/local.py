from collections.abc import Iterable
from typing import Any

from dataforge_workbench.pipeline.executor import Executor, validated_items
from dataforge_workbench.pipeline.pipeline import Pipeline
from dataforge_workbench.pipeline.stage import ProcessingStage, StageContext


class LocalExecutor(Executor):
    """Synchronous, single-process executor."""

    def run(self, pipeline: Pipeline, job: Any) -> None:
        self._validate_supported_pipeline(pipeline)
        setup_stages: list[tuple[ProcessingStage, StageContext]] = []
        primary_error: Exception | None = None

        try:
            for index, stage in enumerate(pipeline.stages):
                ctx = StageContext(
                    stage_run_id=f"{pipeline.name}:{index}",
                )
                stage.setup(ctx)
                setup_stages.append((stage, ctx))

            items: Iterable[Any] = job
            for index, stage in enumerate(pipeline.stages):
                ctx = setup_stages[index][1]
                items = stage.process(validated_items(stage, items, ctx), ctx)

            for _ in items:
                pass
        except Exception as exc:  # noqa: BLE001 - preserve any stage failure
            primary_error = exc
        finally:
            for stage, ctx in reversed(setup_stages):
                try:
                    stage.teardown(ctx)
                except Exception as exc:  # noqa: BLE001 - cleanup must not mask failure
                    if primary_error is None:
                        primary_error = exc

        if primary_error is not None:
            raise primary_error

    @staticmethod
    def _validate_supported_pipeline(pipeline: Pipeline) -> None:
        for stage in pipeline.stages:
            if stage.spec.batch.mode != "stream":
                raise NotImplementedError(
                    "LocalExecutor supports stream stages only"
                )
            if stage.spec.execution_kind != "internal":
                raise NotImplementedError(
                    "LocalExecutor supports internal stages only"
                )
