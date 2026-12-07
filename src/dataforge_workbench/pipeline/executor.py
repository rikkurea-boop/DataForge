from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from typing import Any

from .pipeline import Pipeline
from .stage import ProcessingStage, StageContext


def validated_items(
    stage: ProcessingStage,
    inputs: Iterable[Any],
    ctx: StageContext,
) -> Iterator[Any]:
    for item in inputs:
        stage.validate_input(item, ctx)
        yield item


class Executor(ABC):
    @abstractmethod
    def run(self, pipeline: Pipeline, job: Any) -> None:
        """Execute a pipeline for an executor-defined opaque job."""
