from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from .resources import StageSpec


@dataclass(frozen=True)
class StageContext:
    run_id: str = "local-s1"
    stage_run_id: str = ""
    attempt: int = 1


class ProcessingStage(ABC):
    @property
    @abstractmethod
    def spec(self) -> StageSpec:
        """Return the immutable contract for this stage."""

    def setup(self, ctx: StageContext) -> None:
        del ctx

    def validate_input(self, item: Any, ctx: StageContext) -> None:
        del item, ctx

    @abstractmethod
    def process(
        self,
        inputs: Iterable[Any],
        ctx: StageContext,
    ) -> Iterator[Any]:
        """Transform an input stream into an output stream."""

    def teardown(self, ctx: StageContext) -> None:
        del ctx
