from dataclasses import dataclass

from .stage import ProcessingStage


@dataclass(frozen=True)
class Pipeline:
    name: str
    stages: tuple[ProcessingStage, ...]
