from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class IOContract:
    type_id: str
    schema_version: str
    required_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResourceSpec:
    cpu: float = 1.0
    memory_mb: int | None = None
    gpu: int = 0
    gpu_memory_mb: int | None = None
    network: bool = False


@dataclass(frozen=True)
class BatchPolicy:
    mode: Literal["stream", "batch"] = "stream"
    max_items: int | None = None


@dataclass(frozen=True)
class CachePolicy:
    enabled: bool = True


@dataclass(frozen=True)
class StageSpec:
    name: str
    stage_class: str
    stage_version: str
    input: IOContract
    output: IOContract | None
    resources: ResourceSpec
    batch: BatchPolicy
    cache: CachePolicy
    execution_kind: Literal["internal", "external"]
    resumable: bool
