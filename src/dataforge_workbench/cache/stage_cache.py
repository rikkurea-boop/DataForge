from typing import Protocol

from dataforge_workbench.domain.artifact import ArtifactRef


class StageCache(Protocol):
    def get(self, stage_signature: str) -> tuple[ArtifactRef, ...] | None:
        ...

    def put(self, stage_signature: str, outputs: tuple[ArtifactRef, ...]) -> None:
        ...

    def delete(self, stage_signature: str) -> None:
        ...


class MemoryStageCache:
    def __init__(self):
        self._entries: dict[str, tuple[ArtifactRef, ...]] = {}

    def get(self, stage_signature: str) -> tuple[ArtifactRef, ...] | None:
        return self._entries.get(stage_signature)

    def put(self, stage_signature: str, outputs: tuple[ArtifactRef, ...]) -> None:
        self._entries[stage_signature] = tuple(outputs)

    def delete(self, stage_signature: str) -> None:
        self._entries.pop(stage_signature, None)


def resolve_valid_cache_hit(
    cache: StageCache,
    store,
    stage_signature: str,
) -> tuple[ArtifactRef, ...] | None:
    outputs = cache.get(stage_signature)
    if outputs is None:
        return None

    try:
        if any(not store.exists(ref) or store.hash(ref) != ref.content_hash for ref in outputs):
            raise ValueError("cached Artifact is missing or corrupt")
    except (OSError, ValueError):
        cache.delete(stage_signature)
        return None
    return outputs
