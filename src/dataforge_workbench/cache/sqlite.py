from __future__ import annotations

from collections.abc import Sequence

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.state import SQLiteStateRepository, StageExecutionState
from dataforge_workbench.state.repository import StateError


class SQLiteStageCache:
    """Persistent StageCache backed by committed producer evidence."""

    def __init__(self, repository: SQLiteStateRepository, store: ArtifactStore):
        self.repository = repository
        self.store = store

    def get(self, stage_signature: str) -> tuple[ArtifactRef, ...] | None:
        try:
            snapshot = self.repository.cache_snapshot(stage_signature)
        except StateError:
            self.repository.delete_cache(stage_signature)
            return None
        if snapshot is None:
            return None
        try:
            if snapshot.producer.state != StageExecutionState.SUCCEEDED:
                raise StateError("cache producer is not successful")
            if snapshot.producer.cache_hit:
                raise StateError("cache producer cannot be a cache hit")
            if snapshot.producer.stage_signature != stage_signature:
                raise StateError("cache producer signature mismatch")
            for ref in snapshot.outputs:
                artifact = self.repository.get_artifact(ref.artifact_id)
                if artifact.content_hash != ref.content_hash:
                    raise StateError("cache Artifact hash metadata mismatch")
                if not self.store.exists(ref):
                    raise StateError("cache Artifact is missing")
                if self.store.hash(ref) != ref.content_hash:
                    raise StateError("cache Artifact bytes are corrupt")
                if self.store.stat(ref).size_bytes != artifact.size_bytes:
                    raise StateError("cache Artifact size is corrupt")
        except (OSError, StateError, ValueError):
            self.repository.delete_cache(stage_signature)
            return None
        return snapshot.outputs

    def get_for_dependencies(
        self, stage_signature: str, input_dependency_hashes: Sequence[str]
    ) -> tuple[ArtifactRef, ...] | None:
        try:
            snapshot = self.repository.cache_snapshot(stage_signature)
        except StateError:
            self.repository.delete_cache(stage_signature)
            return None
        if snapshot is None:
            return None
        if snapshot.producer.input_dependency_hashes != tuple(input_dependency_hashes):
            self.repository.delete_cache(stage_signature)
            return None
        return self.get(stage_signature)

    def put(self, stage_signature: str, outputs: tuple[ArtifactRef, ...]) -> None:
        self.repository.put_cache(stage_signature, outputs)

    def delete(self, stage_signature: str) -> None:
        self.repository.delete_cache(stage_signature)
