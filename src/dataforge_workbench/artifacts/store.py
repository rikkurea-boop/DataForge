from typing import BinaryIO, Protocol

from dataforge_workbench.domain.artifact import ArtifactRef, ArtifactStat


class TempArtifactWriter(Protocol):
    @property
    def temp_id(self) -> str:
        ...

    def write(self, data: bytes) -> int:
        ...

    def close(self) -> None:
        ...

    def discard(self) -> None:
        ...

    def open_for_read(self) -> BinaryIO:
        ...


class ArtifactStore(Protocol):
    def put_temp(self) -> TempArtifactWriter:
        ...

    def publish_atomic(
        self,
        temp: TempArtifactWriter,
        *,
        artifact_id: str,
    ) -> ArtifactRef:
        ...

    def open(self, ref: ArtifactRef) -> BinaryIO:
        ...

    def exists(self, ref: ArtifactRef) -> bool:
        ...

    def hash(self, ref: ArtifactRef) -> str:
        ...

    def stat(self, ref: ArtifactRef) -> ArtifactStat:
        ...
