from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.domain.asset import SourceAsset


@dataclass(frozen=True, repr=False)
class SecretValue:
    _value: str

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "SecretValue(***)"

    def __str__(self) -> str:
        return "***"


@dataclass(frozen=True, repr=False)
class AccessConfig:
    token: SecretValue | None = None

    def __repr__(self) -> str:
        return "AccessConfig(token=***)" if self.token is not None else "AccessConfig(token=None)"

    def __str__(self) -> str:
        return repr(self)


@dataclass(frozen=True, repr=False)
class ConnectionConfig:
    kind: str
    endpoint: str
    namespace: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    access: AccessConfig | None = field(default=None, repr=False, compare=False)

    def __repr__(self) -> str:
        option_keys = tuple(sorted(self.options))
        return (
            "ConnectionConfig("
            f"kind={self.kind!r}, endpoint={self.endpoint!r}, "
            f"namespace={self.namespace!r}, options_keys={option_keys!r})"
        )

    def __str__(self) -> str:
        return repr(self)


@dataclass(frozen=True)
class SourceDescriptor:
    source_id: str
    kind: str
    locator: str
    source_version: str | None = None
    content_hash: str | None = None
    modified_at: datetime | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MaterializeContext:
    store: ArtifactStore
    connection: ConnectionConfig
    acquired_at: datetime | None = None


@dataclass(frozen=True)
class MaterializedSource:
    asset: SourceAsset
    artifact: ArtifactRef


class Indexer(Protocol):
    def index(self, connection: ConnectionConfig) -> Iterable[SourceDescriptor]:
        ...


class Materializer(Protocol):
    def materialize(
        self,
        descriptor: SourceDescriptor,
        ctx: MaterializeContext,
    ) -> MaterializedSource:
        ...
