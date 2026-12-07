from collections.abc import Callable
from dataclasses import dataclass

from .base import Indexer, Materializer
from .errors import ConnectorError, ConnectorErrorKind


@dataclass(frozen=True)
class ConnectorRegistration:
    indexer_factory: Callable[[], Indexer]
    materializer_factory: Callable[[], Materializer]

    def create_indexer(self) -> Indexer:
        return _create(self.indexer_factory)

    def create_materializer(self) -> Materializer:
        return _create(self.materializer_factory)


class ConnectorRegistry:
    def __init__(self) -> None:
        self._registrations: dict[str, ConnectorRegistration] = {}

    def register(self, *, kind: str, registration: ConnectorRegistration) -> None:
        if kind in self._registrations:
            raise ConnectorError(
                ConnectorErrorKind.UNSUPPORTED_CONNECTOR,
                "connector kind is already registered",
                diagnostic_code="DF101",
            )
        self._registrations[kind] = registration

    def resolve(self, kind: str) -> ConnectorRegistration:
        try:
            return self._registrations[kind]
        except KeyError:
            raise ConnectorError(
                ConnectorErrorKind.UNSUPPORTED_CONNECTOR,
                "connector kind is not registered",
                diagnostic_code="DF100",
            ) from None


def _create(factory):
    try:
        return factory()
    except ConnectorError:
        raise
    except ImportError:
        raise ConnectorError(
            ConnectorErrorKind.OPTIONAL_DEPENDENCY_MISSING,
            "optional connector dependency is unavailable",
        ) from None


def create_builtin_registry() -> ConnectorRegistry:
    from .local import LocalIndexer, LocalMaterializer

    registry = ConnectorRegistry()
    registry.register(
        kind="local",
        registration=ConnectorRegistration(LocalIndexer, LocalMaterializer),
    )
    return registry
