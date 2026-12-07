from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._immutable import freeze_json


@dataclass(frozen=True)
class SourceAsset:
    id: str
    kind: str
    source_locator: str
    source_version: str | None
    content_hash: str | None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", freeze_json(self.metadata))
        object.__setattr__(self, "provenance", freeze_json(self.provenance))
