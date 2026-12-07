from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ._immutable import freeze_json


@dataclass(frozen=True)
class Record:
    id: str
    asset_id: str
    content: str
    media_refs: tuple[str, ...]
    metadata: Mapping[str, Any]
    extensions: Mapping[str, Any]
    lineage: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name in ("metadata", "extensions", "lineage"):
            object.__setattr__(self, name, freeze_json(getattr(self, name)))
