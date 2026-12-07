from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TypeAlias

from ._immutable import freeze_json

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


class DiagnosticSeverity(IntEnum):
    INFO = 0
    WARNING = 1
    ERROR = 2
    CRITICAL = 3


@dataclass(frozen=True)
class DiagnosticFinding:
    code: str
    severity: DiagnosticSeverity
    stage: str | None = None
    artifact: str | None = None
    safe_summary: str = ""
    evidence: Mapping[str, JsonValue] = field(default_factory=dict)
    suggested_action: str | None = None
    auto_fixable: bool = False
    redacted_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", freeze_json(self.evidence))
