from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TeacherStageError(Exception):
    code: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Exception.__init__(self, self.code)
