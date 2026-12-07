from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class BackendUnavailable(RuntimeError):
    pass


class BackendParseFailure(RuntimeError):
    pass


class BackendOutputFailure(RuntimeError):
    pass


class BackendStructureFailure(RuntimeError):
    pass


class BackendOCRRequired(RuntimeError):
    pass


@dataclass(frozen=True)
class DocumentStageError(RuntimeError):
    code: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        RuntimeError.__init__(self, self.code)


def stage_error(code: str, **evidence: Any) -> DocumentStageError:
    return DocumentStageError(
        code, {key: value for key, value in evidence.items() if value is not None}
    )
