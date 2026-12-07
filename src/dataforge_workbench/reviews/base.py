import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from dataforge_workbench.domain.review import JsonValue


@dataclass(frozen=True)
class ReviewResponseEnvelope:
    """Adapter-neutral response DTO; no provider SDK objects are allowed."""

    review_id: str
    action: str
    reviewed_value: JsonValue | None = None
    reviewer_id: str | None = None
    response_id: str | None = None
    decided_at: str | None = None
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.review_id or not self.action:
            raise ValueError("review response identity and action are required")
        if self.reviewer_id is not None and not isinstance(self.reviewer_id, str):
            raise TypeError("reviewer_id must be a string or None")
        if self.response_id is not None and not isinstance(self.response_id, str):
            raise TypeError("response_id must be a string or None")
        json.dumps(
            {
                "reviewed_value": self.reviewed_value,
                "metadata": self.metadata,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )


def response_metadata(response: ReviewResponseEnvelope) -> dict[str, Any]:
    return dict(response.metadata)
