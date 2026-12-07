import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeAlias

from ._immutable import freeze_json

JsonValue: TypeAlias = Any


class ReviewAction(str, Enum):
    ACCEPT = "ACCEPT"
    EDIT = "EDIT"
    REJECT = "REJECT"


def compute_review_id(
    *,
    review_contract_version: str,
    subject_id: str,
    field: str,
    original_value: JsonValue,
    proposed_value: JsonValue,
    evidence: Mapping[str, JsonValue],
) -> str:
    canonical = json.dumps(
        {
            "review_contract_version": review_contract_version,
            "subject_id": subject_id,
            "field": field,
            "original_value": original_value,
            "proposed_value": proposed_value,
            "evidence": evidence,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"review:sha256:{hashlib.sha256(canonical).hexdigest()}"


def _validate_json(value: JsonValue) -> None:
    json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


@dataclass(frozen=True)
class ReviewItem:
    review_id: str
    subject_id: str
    field: str
    original_value: JsonValue
    proposed_value: JsonValue
    evidence: Mapping[str, JsonValue]
    metadata: Mapping[str, JsonValue] = field(default_factory=dict)
    provenance: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "original_value",
            "proposed_value",
            "evidence",
            "metadata",
            "provenance",
        ):
            object.__setattr__(self, name, freeze_json(getattr(self, name)))
        if not self.review_id or not self.subject_id or not self.field:
            raise ValueError("review identity fields must be non-empty strings")
        for value in (
            self.original_value,
            self.proposed_value,
            self.evidence,
            self.metadata,
            self.provenance,
        ):
            _validate_json(value)


@dataclass(frozen=True)
class ReviewDecision:
    review_id: str
    subject_id: str
    action: ReviewAction
    original_value: JsonValue
    proposed_value: JsonValue
    reviewed_value: JsonValue | None
    reviewer_id: str | None
    provenance: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        for name in ("original_value", "proposed_value", "reviewed_value", "provenance"):
            object.__setattr__(self, name, freeze_json(getattr(self, name)))
        for value in (
            self.original_value,
            self.proposed_value,
            self.reviewed_value,
            self.provenance,
        ):
            _validate_json(value)


@dataclass(frozen=True)
class ReviewedItem:
    item: ReviewItem
    decision: ReviewDecision
    accepted_value: JsonValue | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "accepted_value", freeze_json(self.accepted_value))
        _validate_json(self.accepted_value)
