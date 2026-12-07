from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.domain.review import ReviewAction
from dataforge_workbench.state.review import StoredReviewItem

from .models import DecisionEvidence, ReviewPackage


class ManualReviewFormatError(ValueError):
    """A bounded, strict manual-file boundary rejected input."""


@dataclass(frozen=True)
class ParsedDecisionFile:
    package_id: str
    rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class DecisionImport:
    stored: StoredReviewItem
    package_item: dict[str, Any]
    row: dict[str, Any]
    decision_id: str

    def to_evidence(self) -> DecisionEvidence:
        action = self.row["action"]
        return DecisionEvidence(
            decision_id=self.decision_id,
            review_id=self.stored.review_id,
            candidate_id=self.stored.candidate_id,
            qa_result_id=self.package_item["evidence"]["qa_result_id"],
            expected_item_version=self.row["expected_version"],
            action=action,
            edit_value=self.row["edit_value"],
            reason_codes=tuple(self.row["reason_codes"]),
        )


class ManualFileReviewAdapter:
    adapter_id = "manual-file"
    network_required = False

    def __init__(self, store: ArtifactStore | None = None) -> None:
        self.store = store

    def package_payload(self, package: ReviewPackage) -> bytes:
        manifest = {
            "type": "manifest",
            "schema": "dataforge.review-package.ndjson@1",
            "package_id": package.package_id,
            "selection_artifact_hash": package.selection_artifact_hash,
            "candidate_artifact_hash": package.candidate_artifact_hash,
            "qa_artifact_hash": package.qa_artifact_hash,
            "item_count": package.item_count,
        }
        return _canonical_line(manifest) + b"".join(_canonical_line(item) for item in package.items)

    def decision_file_payload(self, package_id: str, rows: list[dict[str, Any]]) -> bytes:
        manifest = {"type": "manifest", "schema": "dataforge.review-decision-file.ndjson@1", "package_id": package_id, "decision_count": len(rows)}
        return _canonical_line(manifest) + b"".join(_canonical_line(row) for row in rows)

    def parse_decision_file(self, payload: bytes) -> ParsedDecisionFile:
        entries = list(self.iter_decision_file(payload))
        if not entries:
            raise ManualReviewFormatError("DF442 empty decision file")
        return ParsedDecisionFile(entries[0][0], tuple(row for _, row in entries))

    def iter_decision_file(self, payload: bytes):
        """Yield validated decision rows without splitting the whole file."""

        if not isinstance(payload, bytes) or payload.startswith(b"\xef\xbb\xbf") or not payload.endswith(b"\n"):
            raise ManualReviewFormatError("DF442 invalid decision file encoding")
        stream = io.BytesIO(payload)
        raw_manifest = stream.readline()
        if not raw_manifest:
            raise ManualReviewFormatError("DF442 empty decision file")
        manifest = _parse_line(raw_manifest[:-1])
        required = {"type", "schema", "package_id", "decision_count"}
        if set(manifest) != required or manifest["type"] != "manifest" or manifest["schema"] != "dataforge.review-decision-file.ndjson@1":
            raise ManualReviewFormatError("DF442 decision manifest is invalid")
        if not isinstance(manifest["package_id"], str) or not isinstance(manifest["decision_count"], int) or manifest["decision_count"] < 0:
            raise ManualReviewFormatError("DF442 decision manifest is invalid")
        previous = -1
        count = 0
        seen_reviews: set[str] = set()
        seen_ordinals: set[int] = set()
        for raw in stream:
            row = _parse_line(raw[:-1] if raw.endswith(b"\n") else raw)
            required = {"type", "package_ordinal", "review_id", "expected_version", "action", "edit_value", "reason_codes"}
            if set(row) - {"reviewer_ref"} != required or row["type"] != "decision":
                raise ManualReviewFormatError("DF442 decision row is invalid")
            row.setdefault("reviewer_ref", None)
            if not isinstance(row["package_ordinal"], int) or row["package_ordinal"] < 0 or row["package_ordinal"] <= previous or row["package_ordinal"] in seen_ordinals:
                raise ManualReviewFormatError("DF442 decision ordinal is invalid")
            previous = row["package_ordinal"]
            seen_ordinals.add(previous)
            if not isinstance(row["review_id"], str) or row["review_id"] in seen_reviews:
                raise ManualReviewFormatError("DF442 duplicate decision item")
            seen_reviews.add(row["review_id"])
            if not isinstance(row["expected_version"], int) or row["expected_version"] < 1:
                raise ManualReviewFormatError("DF442 decision version is invalid")
            try:
                action = ReviewAction(row["action"])
            except (TypeError, ValueError) as exc:
                raise ManualReviewFormatError("DF442 decision action is invalid") from exc
            edit_value = row["edit_value"]
            if action is ReviewAction.EDIT:
                if not isinstance(edit_value, dict) or set(edit_value) != {"input", "target"} or not isinstance(edit_value["input"], str):
                    raise ManualReviewFormatError("DF442 edit value is invalid")
            elif edit_value is not None:
                raise ManualReviewFormatError("DF442 non-edit value is invalid")
            reasons = row["reason_codes"]
            if not isinstance(reasons, list) or len(reasons) > 32 or len(set(reasons)) != len(reasons) or reasons != sorted(reasons) or not all(isinstance(item, str) and item and " " not in item for item in reasons):
                raise ManualReviewFormatError("DF442 reason codes are invalid")
            reviewer = row["reviewer_ref"]
            if reviewer is not None and (not isinstance(reviewer, str) or len(reviewer.encode("utf-8")) > 256):
                raise ManualReviewFormatError("DF442 reviewer reference is invalid")
            row = dict(row)
            row["action"] = action
            count += 1
            yield manifest["package_id"], row
        if count != manifest["decision_count"]:
            raise ManualReviewFormatError("DF442 decision count is invalid")


def _canonical_line(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def _parse_line(raw: bytes) -> dict[str, Any]:
    if not raw or len(raw) > 1024 * 1024 or raw.endswith(b"\r"):
        raise ManualReviewFormatError("DF442 decision line is invalid")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ManualReviewFormatError) as exc:
        raise ManualReviewFormatError("DF442 decision line is invalid") from exc
    if not isinstance(value, dict):
        raise ManualReviewFormatError("DF442 decision line is invalid")
    if _canonical_line(value) != raw + b"\n":
        raise ManualReviewFormatError("DF442 non-canonical decision line")
    return value


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ManualReviewFormatError("DF442 duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ManualReviewFormatError(f"invalid JSON constant: {value}")
