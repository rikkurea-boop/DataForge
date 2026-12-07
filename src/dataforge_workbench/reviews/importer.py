from collections.abc import Iterable, Mapping, Sequence

from dataforge_workbench.domain.review import (
    ReviewAction,
    ReviewDecision,
    ReviewedItem,
    ReviewItem,
)

from .base import ReviewResponseEnvelope
from .errors import ReviewError, ReviewErrorKind


def validate_and_apply_review_responses(
    *,
    expected_items: Sequence[ReviewItem],
    responses: Iterable[ReviewResponseEnvelope],
    existing_decisions: Mapping[str, ReviewDecision] | None = None,
) -> tuple[ReviewedItem, ...]:
    expected = tuple(expected_items)
    expected_ids = tuple(item.review_id for item in expected)
    if len(set(expected_ids)) != len(expected_ids):
        raise ReviewError(ReviewErrorKind.INVALID_RESPONSE, "expected review IDs contain duplicates")

    by_id: dict[str, ReviewResponseEnvelope] = {}
    for response in responses:
        if not isinstance(response, ReviewResponseEnvelope):
            raise ReviewError(ReviewErrorKind.INVALID_RESPONSE, "response has invalid envelope type")
        review_id = response.review_id
        if review_id in by_id:
            raise ReviewError(ReviewErrorKind.DUPLICATE_IDS, "duplicate review ID")
        if review_id not in expected_ids:
            raise ReviewError(ReviewErrorKind.UNKNOWN_IDS, "unknown review ID")
        by_id[review_id] = response

    if len(by_id) != len(expected_ids):
        raise ReviewError(ReviewErrorKind.MISSING_IDS, "review response set is incomplete")

    decisions: list[ReviewedItem] = []
    for item in expected:
        response = by_id[item.review_id]
        decision = _build_decision(item, response)
        existing = (existing_decisions or {}).get(item.review_id)
        if existing is not None:
            if not _same_logical_decision(existing, decision):
                raise ReviewError(ReviewErrorKind.DECISION_CONFLICT, "conflicting review decision")
            decision = existing
        decisions.append(
            ReviewedItem(
                item=item,
                decision=decision,
                accepted_value=_accepted_value(decision),
            )
        )
    return tuple(decisions)


def _build_decision(item: ReviewItem, response: ReviewResponseEnvelope) -> ReviewDecision:
    try:
        action = ReviewAction(response.action)
    except ValueError:
        raise ReviewError(ReviewErrorKind.INVALID_RESPONSE, "unknown review action") from None

    if action is ReviewAction.EDIT and response.reviewed_value is None:
        raise ReviewError(ReviewErrorKind.INVALID_RESPONSE, "EDIT requires a reviewed value")
    if action is not ReviewAction.EDIT and response.reviewed_value is not None:
        raise ReviewError(
            ReviewErrorKind.INVALID_RESPONSE,
            "ACCEPT and REJECT require a null reviewed value",
        )

    reviewed_value = (
        item.proposed_value
        if action is ReviewAction.ACCEPT
        else response.reviewed_value
    )
    provenance = {
        "adapter": "argilla",
        "review_contract_version": "s6-v1",
    }
    if response.reviewer_id is not None:
        provenance["reviewer_id"] = response.reviewer_id
    if response.response_id is not None:
        provenance["external_response_id"] = response.response_id
    if response.decided_at is not None:
        provenance["decision_timestamp"] = response.decided_at
    if response.metadata:
        provenance["adapter_metadata"] = dict(response.metadata)
    return ReviewDecision(
        review_id=item.review_id,
        subject_id=item.subject_id,
        action=action,
        original_value=item.original_value,
        proposed_value=item.proposed_value,
        reviewed_value=reviewed_value,
        reviewer_id=response.reviewer_id,
        provenance=provenance,
    )


def _accepted_value(decision: ReviewDecision):
    if decision.action is ReviewAction.REJECT:
        return None
    return decision.reviewed_value


def _same_logical_decision(left: ReviewDecision, right: ReviewDecision) -> bool:
    return (
        left.review_id == right.review_id
        and left.subject_id == right.subject_id
        and left.action is right.action
        and left.original_value == right.original_value
        and left.proposed_value == right.proposed_value
        and left.reviewed_value == right.reviewed_value
        and left.reviewer_id == right.reviewer_id
    )
