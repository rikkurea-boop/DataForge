from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any


class ExternalValidationError(ValueError):
    pass


def validate_and_reorder_response(
    *,
    expected_ids: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
    validate_row: Callable[[Mapping[str, Any]], None],
) -> tuple[Mapping[str, Any], ...]:
    expected = tuple(expected_ids)
    if len(set(expected)) != len(expected):
        raise ExternalValidationError("expected IDs contain duplicates")

    by_id: dict[str, Mapping[str, Any]] = {}
    count = 0
    for row in rows:
        count += 1
        item_id = row.get("id")
        if not isinstance(item_id, str):
            raise ExternalValidationError("response row id must be a string")
        try:
            validate_row(row)
        except ExternalValidationError:
            raise
        except Exception as exc:
            raise ExternalValidationError("provider row schema validation failed") from exc
        if item_id in by_id:
            raise ExternalValidationError(f"duplicate response ID: {item_id}")
        if item_id not in expected:
            raise ExternalValidationError(f"unknown response ID: {item_id}")
        by_id[item_id] = row

    if count != len(expected):
        raise ExternalValidationError(
            f"response count mismatch: expected {len(expected)}, received {count}"
        )
    missing = [item_id for item_id in expected if item_id not in by_id]
    if missing:
        raise ExternalValidationError(f"missing response IDs: {missing}")
    return tuple(by_id[item_id] for item_id in expected)
