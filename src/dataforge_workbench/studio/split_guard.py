"""Disjoint train/validation split guards for MLX and local training runners."""

from __future__ import annotations

import hashlib
import math
import random
import unicodedata
from collections.abc import Sequence

from .models import StudioError


def _row_digest(row: str) -> str:
    normalized = unicodedata.normalize("NFC", row.strip()).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()


def assert_disjoint_splits(train_rows: Sequence[str], valid_rows: Sequence[str]) -> None:
    """Raise StudioError if any normalized record appears in both train and validation splits."""
    train_hashes = {_row_digest(row) for row in train_rows}
    overlap = [row for row in valid_rows if _row_digest(row) in train_hashes]
    if overlap:
        raise StudioError(
            "DF618",
            f"Train/validation split leakage detected ({len(overlap)} shared record(s))",
        )


def guard_mlx_train_val_split(
    formatted_rows: Sequence[str],
    *,
    eval_split_ratio: float | None = None,
    seed: int = 0,
) -> tuple[list[str], list[str]]:
    """Partition formatted MLX JSONL rows with strict train/validation disjointness.

    Duplicate records stay in the same group so identical examples cannot leak across
    splits. When fewer than two distinct content groups exist and ``eval_split_ratio``
    is ``None``, returns an empty validation split rather than reusing the single sample.
    """
    rows = list(formatted_rows)
    if not rows:
        raise StudioError("DF618", "Training dataset must contain at least one formatted record")
    if eval_split_ratio == 0:
        return rows, []

    groups: dict[str, list[str]] = {}
    group_order: list[str] = []
    for row in rows:
        digest = _row_digest(row)
        if digest not in groups:
            groups[digest] = []
            group_order.append(digest)
        groups[digest].append(row)

    if len(group_order) < 2:
        if eval_split_ratio is not None and eval_split_ratio > 0:
            raise StudioError("DF618", "A validation split requires at least two distinct training records")
        return rows, []

    if eval_split_ratio is not None:
        if isinstance(eval_split_ratio, bool) or not 0.0 < eval_split_ratio <= 0.5:
            raise StudioError("DF618", "eval_split_ratio must be 0 or between 0.05 and 0.5")
        shuffled = list(group_order)
        random.Random(seed).shuffle(shuffled)
        val_group_count = max(1, min(math.ceil(len(shuffled) * eval_split_ratio), len(shuffled) - 1))
        train_keys = shuffled[:-val_group_count]
        val_keys = shuffled[-val_group_count:]
    else:
        val_group_count = max(1, min(len(group_order) // 10 or 1, len(group_order) - 1))
        train_keys = group_order[:-val_group_count]
        val_keys = group_order[-val_group_count:]

    train_lines = [row for key in train_keys for row in groups[key]]
    valid_lines = [row for key in val_keys for row in groups[key]]
    assert_disjoint_splits(train_lines, valid_lines)
    return train_lines, valid_lines
