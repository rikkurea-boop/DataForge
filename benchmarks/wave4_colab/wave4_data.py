"""Zero-leakage dataset reader and split helpers shared by notebook and live runner."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any


def clean(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).split())


def read_pairs(path: Path) -> list[tuple[str, str, dict[str, Any]]]:
    rows: list[tuple[str, str, dict[str, Any]]] = []
    with path.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            obj = row.get("translation", row)

            def first(keys_to_try: list[str], source_obj: dict[str, Any] = obj) -> str:
                return next(
                    (
                        clean(source_obj[k])
                        for k in keys_to_try
                        if isinstance(source_obj.get(k), str) and clean(source_obj[k])
                    ),
                    "",
                )

            ja = first(["ja", "jp", "jpn_Jpan", "source", "src", "source_text", "text_ja", "ja_text", "input", "prompt"])
            vi = first(["vi", "vie_Latn", "target", "tgt", "target_text", "text_vi", "vi_text", "output", "completion", "response"])
            if not ja or not vi:
                raise ValueError((path.name, number, list(row)))
            rows.append((ja, vi, row))
    return rows


def keys(pair: tuple[str, str, dict[str, Any]]) -> set[str]:
    def norm(s: str) -> str:
        return re.sub(r"[\s\W_]+", "", s.casefold()) or s.casefold()

    return {norm(s) for s in pair[:2]}


def groups(pair: tuple[str, str, dict[str, Any]]) -> set[tuple[str, str]]:
    row = pair[2]
    out: set[tuple[str, str]] = set()
    for k in ("group_id", "stream_id", "video_id", "stream", "video", "source"):
        val = row.get(k)
        if val not in (None, ""):
            norm = re.sub(r"[^a-z0-9]+", "", clean(str(val)).casefold())
            if norm:
                out.add(("stream", norm))
    return out


def split(
    train: list[tuple[str, str, dict[str, Any]]],
    val: list[tuple[str, str, dict[str, Any]]],
    test: list[tuple[str, str, dict[str, Any]]],
    *,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    # Reserve even the discarded held-out rows before filtering training.
    reserved: set[str] = set()
    result: list[list[tuple[str, str]]] = []
    for rows in (test, val, train):
        seen: set[str] = set()
        keep: list[tuple[str, str]] = []
        for row in rows:
            ids = keys(row)
            if not ids & reserved and not ids & seen:
                keep.append(row[:2])
                seen.update(ids)
        reserved.update(seen)
        for row in rows:
            reserved.update(keys(row))
        result.append(keep)
    forbidden = set().union(*(groups(x) for x in val + test))
    evaluation, calibration, training = result
    blocked = {x[:2] for x in train if groups(x) & forbidden}
    training = [p for p in training if p not in blocked]
    if not training or len(evaluation) < 200 or len(calibration) < 64:
        raise ValueError(("Insufficient unique train/test/calibration", len(training), len(evaluation), len(calibration)))
    rng = random.Random(seed)
    return training, rng.sample(calibration, 64), rng.sample(evaluation, 200)
