"""Export approved corrections only. Holdout cases are reserved at every review status."""

import hashlib
import json
import unicodedata
from pathlib import Path

from dataforge_workbench.studio.models import StudioError, atomic_write_text
from dataforge_workbench.studio.split_guard import assert_disjoint_splits

from .models import BehaviorCase
from .store import BehaviorStore


def _digest(prompt: str) -> bytes:
    normalized = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    return hashlib.sha256(normalized.encode()).digest()


def _record(case: BehaviorCase, format: str) -> dict:
    if case.status != "approved" or case.split != "train":
        raise ValueError("Unapproved or holdout case in training export")
    if not case.corrected_output or case.corrected_output.strip() == case.bad_output.strip():
        raise ValueError(f"Case {case.case_id} requires a distinct approved correction")
    if format == "preference":
        return {"prompt": case.prompt, "chosen": case.corrected_output, "rejected": case.bad_output}
    return {
        "messages": [
            {"role": "user", "content": case.prompt},
            {"role": "assistant", "content": case.corrected_output},
        ]
    }


def build_dataset(store: BehaviorStore, out_dir: str | Path, *, format: str = "sft") -> dict:
    if format not in ("sft", "preference"):
        raise ValueError("Expected sft or preference")
    cases = store.list_cases()
    train = [c for c in cases if c.split == "train"]
    holdout = [c.prompt for c in cases if c.split == "holdout"]
    prompts = [c.prompt for c in train]
    assert_disjoint_splits(prompts, holdout)
    if set(map(_digest, prompts)).intersection(map(_digest, holdout)):
        raise StudioError("DF618", "Train/holdout leakage detected after prompt normalization")
    seen: set[str] = set()
    records: list[dict] = []
    for c in train:
        if c.status != "approved":
            continue
        rec = _record(c, format)
        key = json.dumps(rec, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        records.append(rec)
    if not records:
        raise ValueError("No approved training cases")
    path = Path(out_dir) / "train.jsonl"
    if path.exists():
        raise ValueError("train.jsonl already exists. Choose a new output directory")
    atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    return {"path": str(path), "count": len(records), "format": format, "holdout_count": len(holdout)}
