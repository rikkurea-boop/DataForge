"""SQLite storage scoped to one workspace. Only explicit review can approve a case."""

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from .importer import redact
from .models import BehaviorCase


class BehaviorStore:
    def __init__(self, workspace: str | Path):
        directory = Path(workspace) / "behavior"
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "cases.sqlite3"
        self._db = sqlite3.connect(self.path)
        try:
            self._db.execute("CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        except Exception:
            self.close()
            raise

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def _prepare(
        prompt: str,
        bad_output: str,
        *,
        source="manual",
        split="train",
        expected_rule=None,
        model_id="",
        model_sha256="",
        runtime_attestation=None,
        task: str = "",
        corrected_output=None,
        context_messages=None,
        tool_calls=None,
        tool_results=None,
    ) -> BehaviorCase:
        raw = {
            "prompt": prompt,
            "bad_output": bad_output,
            "expected_rule": expected_rule,
            "model_id": model_id,
            "model_sha256": model_sha256,
            "runtime_attestation": {} if runtime_attestation is None else runtime_attestation,
            "task": task,
            "corrected_output": corrected_output,
            "context_messages": [] if context_messages is None else context_messages,
            "tool_calls": [] if tool_calls is None else tool_calls,
            "tool_results": [] if tool_results is None else tool_results,
        }
        clean = redact(raw)
        # Count affected top-level fields, including nested metadata, once each.
        count = sum(clean[key] != value for key, value in raw.items())
        return BehaviorCase(**clean, source=source, split=split, redaction_count=count)

    def _insert_cases(self, cases: list[BehaviorCase]) -> list[BehaviorCase]:
        if not cases:
            raise ValueError("Empty transcript")
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            self._db.executemany(
                "INSERT INTO cases VALUES (?, ?)",
                ((case.case_id, json.dumps(case.to_dict(), allow_nan=False)) for case in cases),
            )
        return cases

    def capture_many(self, rows: Iterable[dict]) -> list[BehaviorCase]:
        cases = [self._prepare(**row) for row in rows]
        return self._insert_cases(cases)

    def capture(self, prompt: str, bad_output: str, **kwargs) -> BehaviorCase:
        return self.capture_many([{**kwargs, "prompt": prompt, "bad_output": bad_output}])[0]

    def list_cases(self, *, status=None, split=None) -> list[BehaviorCase]:
        rows = self._db.execute("SELECT payload FROM cases ORDER BY rowid")
        cases = (BehaviorCase(**json.loads(payload)) for (payload,) in rows)
        return [
            case
            for case in cases
            if (status is None or case.status == status) and (split is None or case.split == split)
        ]

    def get(self, case_id: str) -> BehaviorCase:
        row = self._db.execute("SELECT payload FROM cases WHERE id=?", (case_id,)).fetchone()
        if not row:
            raise ValueError("Unknown behavior case")
        return BehaviorCase(**json.loads(row[0]))

    def review(self, case_id: str, status: str, corrected_output: str | None = None) -> BehaviorCase:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            case = self.get(case_id)
            answer = case.corrected_output if corrected_output is None else redact(corrected_output)
            updated = replace(case, status=status, corrected_output=answer)
            self._db.execute("UPDATE cases SET payload=? WHERE id=?", (json.dumps(updated.to_dict()), case_id))
            return updated

    def approve(self, case_id: str, corrected_output: str | None = None) -> BehaviorCase:
        return self.review(case_id, "approved", corrected_output)

    def delete(self, case_id: str) -> None:
        with self._db:
            if not self._db.execute("DELETE FROM cases WHERE id=?", (case_id,)).rowcount:
                raise ValueError("Unknown behavior case")
