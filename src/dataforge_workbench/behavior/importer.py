"""Explicit, all-or-nothing import of JSON or JSONL failures and chat turns."""

from __future__ import annotations

import io
import json
import re
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dataforge_workbench.impact.report_export import redact_provenance
from dataforge_workbench.security.secrets import redact_secret_text

if TYPE_CHECKING:
    from .store import BehaviorStore

MAX_TRANSCRIPT_BYTES = 64 * 1024 * 1024

_PRIVATE = re.compile(
    r"""(?i)(?:[a-z]:)?[/\\]+(?:users|home)[/\\]+[^"'\r\n<>]*"""
    r"""|\b[a-z][a-z0-9+.-]*://[^/\s"'<>]+@"""
    r"""|(?<![\w.%+\-])[\w.%+\-]+@[\w.\-]+"""
    r"""|\b(?:api[-_ ]?key|(?:api[-_ ]?|auth[-_ ]?)?token)["']?\s*[:=]\s*"""
    r"""(?:"(?:[^"\\]|\\.)*(?:"|\Z)|'(?:[^'\\]|\\.)*(?:'|\Z)|[^\s,"'&}]+)"""
)
_SECRET_FIELD = re.compile(
    r"(?i)(?:.*[-_])?(?:token|secret|api[-_]?key|password|authorization|apiToken|authToken)$"
)


def redact(value: Any) -> Any:
    if isinstance(value, str):
        return redact_provenance(_PRIVATE.sub("[REDACTED]", redact_secret_text(value)))
    if isinstance(value, dict):
        return {
            redact(key): "[REDACTED]" if _SECRET_FIELD.fullmatch(key) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def _extract_list_of_dicts(value: Any, field_name: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"Invalid {field_name}")
    return [dict(item) for item in value]


def _failures(data: Any):
    rows = data if isinstance(data, list) else [data]
    if rows and isinstance(rows[0], dict) and "role" in rows[0]:
        rows = [{"messages": rows}]
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Expected transcript objects")
        metadata = {key: row[key] for key in ("model_id", "model_sha256", "runtime_attestation") if key in row}
        if "task" in row and row["task"] is not None:
            metadata["task"] = row["task"]
        metadata["expected_rule"] = row.get("expected_rule", row.get("rubric"))
        row_tool_calls = _extract_list_of_dicts(row.get("tool_calls"), "tool_calls")
        row_tool_results = _extract_list_of_dicts(row.get("tool_results"), "tool_results")
        if "messages" not in row:
            yield dict(
                metadata,
                prompt=row.get("prompt"),
                bad_output=row.get("bad_output", row.get("output")),
                context_messages=_extract_list_of_dicts(row.get("context_messages"), "context_messages"),
                tool_calls=row_tool_calls,
                tool_results=row_tool_results,
            )
            continue
        messages = row["messages"]
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError("Invalid messages")
        user_indices = [idx for idx, msg in enumerate(messages) if msg.get("role") == "user"]
        found = False
        for pos, user_idx in enumerate(user_indices):
            next_user_idx = user_indices[pos + 1] if pos + 1 < len(user_indices) else len(messages)
            turn = messages[user_idx + 1 : next_user_idx]
            assistant_indices = [i for i, m in enumerate(turn) if m.get("role") == "assistant"]
            if not assistant_indices:
                continue
            final_assistant_rel = assistant_indices[-1]
            turn_tool_calls = list(row_tool_calls)
            turn_tool_results = list(row_tool_results)
            for msg in turn[: final_assistant_rel + 1]:
                role = msg.get("role")
                if role == "assistant" and msg.get("tool_calls") is not None:
                    turn_tool_calls.extend(_extract_list_of_dicts(msg.get("tool_calls"), "tool_calls"))
                elif role in ("tool", "tool_result"):
                    turn_tool_results.append(dict(msg))
                if msg.get("tool_results") is not None:
                    turn_tool_results.extend(_extract_list_of_dicts(msg.get("tool_results"), "tool_results"))
            reply = turn[final_assistant_rel]
            bad_output = reply.get("content")
            if bad_output is None and turn_tool_calls:
                bad_output = ""
            prior_context = [dict(m) for m in messages[:user_idx]]
            yield dict(
                metadata,
                prompt=messages[user_idx].get("content"),
                bad_output=bad_output,
                context_messages=prior_context,
                tool_calls=turn_tool_calls,
                tool_results=turn_tool_results,
            )
            found = True
        if not found:
            raise ValueError("No user/assistant pair in transcript")


def _read_bounded_text(path: Path, max_bytes: int) -> str:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError("Transcript must be a regular non-symlink file")
    limit_mib = max(1, max_bytes // (1024 * 1024))
    if st.st_size > max_bytes:
        raise ValueError(f"Transcript file exceeds {limit_mib} MiB limit")
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"Transcript file exceeds {limit_mib} MiB limit")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Malformed UTF-8 transcript: {exc}") from None


def _parse_jsonl_lines(text: str) -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = []
    for line_no, raw_line in enumerate(io.StringIO(text), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rows.append((f"line {line_no}", json.loads(line)))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSONL at line {line_no}: {exc.msg}") from None
    return rows


def _parse_transcript_rows(text: str, suffix: str) -> list[tuple[str, Any]]:
    if suffix == ".jsonl":
        tagged = _parse_jsonl_lines(text)
        if tagged and isinstance(tagged[0][1], dict) and "role" in tagged[0][1]:
            return [(tagged[0][0], {"messages": [item for _, item in tagged]})]
        return tagged
    try:
        data = json.loads(text)
    except json.JSONDecodeError as json_err:
        first_line = next((line.strip() for line in io.StringIO(text) if line.strip()), "")
        looks_like_jsonl = False
        if first_line:
            try:
                json.loads(first_line)
                looks_like_jsonl = True
            except json.JSONDecodeError:
                looks_like_jsonl = False
        if looks_like_jsonl:
            tagged = _parse_jsonl_lines(text)
            if tagged and isinstance(tagged[0][1], dict) and "role" in tagged[0][1]:
                return [(tagged[0][0], {"messages": [item for _, item in tagged]})]
            return tagged
        raise ValueError(f"Malformed JSON at line {json_err.lineno}: {json_err.msg}") from None
    rows = data if isinstance(data, list) else [data]
    if rows and isinstance(rows[0], dict) and "role" in rows[0]:
        return [("line 1", {"messages": rows})]
    return [(f"row {idx}", row) for idx, row in enumerate(rows, 1)]


def import_transcript(
    store: BehaviorStore,
    path: str | Path,
    *,
    split: str = "train",
    max_bytes: int = MAX_TRANSCRIPT_BYTES,
):
    target = Path(path)
    text = _read_bounded_text(target, max_bytes)
    tagged_rows = _parse_transcript_rows(text, target.suffix.lower())
    # Parse, validate, and redact every row BEFORE opening the SQLite transaction.
    cases = []
    for label, row in tagged_rows:
        try:
            extracted = list(_failures([row]))
            for item in extracted:
                cases.append(store._prepare(**item, split=split, source="hermes_import"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid transcript at {label}: {exc}") from None
    return store._insert_cases(cases)
