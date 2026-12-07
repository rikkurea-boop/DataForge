from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Mapping
from typing import Any

from dataforge_workbench.diagnostics.catalog import make_finding
from dataforge_workbench.diagnostics.report import DiagnosticReport, canonical_json

API_VERSION = "dataforge.tools.v1"
TOOL_NAMES = (
    "search_corpus",
    "ingest_source",
    "start_job",
    "status",
    "diagnose",
    "list_review_items",
    "export_dataset",
)
# Defensive parser ceiling; per-tool field/page limits remain the locked contract.
MAX_REQUEST_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 64 * 1024
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 50
MAX_CURSOR_BYTES = 2048


class ToolError(ValueError):
    def __init__(self, code: str, *, field: str | None = None):
        self.code = code
        self.field = field
        super().__init__(code)


def validate_envelope(name: str, value: Any) -> dict[str, Any]:
    if name not in TOOL_NAMES or not isinstance(value, Mapping):
        raise ToolError("DF600")
    payload = dict(value)
    if payload.get("schema_version") != API_VERSION:
        raise ToolError("DF600", field="schema_version")
    try:
        encoded = canonical_json(payload).encode("utf-8")
    except (TypeError, ValueError):
        raise ToolError("DF600") from None
    if len(encoded) > MAX_REQUEST_BYTES:
        raise ToolError("DF602")
    return payload


def success(name: str, data: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "schema_version": API_VERSION,
        "tool": name,
        "ok": True,
        "data": dict(data),
        "diagnostics": None,
    }
    if len(canonical_json(result).encode("utf-8")) > MAX_RESPONSE_BYTES:
        raise ToolError("DF602")
    return result


def failure(name: str, code: str, *, field: str | None = None) -> dict[str, Any]:
    evidence = {"field": field} if field else {}
    report = DiagnosticReport.build(
        f"tools.{name}", findings=(make_finding(code, evidence=evidence),)
    )
    return {
        "schema_version": API_VERSION,
        "tool": name,
        "ok": False,
        "data": {},
        "diagnostics": report.as_dict(),
    }


def make_cursor(
    binding: Mapping[str, Any], *, max_bytes: int = MAX_CURSOR_BYTES
) -> str:
    raw = canonical_json(dict(binding)).encode("utf-8")
    checksum = hashlib.sha256(raw).hexdigest()[:24].encode("ascii")
    token = (
        base64.urlsafe_b64encode(raw).rstrip(b"=") + b"." + checksum
    ).decode("ascii")
    if len(token.encode("ascii")) > max_bytes:
        raise ToolError("DF602")
    return token


def read_cursor(
    token: Any,
    expected: Mapping[str, Any],
    *,
    max_bytes: int = MAX_CURSOR_BYTES,
) -> dict[str, Any]:
    if not isinstance(token, str) or len(token) > max_bytes:
        raise ToolError("DF603")
    try:
        encoded, checksum = token.encode("ascii").rsplit(b".", 1)
        raw = base64.urlsafe_b64decode(encoded + b"=" * (-len(encoded) % 4))
        if hashlib.sha256(raw).hexdigest()[:24].encode("ascii") != checksum:
            raise ValueError
        value = json.loads(raw.decode("utf-8", errors="strict"))
        if (
            not isinstance(value, dict)
            or canonical_json(value).encode("utf-8") != raw
            or any(value.get(key) != item for key, item in expected.items())
        ):
            raise ValueError
        return value
    except (UnicodeEncodeError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
        raise ToolError("DF603") from None


def page_limit(
    value: Any,
    *,
    default: int = DEFAULT_PAGE_SIZE,
    maximum: int = MAX_PAGE_SIZE,
) -> int:
    if value is None:
        return default
    if type(value) is not int or not 1 <= value <= maximum:
        raise ToolError("DF602", field="limit")
    return value
