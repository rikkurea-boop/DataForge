from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from dataforge_workbench.domain.diagnostic import JsonValue

_SECRET_KEYS = {
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "access_key",
    "refresh_token",
}
_AUTH_SCHEME = re.compile(r"(?i)(\b(?:bearer|basic)\s+)[^\s,;]+")
_URI_USERINFO = re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://)[^/@\s]+@")
_URL_QUERY_OR_FRAGMENT = re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://[^\s?#\"'<>]+)[?#][^\s\"'<>]*")
_TOKEN_PREFIX = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{6,}|(?:hf|ghp|gho|ghs|ghu|github_pat)_[A-Za-z0-9_-]{4,})"
)


def _normalized_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")


def _sanitize_string(value: str) -> str:
    value = _AUTH_SCHEME.sub(r"\1<redacted>", value)
    value = _URI_USERINFO.sub(r"\1<redacted>@", value)
    value = _URL_QUERY_OR_FRAGMENT.sub(r"\1", value)
    return _TOKEN_PREFIX.sub("<redacted>", value)


def redact_json(value: Any, *, path: str = "", redacted_fields: list[str] | None = None) -> JsonValue:
    fields = redacted_fields if redacted_fields is not None else []
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, child in value.items():
            safe_key = str(key)
            child_path = f"{path}.{safe_key}" if path else safe_key
            if _normalized_key(safe_key) in _SECRET_KEYS:
                result[safe_key] = "<redacted>"
                fields.append(child_path)
            else:
                result[safe_key] = redact_json(child, path=child_path, redacted_fields=fields)
        return result
    if isinstance(value, (list, tuple)):
        return [
            redact_json(child, path=f"{path}[{index}]", redacted_fields=fields)
            for index, child in enumerate(value)
        ]
    if isinstance(value, str):
        return _sanitize_string(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _sanitize_string(str(value))


def redact_evidence(evidence: Mapping[str, Any]) -> tuple[dict[str, JsonValue], tuple[str, ...]]:
    fields: list[str] = []
    redacted = redact_json(evidence, redacted_fields=fields)
    return dict(redacted), tuple(fields)
