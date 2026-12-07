from __future__ import annotations

import json
from collections.abc import Mapping
from typing import BinaryIO

from .models import (
    ASYNC_JOB_STATES,
    HEALTH_STATES,
    PLUGIN_PROTOCOL,
    PluginError,
)

MAX_FRAME_BYTES = 1024 * 1024
ASYNC_JOB_OPERATIONS = frozenset({"prepare_job", "start", "status", "cancel"})
_FORBIDDEN_SECRET_KEYS = frozenset(
    {"value", "secret", "token", "api_key", "password", "resolved_value", "resolved_secrets"}
)
_ALLOWED_SECRET_HANDLE_KEYS = frozenset({"handle_id", "scope", "provider", "kind"})
_MAX_SECRET_HANDLE_FIELD_LEN = 256


def encode_frame(value: Mapping[str, object]) -> bytes:
    try:
        payload = json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError):
        raise PluginError("protocol_invalid") from None
    if not payload or len(payload) > MAX_FRAME_BYTES:
        raise PluginError("protocol_invalid")
    return len(payload).to_bytes(4, "big") + payload


def read_frame(stream: BinaryIO) -> dict[str, object] | None:
    prefix = _read_exact(stream, 4, boundary=True)
    if prefix is None:
        return None
    size = int.from_bytes(prefix, "big")
    if size == 0 or size > MAX_FRAME_BYTES:
        raise PluginError("protocol_invalid")
    raw = _read_exact(stream, size, boundary=False)
    assert raw is not None
    try:
        value = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_unique_pairs,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError()),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
        raise PluginError("protocol_invalid") from None
    if not isinstance(value, dict):
        raise PluginError("protocol_invalid")
    return value


def _read_exact(stream: BinaryIO, size: int, *, boundary: bool) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            if boundary and not chunks:
                return None
            raise PluginError("protocol_invalid")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate key")
        value[key] = item
    return value


def validate_envelope(value: dict[str, object], expected_type: str) -> None:
    if value.get("protocol") != PLUGIN_PROTOCOL or value.get("type") != expected_type:
        raise PluginError("protocol_invalid")


def validate_secret_handles(value: object) -> list[dict[str, object]]:
    """Validate opaque secret handle references without accepting raw secret values."""
    if not isinstance(value, (list, tuple)):
        raise PluginError("protocol_invalid")
    normalized: list[dict[str, object]] = []
    for item in value:
        if isinstance(item, str):
            if not item or "\x00" in item or len(item) > _MAX_SECRET_HANDLE_FIELD_LEN:
                raise PluginError("protocol_invalid")
            normalized.append({"handle_id": item})
        elif isinstance(item, Mapping):
            clean_item: dict[str, object] = {}
            for key, field_value in item.items():
                if not isinstance(key, str):
                    raise PluginError("protocol_invalid")
                if key.lower() in _FORBIDDEN_SECRET_KEYS or key not in _ALLOWED_SECRET_HANDLE_KEYS:
                    raise PluginError("protocol_invalid")
                if (
                    not isinstance(field_value, str)
                    or not field_value
                    or "\x00" in field_value
                    or len(field_value) > _MAX_SECRET_HANDLE_FIELD_LEN
                ):
                    raise PluginError("protocol_invalid")
                clean_item[key] = field_value
            if "handle_id" not in clean_item:
                raise PluginError("protocol_invalid")
            normalized.append(clean_item)
        else:
            raise PluginError("protocol_invalid")
    return normalized


def normalize_health_result(result: Mapping[str, object]) -> dict[str, object]:
    """Validate and normalize v1 and multi-level v2 health responses."""
    if not isinstance(result, Mapping):
        raise PluginError("health_failed")
    if not set(result) <= {"state", "capabilities"}:
        raise PluginError("health_failed")
    state = result.get("state")
    if not isinstance(state, str) or state not in HEALTH_STATES:
        raise PluginError("health_failed")
    normalized: dict[str, object] = {"state": state}
    if "capabilities" not in result:
        return normalized
    raw_caps = result.get("capabilities")
    if not isinstance(raw_caps, Mapping):
        raise PluginError("health_failed")
    capabilities: dict[str, dict[str, str]] = {}
    for cap, info in raw_caps.items():
        if not isinstance(cap, str) or not cap or not isinstance(info, Mapping):
            raise PluginError("health_failed")
        cap_state = info.get("state")
        if not isinstance(cap_state, str) or cap_state not in HEALTH_STATES:
            raise PluginError("health_failed")
        entry: dict[str, str] = {"state": cap_state}
        reason = info.get("reason")
        if reason is not None:
            if not isinstance(reason, str):
                raise PluginError("health_failed")
            entry["reason"] = reason
        capabilities[cap] = entry
    normalized["capabilities"] = capabilities
    return normalized


def normalize_job_result(operation: str, result: Mapping[str, object]) -> dict[str, object]:
    """Validate and normalize async job lifecycle responses."""
    if not isinstance(result, Mapping):
        raise PluginError("protocol_invalid")
    job_id = result.get("job_id")
    if not isinstance(job_id, str) or not job_id or "\x00" in job_id:
        raise PluginError("protocol_invalid")
    default_state = {
        "prepare_job": "pending",
        "start": "running",
        "cancel": "cancelled",
    }.get(operation)
    state = result.get("state", default_state)
    if not isinstance(state, str) or state not in ASYNC_JOB_STATES:
        raise PluginError("protocol_invalid")
    normalized = {str(k): v for k, v in result.items()}
    normalized["job_id"] = job_id
    normalized["state"] = state
    if "progress" in normalized:
        progress = normalized["progress"]
        if isinstance(progress, bool) or not isinstance(progress, (Mapping, int, float)):
            raise PluginError("protocol_invalid")
    if "metrics" in normalized and not isinstance(normalized["metrics"], Mapping):
        raise PluginError("protocol_invalid")
    for ref_key in ("staging_outputs", "output_refs"):
        if ref_key in normalized:
            refs = normalized[ref_key]
            if not isinstance(refs, (list, tuple)):
                raise PluginError("protocol_invalid")
            normalized[ref_key] = list(refs)
    return normalized
