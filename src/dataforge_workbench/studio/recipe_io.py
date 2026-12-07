"""Read and write inert, versioned Studio training presets."""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Mapping
from typing import Any

from dataforge_workbench.state.repository import canonical_json

from .models import StudioError, require_text
from .training_config import (
    TARGET_FAMILIES,
    ProTrainingConfig,
    parse_pro_training_config,
)

TRAINING_PRESET_SCHEMA_VERSION = "dataforge.training_preset.v1"
_MAX_PRESET_BYTES = 65_536
_MAX_DEPTH = 8
_PRESET_KEYS = frozenset({"schema_version", "name", "notes", "target_family", "pro_config", "hyperparameters"})
_HYPERPARAMETER_KEYS = frozenset({
    "epochs", "lora_r", "lora_alpha", "learning_rate", "max_seq_length", "batch_size", "runtime_spec", "src_lang",
    "tgt_lang", "lisa_layers", "training_objective", "beta", "preference_source", "pair_trait_filter", "min_pixels",
    "max_pixels", "max_duration_ms", "load_in_4bit",
})
_CONTROL_CATEGORIES = ("Cc", "Cf")


def _check_size(raw_json: str, limit: int) -> None:
    if not isinstance(raw_json, str):
        raise StudioError("DF618", "Training preset must be a JSON string")
    try:
        if len(raw_json) > limit or len(raw_json.encode("utf-8")) > limit:
            raise StudioError("DF618", f"Training preset exceeds {limit} bytes")
    except UnicodeError:
        raise StudioError("DF618", "Training preset must contain valid Unicode") from None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StudioError("DF618", f"Duplicate key in training preset: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise StudioError("DF618", f"Non-finite JSON number in training preset: {value}")


def _check_container_depth(value: Any) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if not isinstance(current, (Mapping, list, tuple)):
            continue
        if depth >= _MAX_DEPTH:
            raise StudioError("DF618", f"Training preset nesting must be at most {_MAX_DEPTH} levels")
        children = current.values() if isinstance(current, Mapping) else current
        next_depth = depth + 1
        for child in children:
            if isinstance(child, (Mapping, list, tuple)):
                stack.append((child, next_depth))


def _json_value(value: Any, depth: int = 0) -> Any:
    """Copy plain JSON data and bound container depth, including metadata."""
    if isinstance(value, (Mapping, list, tuple)):
        if depth >= _MAX_DEPTH:
            raise StudioError("DF618", f"Training preset nesting must be at most {_MAX_DEPTH} levels")
        if isinstance(value, Mapping):
            result = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise StudioError("DF618", "Training preset keys must be strings")
                result[_json_value(key)] = _json_value(item, depth + 1)
            return result
        return [_json_value(item, depth + 1) for item in value]
    if isinstance(value, str):
        if any(unicodedata.category(char) in _CONTROL_CATEGORIES for char in value):
            raise StudioError("DF618", "Training preset keys and structured values must not contain control or format characters")
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise StudioError("DF618", "Training preset must contain valid Unicode") from None
        return value
    if value is None or isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return value
    raise StudioError("DF618", "Training preset values must be finite JSON data")


def _metadata_text(value: Any, name: str, max_chars: int) -> str:
    if not isinstance(value, str):
        raise StudioError("DF618", f"{name} must be a string")
    cleaned = "".join(char for char in value if unicodedata.category(char) not in _CONTROL_CATEGORIES).strip()
    return require_text(cleaned, name, max_chars=max_chars) if cleaned else ""


def _normalize_preset(payload: Any) -> dict[str, Any]:
    _check_container_depth(payload)
    if not isinstance(payload, dict):
        raise StudioError("DF618", "Training preset must be a JSON object")
    payload = _json_value({
        **payload,
        "name": _metadata_text(payload.get("name", ""), "name", 128),
        "notes": _metadata_text(payload.get("notes", ""), "notes", 4096),
    })
    if payload.keys() - _PRESET_KEYS:
        raise StudioError("DF618", "Training preset contains unknown top-level fields")
    if payload.get("schema_version") != TRAINING_PRESET_SCHEMA_VERSION:
        raise StudioError("DF618", "Unsupported training preset schema_version")
    target_family = require_text(payload.get("target_family", "text_causal"), "target_family", max_chars=32)
    if target_family not in TARGET_FAMILIES:
        raise StudioError("DF618", "Unsupported training preset target_family")
    raw_config = payload.get("pro_config")
    if not isinstance(raw_config, dict):
        raise StudioError("DF618", "Training preset pro_config must be a JSON object")
    hyperparameters = payload.get("hyperparameters", {})
    if not isinstance(hyperparameters, dict):
        raise StudioError("DF618", "Training preset hyperparameters must be a JSON object")
    if hyperparameters.keys() - _HYPERPARAMETER_KEYS:
        raise StudioError("DF618", "Training preset hyperparameters contains unknown fields")
    for key, value in hyperparameters.items():
        if isinstance(value, (dict, list)):
            raise StudioError("DF618", "Training preset hyperparameters must contain only scalar values")
        if key == "load_in_4bit":
            if not isinstance(value, bool):
                raise StudioError("DF618", "Training preset hyperparameter 'load_in_4bit' must be a boolean")
        elif isinstance(value, bool):
            raise StudioError("DF618", f"Training preset hyperparameter {key!r} does not accept a boolean")
    return {
        "schema_version": TRAINING_PRESET_SCHEMA_VERSION,
        "name": payload["name"],
        "target_family": target_family,
        "notes": payload["notes"],
        "pro_config": parse_pro_training_config(raw_config),
        "hyperparameters": hyperparameters,
    }


def _encode_preset(
    pro_config: ProTrainingConfig,
    *,
    name: str = "",
    target_family: str = "text_causal",
    notes: str = "",
    hyperparameters: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    preset = _normalize_preset({
        "schema_version": TRAINING_PRESET_SCHEMA_VERSION,
        "name": name,
        "target_family": target_family,
        "notes": notes,
        "pro_config": pro_config.to_canonical_dict(),
        "hyperparameters": {} if hyperparameters is None else hyperparameters,
    })
    preset["pro_config"] = preset["pro_config"].to_canonical_dict()
    try:
        encoded = canonical_json(preset)
    except ValueError as exc:
        raise StudioError("DF618", "Training preset could not be encoded as JSON") from exc
    _check_size(encoded, _MAX_PRESET_BYTES)
    return preset, encoded


def export_training_preset(
    pro_config: ProTrainingConfig,
    *,
    name: str = "",
    target_family: str = "text_causal",
    notes: str = "",
    hyperparameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a preset made entirely of JSON-compatible data."""
    preset, _ = _encode_preset(
        pro_config, name=name, target_family=target_family, notes=notes, hyperparameters=hyperparameters,
    )
    return preset


def dumps_training_preset(pro_config: ProTrainingConfig, **metadata: Any) -> str:
    """Serialize a preset with the same metadata arguments as export_training_preset."""
    _, encoded = _encode_preset(pro_config, **metadata)
    return encoded


def parse_training_preset_json(raw_json: str, *, max_bytes: int = _MAX_PRESET_BYTES) -> dict[str, Any]:
    """Decode JSON data and return its validated ProTrainingConfig and metadata."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise StudioError("DF618", "max_bytes must be a positive integer")
    _check_size(raw_json, min(max_bytes, _MAX_PRESET_BYTES))
    try:
        payload = json.loads(raw_json, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except RecursionError:
        raise StudioError("DF618", f"Training preset nesting must be at most {_MAX_DEPTH} levels") from None
    except ValueError as exc:
        raise StudioError("DF618", "Invalid training preset JSON") from exc
    return _normalize_preset(payload)
