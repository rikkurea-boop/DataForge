"""Version 1 declarative format validation and metadata-only planning."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import asdict
from fnmatch import fnmatchcase

from .api import FormatRef, TensorInfo

_FIELDS = frozenset({
    "schema_version", "id", "version", "container", "magic_hex",
    "alignment", "block_bytes", "default_codec", "rules",
})
_MAX = (1 << 63) - 1


def _require(ok: bool, path: str, reason: str) -> None:
    if not ok:
        raise ValueError(f"SPEC_INVALID {path}: {reason}")


def _fields(value: dict, keys: frozenset[str], path: str) -> None:
    _require(type(value) is dict, path, "object required")
    for key in value:
        _require(key in keys, f"{path}.{key}", "unknown field")
    for key in sorted(keys):
        _require(key in value, f"{path}.{key}", "required field")


def _integer(value: int, path: str, low: int, high: int) -> None:
    _require(type(value) is int and low <= value <= high, path, f"integer in [{low}, {high}]")


def _codec(value: str, path: str) -> None:
    _require(value in ("raw", "zlib"), path, "unknown codec")


def validate(spec: dict) -> dict:
    """Check the closed JSON schema and return an independent copy."""
    _fields(spec, _FIELDS, "$")
    _integer(spec["schema_version"], "$.schema_version", 1, 1)
    for key in ("id", "version", "magic_hex"):
        value = spec[key]
        _require(type(value) is str and len(value) <= 129, f"$.{key}", "short string required")
    namespace, _, name = spec["id"].partition(".")
    try:
        FormatRef(namespace, name, spec["version"])
    except ValueError as exc:
        path = "$.version" if "major" in str(exc) else "$.id"
        raise ValueError(f"SPEC_INVALID {path}: {exc}") from exc
    _require(spec["container"] == "indexed_v1", "$.container", "expected indexed_v1")
    _require(bool(re.fullmatch("[0-9a-fA-F]{16}", spec["magic_hex"])), "$.magic_hex", "8 bytes")
    alignment = spec["alignment"]
    _integer(alignment, "$.alignment", 1, 1 << 20)
    _require(alignment & (alignment - 1) == 0, "$.alignment", "expected power of two")
    _integer(spec["block_bytes"], "$.block_bytes", 1, 32 << 20)
    _codec(spec["default_codec"], "$.default_codec")
    rules = spec["rules"]
    _require(type(rules) is list and len(rules) <= 256, "$.rules", "expected up to 256 rules")
    seen = set()
    for i, rule in enumerate(rules):
        path = f"$.rules[{i}]"
        _fields(rule, frozenset({"glob", "group", "codec"}), path)
        glob = rule["glob"]
        _require(type(glob) is str and 0 < len(glob) <= 256, path + ".glob", "invalid pattern")
        _require(glob not in seen, path + ".glob", "duplicate pattern")
        seen.add(glob)
        _integer(rule["group"], path + ".group", 0, 65535)
        _codec(rule["codec"], path + ".codec")
    return {**spec, "rules": [dict(r) for r in rules]}


def plan(spec: dict, tensors: Iterable[TensorInfo], *, source_digest: str | None = None) -> dict:
    """Compute offsets without allocating blocks. Bind source_digest before execution."""
    spec = validate(spec)
    rules = spec["rules"]
    counts = [0] * len(rules)
    names = set()
    rows = []
    blocks = 0
    size = spec["block_bytes"]
    align = spec["alignment"]
    for tensor in tensors:
        _require(tensor.name not in names, "$.tensors", f"duplicate tensor {tensor.name}")
        names.add(tensor.name)
        matches = [i for i, rule in enumerate(rules) if fnmatchcase(tensor.name, rule["glob"])]
        _require(len(matches) <= 1, "$.rules", f"conflict on {tensor.name}: {matches}")
        group, codec = 1, spec["default_codec"]
        if matches:
            i = matches[0]
            counts[i] += 1
            group, codec = rules[i]["group"], rules[i]["codec"]
        nblocks = (tensor.logical_size + size - 1) // size
        blocks += nblocks
        _require(blocks <= 1_000_000 and len(rows) < 100_000, "$.tensors", "index too large")
        rows.append({**asdict(tensor), "group": group, "codec": codec, "blocks": nblocks})
    rows.sort(key=lambda row: (row["group"], row["name"].encode("utf-8")))
    cursor = 8
    for row in rows:
        row["offset"] = None
        if not row["blocks"] or cursor is None:
            continue
        start = (cursor + align - 1) // align * align
        row["offset"] = start
        if row["codec"] == "zlib":
            cursor = None
        else:
            padding = (-size) % align
            cursor = start + row["logical_size"] + (row["blocks"] - 1) * padding
            _require(cursor <= _MAX, "$.tensors", "offset overflow")
    result = {
        "spec": spec, "tensors": rows, "rule_matches": counts, "source_digest": source_digest,
        "index_at_end": True, "index_offset": cursor,
    }
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    result["digest"] = hashlib.sha256(encoded.encode()).hexdigest()
    return result
