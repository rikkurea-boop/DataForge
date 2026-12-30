"""Bounded, dependency-free SafeTensors reader. Inputs never select executable code."""

from __future__ import annotations

import json
import os
from pathlib import Path, PureWindowsPath

from .api import TensorInfo

MAX_BLOCK = 32 << 20
MAX_HEADER = 32 << 20
MAX_MANIFEST = 128 << 20
_WIDTH = {
    name: width
    for width, names in (
        (1, "BOOL U8 I8 F8_E4M3 F8_E5M2 F8_E8M0"),
        (2, "U16 I16 BF16 F16"),
        (4, "U32 I32 F32"),
        (8, "U64 I64 F64 C64"),
    )
    for name in names.split()
}
_SIDECARS = ("config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "generation_config.json")


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _parse(raw):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc
    if not isinstance(obj, dict):
        raise ValueError("expected object")
    return obj


def _natural(n):
    return type(n) is int and 0 <= n < 1 << 63


def _describe(name, entry):
    if not isinstance(entry, dict):
        raise ValueError("invalid tensor entry")
    shape, dtype, offsets = (entry.get(k) for k in ("shape", "dtype", "data_offsets"))
    if not isinstance(dtype, str) or dtype not in _WIDTH:
        raise ValueError("unsupported dtype")
    if not isinstance(shape, list) or len(shape) > 128 or not all(map(_natural, shape)):
        raise ValueError("invalid shape")
    if not isinstance(offsets, list) or len(offsets) != 2 or not all(map(_natural, offsets)):
        raise ValueError("invalid offsets")
    size = _WIDTH[dtype]
    for dim in shape:
        size *= dim
    start, end = offsets
    if end - start != size:
        raise ValueError("wrong tensor size")
    return TensorInfo(name, tuple(shape), dtype, size), start, end


class SafeReader:
    def __init__(self, path: Path):
        path = Path(path)
        if path.is_dir():
            idx = path / "model.safetensors.index.json"
            path = idx if idx.exists() or idx.is_symlink() else path / "model.safetensors"
        self.root = path.parent.resolve(strict=True)
        self._remaining = MAX_MANIFEST
        self._ranges = {}
        self._metadata = {}
        self._sidecars = {}
        self._infos = {}
        self._total = 0
        declared = None
        if path.name.endswith(".index.json"):
            index = _parse(self._small(path.name))
            mapping = index.get("weight_map")
            if not isinstance(mapping, dict) or not mapping or not all(
                isinstance(v, str) and v.endswith(".safetensors") for v in mapping.values()
            ):
                raise ValueError("invalid weight_map")
            meta = index.get("metadata", {})
            if not isinstance(meta, dict):
                raise ValueError("invalid index metadata")
            declared = meta.get("total_size")
            if "total_size" in meta and not _natural(declared):
                raise ValueError("invalid total_size")
            self._shards = sorted(set(mapping.values()))
            for shard in self._shards:
                self._load(shard, mapping)
            if self._infos.keys() != mapping.keys() or declared not in (None, self._total):
                raise ValueError("index mismatch")
        else:
            self._shards = [path.name]
            self._load(path.name, None)
        for name in _SIDECARS:
            if (self.root / name).exists() or (self.root / name).is_symlink():
                self._sidecars[name] = self._small(name).decode("utf-8")
        self._aliases = {k[6:]: v for k, v in self._metadata.items()
                         if k.startswith("alias:") and k[6:] and v in self._infos
                         and k[6:] not in self._infos}

    def _file(self, name):
        if not name or PureWindowsPath(name).anchor or "\\" in name or ":" in name:
            raise ValueError("unsafe shard name")
        path = self.root / name
        if ".." in Path(name).parts or not path.resolve().is_relative_to(self.root):
            raise ValueError("path escapes checkpoint")
        if not path.is_file():
            raise ValueError("missing checkpoint file")
        return path.resolve(strict=True)

    def _small(self, name):
        path = self._file(name)
        limit = min(MAX_HEADER, self._remaining)
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("manifest budget exceeded")
        self._remaining -= len(data)
        return data

    def _load(self, name, mapping):
        path = self._file(name)
        stat = path.stat()
        with path.open("rb") as stream:
            prefix = stream.read(8)
            size = int.from_bytes(prefix, "little")
            if len(prefix) != 8 or not 0 < size <= min(MAX_HEADER, self._remaining):
                raise ValueError("invalid header size")
            self._remaining -= size
            raw = stream.read(size)
            if len(raw) != size or not raw.startswith(b"{"):
                raise ValueError("invalid header")
            header = _parse(raw)
        meta = header.pop("__metadata__", {})
        if not isinstance(meta, dict):
            raise ValueError("invalid metadata")
        for key, value in meta.items():
            if not isinstance(value, str) or self._metadata.setdefault(key, value) != value:
                raise ValueError("invalid or conflicting metadata")
        ranges = []
        for key, entry in header.items():
            if key in self._infos or (mapping is not None and mapping.get(key) != name):
                raise ValueError("duplicate or misplaced tensor")
            info, start, end = _describe(key, entry)
            ranges.append((start, end))
            self._infos[key] = info
            self._ranges[key] = (name, 8 + size + start, stat)
        cursor = 0
        for start, end in sorted(ranges):
            if start != cursor:
                raise ValueError("gap or overlap")
            cursor = end
        if cursor + 8 + size != stat.st_size:
            raise ValueError("inconsistent payload length")
        self._total += cursor

    def inspect(self):
        return dict(metadata=dict(self._metadata), sidecars=dict(self._sidecars),
                    aliases=dict(self._aliases), shards=list(self._shards), total_size=self._total)

    def iter_tensors(self):
        return iter(self._infos.values())

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        if (not _natural(offset) or not _natural(length) or length > MAX_BLOCK
                or offset + length > self._infos[name].logical_size):
            raise ValueError("invalid read range")
        shard, start, expected = self._ranges[name]
        with self._file(shard).open("rb") as stream:
            actual = os.fstat(stream.fileno())
            if (not os.path.samestat(actual, expected) or actual.st_size != expected.st_size
                    or actual.st_mtime_ns != expected.st_mtime_ns):
                raise ValueError("checkpoint changed")
            stream.seek(start + offset)
            data = stream.read(length)
        if len(data) != length:
            raise ValueError("truncated payload")
        return data
