"""Restore logical tensors to SafeTensors. Publish weights only after readback."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .api import Reader
from .safe import MAX_BLOCK, MAX_HEADER, MAX_MANIFEST, SafeReader, _SIDECARS, _describe


def _write_verified(reader: Reader, stage: Path, manifest: dict) -> Path:
    tensors = tuple(reader.iter_tensors())
    metadata = dict(manifest.get("metadata", {}))
    aliases = dict(manifest.get("aliases", {}))
    header = {"__metadata__": metadata}
    cursor = 0
    for info in tensors:
        if info.name in header or info.byte_order != "little":
            raise ValueError("duplicate/reserved name or unsupported byte order")
        end = cursor + info.logical_size
        entry = dict(dtype=info.dtype, shape=list(info.shape), data_offsets=[cursor, end])
        _describe(info.name, entry)
        header[info.name] = entry
        cursor = end
        if info.alias is not None and aliases.setdefault(info.name, info.alias) != info.alias:
            raise ValueError("conflicting alias")
    for name, target in aliases.items():
        if (not isinstance(name, str) or not name or target not in header
                or target == "__metadata__" or name == target
                or metadata.setdefault("alias:" + name, target) != target):
            raise ValueError("invalid alias")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
        raise ValueError("SafeTensors metadata must contain strings")
    raw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    if len(raw) > MAX_HEADER:
        raise ValueError("header too large")
    path = stage / "model.safetensors"
    expected = hashlib.sha256()
    with path.open("xb") as output:
        output.write(len(raw).to_bytes(8, "little"))
        output.write(raw)
        for info in tensors:
            for offset in range(0, info.logical_size, MAX_BLOCK):
                count = min(MAX_BLOCK, info.logical_size - offset)
                block = reader.read_range(info.name, offset, count)
                if not isinstance(block, bytes) or len(block) != count:
                    raise ValueError("short or invalid tensor read")
                output.write(block)
                expected.update(block)
        output.flush()
        os.fsync(output.fileno())
    restored = SafeReader(path)
    if restored.inspect()["metadata"] != metadata or list(header)[1:] != [
        t.name for t in restored.iter_tensors()
    ]:
        raise ValueError("manifest verification failed")
    actual = hashlib.sha256()
    for info in restored.iter_tensors():
        if header[info.name]["shape"] != list(info.shape) or header[info.name]["dtype"] != info.dtype:
            raise ValueError("descriptor verification failed")
        for offset in range(0, info.logical_size, MAX_BLOCK):
            count = min(MAX_BLOCK, info.logical_size - offset)
            actual.update(restored.read_range(info.name, offset, count))
    if actual.digest() != expected.digest():
        raise ValueError("payload verification failed")
    return path


def export_safe(reader: Reader, path: Path) -> Path:
    """Write one weights file, preserving metadata. Use export_safe_directory for sidecars."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = _write_verified(reader, Path(staging), dict(reader.inspect()))
        os.link(staged, path)
    return path


def export_safe_directory(reader: Reader, path: Path) -> Path:
    """Create a new checkpoint directory. The weights file is the final commit marker."""
    path = Path(path)
    manifest = dict(reader.inspect())
    with TemporaryDirectory(dir=path.parent) as staging:
        stage = Path(staging)
        remaining = MAX_MANIFEST
        files = []
        for name, content in dict(manifest.get("sidecars", {})).items():
            if name not in _SIDECARS or not isinstance(content, str):
                raise ValueError("unsupported sidecar")
            data = content.encode("utf-8")
            if len(data) > min(MAX_HEADER, remaining):
                raise ValueError("sidecar too large")
            remaining -= len(data)
            json.loads(content)
            item = stage / name
            item.write_bytes(data)
            if item.read_bytes() != data:
                raise ValueError("sidecar verification failed")
            files.append(item)
        files.append(_write_verified(reader, stage, manifest))
        path.mkdir(mode=0o700)
        published = []
        try:
            for src in files:
                dest = path / src.name
                os.link(src, dest)
                published.append(dest)
        except BaseException:
            for dest in published:
                dest.unlink(missing_ok=True)
            path.rmdir()
            raise
    return path
