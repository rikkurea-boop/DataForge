"""Lossless indexed_v1 reference container. Block checksums cover decoded bytes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import tempfile
import zlib
from copy import deepcopy
from pathlib import Path

from .api import Reader, TensorInfo
from .safe import MAX_BLOCK, _natural, _parse
from .spec import plan, validate

_FOOTER = struct.Struct("<Q32s8s")
_MARKER = b"DFIDX001"
_MAX_INDEX = 128 << 20


def _check(ok):
    if not ok:
        raise ValueError("invalid indexed_v1 data")


def _cancelled(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("packing cancelled")


def _encode(stream, reader, job, cancel):
    spec = job["spec"]
    block_size = spec["block_bytes"]
    index = {"spec": spec, "metadata": dict(reader.inspect()), "tensors": []}
    stream.write(bytes.fromhex(spec["magic_hex"]))
    for row in job["tensors"]:
        blocks = []
        index["tensors"].append({**row, "blocks": blocks})
        for pos in range(0, row["logical_size"], block_size):
            _cancelled(cancel)
            n = min(block_size, row["logical_size"] - pos)
            data = reader.read_range(row["name"], pos, n)
            _check(len(data) == n)
            payload = zlib.compress(data) if row["codec"] == "zlib" else data
            stream.write(bytes(-stream.tell() % spec["alignment"]))
            blocks.append(dict(offset=stream.tell(), encoded_bytes=len(payload),
                               decoded_bytes=n, codec=row["codec"],
                               sha256=hashlib.sha256(data).hexdigest()))
            stream.write(payload)
    raw = json.dumps(index, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode()
    _check(len(raw) <= _MAX_INDEX)
    stream.write(raw)
    stream.write(_FOOTER.pack(len(raw), hashlib.sha256(raw).digest(), _MARKER))


def pack(reader: Reader, spec: dict, path: Path, *, cancel=None) -> Path:
    """Publish only a verified file. Hard-link creation fails if the target exists."""
    path = Path(path)
    _cancelled(cancel)
    job = plan(spec, reader.iter_tensors())
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            _encode(stream, reader, job, cancel)
            stream.flush()
            os.fsync(stream.fileno())
        IndexedReader(tmp).verify(cancel=cancel)
        _cancelled(cancel)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


class IndexedReader:
    """Read selected blocks lazily. Use verify() to audit every payload and pad."""

    def __init__(self, path: Path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            self._stat = os.fstat(stream.fileno())
            size = self._stat.st_size
            _check(size >= 8 + _FOOTER.size)
            magic = stream.read(8)
            stream.seek(-_FOOTER.size, 2)
            n, digest, marker = _FOOTER.unpack(stream.read(_FOOTER.size))
            _check(marker == _MARKER and 0 < n <= min(_MAX_INDEX, size - 8 - _FOOTER.size))
            start = size - _FOOTER.size - n
            stream.seek(start)
            raw = stream.read(n)
            _check(len(raw) == n and hashlib.sha256(raw).digest() == digest)
        try:
            self._load(_parse(raw), start, magic)
        except (KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError("malformed indexed_v1 index") from exc

    def _load(self, index, start, magic):
        spec = self._spec = validate(index["spec"])
        _check(magic == bytes.fromhex(spec["magic_hex"]))
        self._metadata = index["metadata"]
        rows = index["tensors"]
        _check(isinstance(self._metadata, dict) and isinstance(rows, list))
        infos = []
        for row in rows:
            _check(isinstance(row["shape"], list) and len(row["shape"]) <= 128)
            _check(isinstance(row["name"], str) and isinstance(row["dtype"], str))
            _check(row["alias"] is None or isinstance(row["alias"], str))
            infos.append(TensorInfo(row["name"], tuple(row["shape"]), row["dtype"],
                                    row["logical_size"], row["byte_order"], row["alias"]))
        expected = plan(spec, infos)["tensors"]
        self._infos = {info.name: info for info in infos}
        self._blocks = {}
        cursor = 8
        for row, desc in zip(rows, expected, strict=True):
            blocks = row["blocks"]
            _check(isinstance(blocks, list) and len(blocks) == desc["blocks"])
            _check({**row, "shape": tuple(row["shape"]), "blocks": len(blocks)} == desc)
            self._blocks[row["name"]] = blocks
            remaining = desc["logical_size"]
            for block in blocks:
                pad = -cursor % spec["alignment"]
                n = min(remaining, spec["block_bytes"])
                length = block["encoded_bytes"]
                _check(_natural(block["offset"]) and block["offset"] == cursor + pad)
                _check(_natural(block["decoded_bytes"]) and block["decoded_bytes"] == n)
                _check(_natural(length) and 0 < length <= n + (n >> 8) + 64)
                _check(block["codec"] == desc["codec"])
                _check(desc["codec"] != "raw" or length == n)
                _check(re.fullmatch("[0-9a-f]{64}", block["sha256"]))
                cursor += pad + length
                _check(cursor <= start)
                block["_padding"] = pad
                remaining -= n
        _check(cursor == start)

    @property
    def spec(self):
        return deepcopy(self._spec)

    def inspect(self):
        return deepcopy(self._metadata)

    def iter_tensors(self):
        return iter(self._infos.values())

    def _decode(self, stream, block):
        actual = os.fstat(stream.fileno())
        _check(os.path.samestat(self._stat, actual) and actual.st_size == self._stat.st_size
               and actual.st_mtime_ns == self._stat.st_mtime_ns)
        pad = block["_padding"]
        stream.seek(block["offset"] - pad)
        _check(stream.read(pad) == bytes(pad))
        data = stream.read(block["encoded_bytes"])
        _check(len(data) == block["encoded_bytes"])
        n = block["decoded_bytes"]
        if block["codec"] == "zlib":
            decoder = zlib.decompressobj()
            try:
                data = decoder.decompress(data, n + 1)
            except zlib.error as exc:
                raise ValueError("invalid compressed block") from exc
            _check(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail)
        _check(len(data) == n and hashlib.sha256(data).hexdigest() == block["sha256"])
        return data

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        _check(_natural(offset) and _natural(length) and length <= MAX_BLOCK)
        stop = offset + length
        _check(stop <= self._infos[name].logical_size)
        if not length:
            return b""
        size = self._spec["block_bytes"]
        result = bytearray()
        with self.path.open("rb") as stream:
            for i in range(offset // size, (stop - 1) // size + 1):
                data = self._decode(stream, self._blocks[name][i])
                result.extend(data[max(0, offset - i * size):stop - i * size])
        return bytes(result)

    def verify(self, *, cancel=None):
        with self.path.open("rb") as stream:
            for blocks in self._blocks.values():
                for block in blocks:
                    _cancelled(cancel)
                    self._decode(stream, block)
