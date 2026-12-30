"""Standalone example external adapter with a completely distinct layout (DF-169).

Layout `DFX2`:
- Header: MAGIC (8 bytes) + toc_offset (u64 LE) + toc_length (u32 LE)
- Payload: concatenated zlib-compressed tensor blocks stored before TOC
- TOC: JSON UTF-8 at end describing metadata + tensor descriptors + per-tensor byte offsets
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import zlib
from collections.abc import Iterator, Mapping
from pathlib import Path

from dataforge_workbench.converter.formats.api import FormatAdapter, FormatRef, TensorInfo

MAGIC = b"DFX2FMT!"
_HEADER = struct.Struct("<8sQI")


class Dfx2Writer:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        self._metadata: dict[str, object] = {}
        self._buffers: dict[str, tuple[TensorInfo, bytearray]] = {}
        self._active = False

    def begin(self, metadata: Mapping[str, object]) -> None:
        self._metadata = dict(metadata)
        self._buffers = {}
        self._active = True

    def append(self, tensor: TensorInfo, offset: int, data: bytes) -> None:
        if not self._active:
            raise RuntimeError("writer not started")
        if tensor.name not in self._buffers:
            self._buffers[tensor.name] = (tensor, bytearray(tensor.logical_size))
        _, buf = self._buffers[tensor.name]
        end = offset + len(data)
        if end > len(buf):
            raise ValueError("write out of bounds")
        buf[offset:end] = data

    def finalize(self) -> None:
        if not self._active:
            raise RuntimeError("writer not started")
        entries: list[dict[str, object]] = []
        with self._tmp.open("wb") as fh:
            fh.write(b"\x00" * _HEADER.size)
            for info, buf in self._buffers.values():
                raw = bytes(buf)
                comp = zlib.compress(raw)
                off = fh.tell()
                fh.write(comp)
                entries.append({
                    "name": info.name,
                    "shape": list(info.shape),
                    "dtype": info.dtype,
                    "logical_size": info.logical_size,
                    "byte_order": info.byte_order,
                    "alias": info.alias,
                    "offset": off,
                    "encoded_bytes": len(comp),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                })
            toc_offset = fh.tell()
            toc_bytes = json.dumps(
                {"metadata": self._metadata, "tensors": entries},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            fh.write(toc_bytes)
            fh.seek(0)
            fh.write(_HEADER.pack(MAGIC, toc_offset, len(toc_bytes)))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(self._tmp, self.path)
        self._active = False

    def abort(self) -> None:
        self._active = False
        self._tmp.unlink(missing_ok=True)


class Dfx2Reader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as fh:
            hdr = fh.read(_HEADER.size)
            if len(hdr) != _HEADER.size:
                raise ValueError("truncated DFX2 header")
            magic, toc_offset, toc_len = _HEADER.unpack(hdr)
            if magic != MAGIC:
                raise ValueError("invalid DFX2 magic")
            fh.seek(toc_offset)
            toc_bytes = fh.read(toc_len)
            if len(toc_bytes) != toc_len:
                raise ValueError("truncated DFX2 TOC")
        doc = json.loads(toc_bytes.decode("utf-8"))
        self._metadata: dict[str, object] = dict(doc["metadata"])
        self._infos: dict[str, TensorInfo] = {}
        self._loc: dict[str, tuple[int, int, str]] = {}
        for row in doc["tensors"]:
            info = TensorInfo(
                name=str(row["name"]),
                shape=tuple(int(d) for d in row["shape"]),
                dtype=str(row["dtype"]),
                logical_size=int(row["logical_size"]),
                byte_order=str(row["byte_order"]),  # type: ignore[arg-type]
                alias=str(row["alias"]) if row.get("alias") is not None else None,
            )
            self._infos[info.name] = info
            self._loc[info.name] = (int(row["offset"]), int(row["encoded_bytes"]), str(row["sha256"]))

    def inspect(self) -> Mapping[str, object]:
        return dict(self._metadata)

    def iter_tensors(self) -> Iterator[TensorInfo]:
        return iter(self._infos.values())

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        info = self._infos[name]
        if offset < 0 or length < 0 or offset + length > info.logical_size:
            raise ValueError("invalid read range")
        pos, enc_len, expected_sha = self._loc[name]
        with self.path.open("rb") as fh:
            fh.seek(pos)
            comp = fh.read(enc_len)
        raw = zlib.decompress(comp)
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError("DFX2 checksum mismatch")
        return raw[offset : offset + length]


def build_adapter() -> FormatAdapter:
    return FormatAdapter(
        ref=FormatRef("example", "dfx2_zlib", "1.0.0"),
        magic=MAGIC,
        reader=Dfx2Reader,
        writer=Dfx2Writer,
        random_access=True,
        codecs=("zlib",),
        runtimes=("python_decode",),
    )
