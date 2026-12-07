"""Low-level pure-stdlib `.safetensors` binary header/float codec and layer path parser."""

from __future__ import annotations

import array
import contextlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from .models import StudioError

_MAX_HEADER_BYTES = 64 * 1024 * 1024
_MAX_EDIT_SCALE = 3.0
_MIN_EDIT_SCALE = -3.0

_DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
_EDITABLE_FLOAT_DTYPES = frozenset({"F32", "F16", "BF16", "F64"})

_ENCODER_DECODER_RE = re.compile(r"(?:^|\.)(encoder|decoder)\.layers\.(\d+)\.(.+)$")
_MODEL_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.(.+)$")


def _bf16_u16_to_float(raw_u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", raw_u16 << 16))[0]


def _float_to_bf16_u16(value: float) -> int:
    raw_u32 = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if (raw_u32 & 0x7FFFFFFF) > 0x7F800000:
        return ((raw_u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((raw_u32 >> 16) & 1)
    return ((raw_u32 + rounding_bias) >> 16) & 0xFFFF


def parse_tensor_location(name: str) -> tuple[str, int | None, str, str, str]:
    """Return ``(block_group, layer_index, layer_key, submodule, lora_side)``."""
    clean = name.strip()
    lora_side = "weight"
    stem = clean
    if stem.endswith(".weight"):
        stem = stem[: -len(".weight")]
    elif stem.endswith(".bias"):
        stem = stem[: -len(".bias")]
        lora_side = "bias"

    for suffix, side_label in (
        (".lora_A", "lora_A"),
        (".lora_B", "lora_B"),
        (".lora_embedding_A", "lora_A"),
        (".lora_embedding_B", "lora_B"),
        (".lora_magnitude_vector", "magnitude"),
    ):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            lora_side = side_label
            break

    # Normalize standard PEFT wrapper prefixes (`base_model.model.model.` etc.).
    stem = re.sub(r"^(?:base_model\.)+(?:model\.)*", "", stem)

    enc_dec = _ENCODER_DECODER_RE.search(stem)
    if enc_dec is not None:
        group = enc_dec.group(1)
        idx = int(enc_dec.group(2))
        submodule = enc_dec.group(3)
        prefix = "E" if group == "encoder" else "D"
        return group, idx, f"{prefix}{idx}", submodule, lora_side

    layer_match = _MODEL_LAYER_RE.search(stem)
    if layer_match is not None:
        idx = int(layer_match.group(1))
        submodule = layer_match.group(2)
        return "model", idx, f"L{idx}", submodule, lora_side

    return "other", None, "Other", stem or clean, lora_side


def _parse_safetensors_header(stream: BinaryIO, total_bytes: int | None = None) -> tuple[dict[str, Any], int]:
    prefix = stream.read(8)
    if len(prefix) != 8:
        raise StudioError("DF618", "Corrupt safetensors file: truncated header length")
    header_len = struct.unpack("<Q", prefix)[0]
    if header_len <= 0 or header_len > _MAX_HEADER_BYTES:
        raise StudioError("DF618", f"Invalid safetensors header length: {header_len}")
    if total_bytes is not None and 8 + header_len > total_bytes:
        raise StudioError("DF618", "Corrupt safetensors file: header exceeds file size")
    header_bytes = stream.read(header_len)
    if len(header_bytes) != header_len:
        raise StudioError("DF618", "Corrupt safetensors file: truncated JSON header")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Invalid safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise StudioError("DF618", "Safetensors header must be a JSON object")
    return header, 8 + header_len


def _decode_float_slice(raw: bytes | bytearray | memoryview, dtype: str) -> list[float]:
    if not raw:
        return []
    if dtype == "F32":
        arr = array.array("f")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        return list(arr)
    if dtype == "F16":
        count = len(raw) // 2
        return list(struct.unpack(f"<{count}e", raw[: count * 2]))
    if dtype == "BF16":
        count = len(raw) // 2
        # BF16 is the upper half of an IEEE float32; expand bytes in bulk.
        expanded = array.array("f", [0.0]) * count
        view = memoryview(expanded).cast("B")
        view[2::4] = raw[: count * 2 : 2]
        view[3::4] = raw[1 : count * 2 : 2]
        if sys.byteorder != "little":
            expanded.byteswap()
        return list(expanded)
    if dtype == "F64":
        arr_d = array.array("d")
        arr_d.frombytes(raw)
        if sys.byteorder != "little":
            arr_d.byteswap()
        return list(arr_d)
    raise StudioError("DF618", f"Unsupported tensor dtype for float decoding: {dtype}")


def _encode_float_slice(values: Sequence[float], dtype: str) -> bytes:
    if not values:
        return b""
    if dtype == "F32":
        arr = array.array("f", values)
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tobytes()
    if dtype == "F16":
        clamped = [min(max(float(v), -65504.0), 65504.0) for v in values]
        return struct.pack(f"<{len(clamped)}e", *clamped)
    if dtype == "BF16":
        arr_u16 = array.array("H", (_float_to_bf16_u16(float(v)) for v in values))
        if sys.byteorder != "little":
            arr_u16.byteswap()
        return arr_u16.tobytes()
    if dtype == "F64":
        arr_d = array.array("d", values)
        if sys.byteorder != "little":
            arr_d.byteswap()
        return arr_d.tobytes()
    raise StudioError("DF618", f"Unsupported tensor dtype for float encoding: {dtype}")


def _parse_tensor_entries(header: Mapping[str, Any]) -> list[tuple[int, str, dict[str, Any], int, int]]:
    parsed: list[tuple[int, str, dict[str, Any], int, int]] = []
    for orig_idx, (name, entry) in enumerate(header.items()):
        if name == "__metadata__" or not isinstance(entry, dict):
            continue
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise StudioError("DF618", f"Missing data_offsets for tensor {name}")
        off0, off1 = int(offsets[0]), int(offsets[1])
        if off0 < 0 or off1 < off0:
            raise StudioError("DF618", f"Invalid data_offsets for tensor {name}")
        parsed.append((orig_idx, name, entry, off0, off1))
    return parsed


def _validate_scale(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise StudioError("DF618", f"Invalid {label}: {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise StudioError("DF618", f"Invalid {label}: {value!r}") from exc
    if not math.isfinite(parsed) or not (_MIN_EDIT_SCALE <= parsed <= _MAX_EDIT_SCALE):
        raise StudioError("DF618", f"{label} must be finite and within [{_MIN_EDIT_SCALE}, {_MAX_EDIT_SCALE}]")
    return parsed


def _submodule_matches(submodule: str, targets: frozenset[str]) -> bool:
    if not targets:
        return True
    if submodule in targets:
        return True
    leaf = submodule.rsplit(".", 1)[-1]
    return leaf in targets


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
