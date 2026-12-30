"""Pure-stdlib symmetric group-wise int8 codec with explicit error metrics (DF-173).

Stores explicit metadata in every encoded payload:
- group_size, element_count, tail_group_size
- original_dtype (F32, F16, BF16)
- rounding_mode (round_half_to_even)
- non_finite_policy (reject | preserve_fp32)
- per-group float32 scales + int8 values (+ optional non-finite overrides)
"""

from __future__ import annotations

import json
import math
import struct
from typing import Any

MAGIC = b"QINT8G01"
ROUNDING_MODE = "round_half_to_even"
_SENSITIVE_KEYWORDS = ("norm", "embed", "lm_head", "router", "gate_proj.bias", "bias")


def is_sensitive_tensor(name: str) -> bool:
    """Return True for tensors that should stay at original precision."""
    lower = name.lower()
    return any(k in lower for k in _SENSITIVE_KEYWORDS)


def _bf16_to_f32_bytes(raw: bytes) -> list[float]:
    count = len(raw) // 2
    out: list[float] = []
    for i in range(count):
        u16 = int.from_bytes(raw[i * 2 : i * 2 + 2], "little")
        out.append(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
    return out


def _f32_to_bf16_bytes(values: list[float]) -> bytes:
    buf = bytearray(len(values) * 2)
    for i, val in enumerate(values):
        u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
        # Round-to-nearest-even upper 16 bits
        bias = 0x7FFF + ((u32 >> 16) & 1)
        u16 = ((u32 + bias) >> 16) & 0xFFFF
        buf[i * 2 : i * 2 + 2] = u16.to_bytes(2, "little")
    return bytes(buf)


def decode_to_floats(raw: bytes, dtype: str) -> list[float]:
    """Decode F32/F16/BF16 little-endian bytes into Python floats."""
    d = dtype.upper()
    if d == "F32":
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw))
    if d == "F16":
        n = len(raw) // 2
        return list(struct.unpack(f"<{n}e", raw))
    if d == "BF16":
        return _bf16_to_f32_bytes(raw)
    raise ValueError(f"Unsupported dtype for qint8 codec: {dtype}")


def encode_from_floats(values: list[float], dtype: str) -> bytes:
    """Encode Python floats back into F32/F16/BF16 little-endian bytes."""
    d = dtype.upper()
    if d == "F32":
        return struct.pack(f"<{len(values)}f", *values)
    if d == "F16":
        return struct.pack(f"<{len(values)}e", *values)
    if d == "BF16":
        return _f32_to_bf16_bytes(values)
    raise ValueError(f"Unsupported dtype for qint8 codec: {dtype}")


def quantize_group_int8(
    raw: bytes,
    dtype: str,
    *,
    group_size: int = 64,
    non_finite_policy: str = "reject",
) -> bytes:
    """Quantize a tensor payload using symmetric group-wise int8."""
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if non_finite_policy not in ("reject", "preserve_fp32"):
        raise ValueError("non_finite_policy must be 'reject' or 'preserve_fp32'")

    values = decode_to_floats(raw, dtype)
    element_count = len(values)
    tail_size = element_count % group_size if element_count else 0
    scales: list[float] = []
    q_values = bytearray(element_count)
    overrides: dict[str, str] = {}

    for start in range(0, element_count, group_size):
        chunk = values[start : start + group_size]
        finite_abs: list[float] = []
        for idx, v in enumerate(chunk):
            if not math.isfinite(v):
                if non_finite_policy == "reject":
                    raise ValueError(f"Non-finite value at index {start + idx}: {v}")
                overrides[str(start + idx)] = "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")
            else:
                finite_abs.append(abs(v))
        max_abs = max(finite_abs, default=0.0)
        scale = (max_abs / 127.0) if max_abs > 0.0 else 0.0
        scales.append(scale)
        for idx, v in enumerate(chunk):
            if not math.isfinite(v) or scale == 0.0:
                q_int = 0
            else:
                # Python round() implements round_half_to_even
                q_int = max(-127, min(127, int(round(v / scale))))
            q_values[start + idx] = q_int & 0xFF

    meta = {
        "group_size": group_size,
        "element_count": element_count,
        "tail_group_size": tail_size,
        "padding": (group_size - tail_size) % group_size if tail_size else 0,
        "original_dtype": dtype.upper(),
        "rounding_mode": ROUNDING_MODE,
        "non_finite_policy": non_finite_policy,
        "overrides": overrides,
    }
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    scale_bytes = struct.pack(f"<{len(scales)}f", *scales) if scales else b""
    return (
        MAGIC
        + struct.pack("<I", len(meta_bytes))
        + meta_bytes
        + scale_bytes
        + bytes(q_values)
    )


def dequantize_group_int8(blob: bytes) -> tuple[bytes, dict[str, Any]]:
    """Decode a qint8 payload back into its original dtype bytes + header metadata."""
    if len(blob) < len(MAGIC) + 4 or not blob.startswith(MAGIC):
        raise ValueError("Invalid qint8 magic header")
    off = len(MAGIC)
    (meta_len,) = struct.unpack_from("<I", blob, off)
    off += 4
    meta = json.loads(blob[off : off + meta_len].decode("utf-8"))
    off += meta_len

    element_count = int(meta["element_count"])
    group_size = int(meta["group_size"])
    num_groups = (element_count + group_size - 1) // group_size if element_count else 0
    scales = list(struct.unpack_from(f"<{num_groups}f", blob, off)) if num_groups else []
    off += num_groups * 4
    q_bytes = blob[off : off + element_count]
    if len(q_bytes) != element_count:
        raise ValueError("Truncated qint8 payload")

    overrides = meta.get("overrides", {})
    values: list[float] = []
    for idx in range(element_count):
        s_idx = str(idx)
        if s_idx in overrides:
            tok = overrides[s_idx]
            values.append(float(tok))
            continue
        raw_byte = q_bytes[idx]
        signed = raw_byte - 256 if raw_byte >= 128 else raw_byte
        values.append(signed * scales[idx // group_size])

    out_bytes = encode_from_floats(values, str(meta["original_dtype"]))
    return out_bytes, meta


def compute_quant_error(original_raw: bytes, decoded_raw: bytes, dtype: str) -> dict[str, float]:
    """Compute max_abs_error, rmse, and cosine_similarity between original and decoded tensors."""
    orig = decode_to_floats(original_raw, dtype)
    dec = decode_to_floats(decoded_raw, dtype)
    if len(orig) != len(dec):
        raise ValueError("Tensor length mismatch")
    if not orig:
        return {"max_abs_error": 0.0, "rmse": 0.0, "cosine_similarity": 1.0}
    sq_sum = 0.0
    max_abs = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(orig, dec):
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        diff = abs(a - b)
        if diff > max_abs:
            max_abs = diff
        sq_sum += diff * diff
        dot += a * b
        na += a * a
        nb += b * b
    rmse = math.sqrt(sq_sum / len(orig))
    denom = math.sqrt(na) * math.sqrt(nb)
    cosine = (dot / denom) if denom > 0.0 else 1.0
    return {
        "max_abs_error": round(max_abs, 8),
        "rmse": round(rmse, 8),
        "cosine_similarity": round(cosine, 8),
    }
