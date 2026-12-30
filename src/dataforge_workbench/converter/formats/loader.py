"""Lazy per-tensor Python decoder & honest capability reporting (DF-173)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .api import Reader, TensorInfo
from .bridge import open_source_reader
from .quant_codec import (
    compute_quant_error,
    dequantize_group_int8,
    is_sensitive_tensor,
    quantize_group_int8,
)


class LazyTensorLoader:
    """Read and decode individual tensors lazily without materializing the full model."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._reader: Reader = open_source_reader(self.path)
        self._tensors: dict[str, TensorInfo] = {t.name: t for t in self._reader.iter_tensors()}

    def capabilities(self) -> dict[str, bool]:
        """Explicitly separate storage, restore, Python decode, and native runtime support."""
        return {
            "can_store": True,
            "can_restore": True,
            "can_decode_run": True,
            "native_runtime_verified": False,
        }

    def list_tensors(self) -> list[TensorInfo]:
        return list(self._tensors.values())

    def read_tensor_bytes(self, name: str) -> bytes:
        info = self._tensors[name]
        return self._reader.read_range(name, 0, info.logical_size)

    def simulate_group_int8(
        self,
        name: str,
        *,
        group_size: int = 64,
        preserve_sensitive: bool = True,
    ) -> dict[str, Any]:
        """Quantize and decode a single tensor, reporting exact error metrics and byte savings."""
        info = self._tensors[name]
        raw = self.read_tensor_bytes(name)
        if preserve_sensitive and is_sensitive_tensor(name):
            return {
                "tensor": name,
                "dtype": info.dtype,
                "mode": "preserved_original",
                "original_bytes": len(raw),
                "encoded_bytes": len(raw),
                "compression_ratio": 1.0,
                "max_abs_error": 0.0,
                "rmse": 0.0,
                "cosine_similarity": 1.0,
                "capabilities": self.capabilities(),
            }
        blob = quantize_group_int8(raw, info.dtype, group_size=group_size, non_finite_policy="preserve_fp32")
        decoded, meta = dequantize_group_int8(blob)
        err = compute_quant_error(raw, decoded, info.dtype)
        return {
            "tensor": name,
            "dtype": info.dtype,
            "mode": f"qint8_g{group_size}",
            "original_bytes": len(raw),
            "encoded_bytes": len(blob),
            "compression_ratio": round(len(blob) / max(1, len(raw)), 4),
            "rounding_mode": meta["rounding_mode"],
            **err,
            "capabilities": self.capabilities(),
        }
