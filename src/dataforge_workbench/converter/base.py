"""Compatibility shim re-exporting shared converter types and base classes."""

from __future__ import annotations

from .backends.base import (
    atomic_output_dir,
    emit_progress,
    safe_atomic_move,
)


class ConverterBackend:
    """Flexible base class for DataForge converter backend plugins."""

    name: str = "base"

    @property
    def backend_id(self) -> str:
        return self.name

    def supported_targets(self) -> set[TargetFormat]:
        return set()

    def estimate_bytes(self, inspection: ModelInspection, request: ConvertRequest) -> tuple[int, int]:
        size = max(1, getattr(inspection, "size_bytes", 0))
        return size, size
from .models import (
    ConversionCancelledError,
    ConversionError,
    ConversionRequest,
    ConversionResult,
    ConvertRequest,
    ModelFormat,
    ModelInspection,
    SourceFormat,
    TargetFormat,
    ToolchainMissingError,
    ToolchainStatus,
)

ConvertResult = ConversionResult

__all__ = [
    "ConversionCancelledError",
    "ConversionError",
    "ConversionRequest",
    "ConversionResult",
    "ConvertRequest",
    "ConvertResult",
    "ConverterBackend",
    "ModelFormat",
    "ModelInspection",
    "SourceFormat",
    "TargetFormat",
    "ToolchainMissingError",
    "ToolchainStatus",
    "atomic_output_dir",
    "emit_progress",
    "safe_atomic_move",
]
