"""Standalone, pure-stdlib DequantizeBridge & Auto Up-bit Double-Quantization Guard.

Plans safe dequantization bridges for cross-format quantized models and prevents
destructive double-quantization (e.g. 4-bit AWQ/GPTQ/GGUF -> 4-bit MLX/GGUF)
by either recommending an up-bit target or requiring explicit lossy opt-in.

This module has zero side effects: it performs no disk writes, no subprocess
execution, no network access, and imports only the Python standard library
plus DataForge's pure-stdlib converter models.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .models import ModelFormat, ModelInspection, TargetFormat


class RequantRisk(str, Enum):
    """Risk classification for converting an already-quantized source model."""

    NONE = "NONE"
    LOW = "LOW"
    HIGH_DOUBLE_QUANT = "HIGH_DOUBLE_QUANT"


@dataclass(slots=True)
class DequantBridgePlan:
    """Declarative conversion plan for quantized-source bridge & up-bit guard."""

    source_path: str
    source_format: str
    source_bits: float | None
    target_format: str
    requested_quant: str
    recommended_quant: str
    needs_bridge: bool
    bridge_dtype: str
    risk: RequantRisk
    auto_upbit_applied: bool
    blocked: bool
    reason: str
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["risk"] = self.risk.value
        return data


# Ordered from most specific quantized tokens to generic float tokens.
_QUANT_BIT_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    # GGUF K-quants & I-quants
    (re.compile(r"(?<![a-z0-9])iq1[_-]?(?:s|m)(?![a-z0-9])", re.IGNORECASE), 1.7),
    (re.compile(r"(?<![a-z0-9])iq2[_-]?(?:xxs|xs|s|m)(?![a-z0-9])", re.IGNORECASE), 2.5),
    (re.compile(r"(?<![a-z0-9])q2[_-]?k(?:[_-]?(?:s|m|l))?(?![a-z0-9])", re.IGNORECASE), 2.6),
    (re.compile(r"(?<![a-z0-9])iq3[_-]?(?:xxs|xs|s|m)(?![a-z0-9])", re.IGNORECASE), 3.3),
    (re.compile(r"(?<![a-z0-9])q3[_-]?k(?:[_-]?(?:s|m|l))?(?![a-z0-9])", re.IGNORECASE), 3.4),
    (re.compile(r"(?<![a-z0-9])iq4[_-]?(?:xs|nl)(?![a-z0-9])", re.IGNORECASE), 4.3),
    (re.compile(r"(?<![a-z0-9])q4[_-]?k(?:[_-]?(?:s|m|l))?(?![a-z0-9])", re.IGNORECASE), 4.5),
    (re.compile(r"(?<![a-z0-9])q4[_-]?[01](?![a-z0-9])", re.IGNORECASE), 4.5),
    (re.compile(r"(?<![a-z0-9])q5[_-]?k(?:[_-]?(?:s|m|l))?(?![a-z0-9])", re.IGNORECASE), 5.7),
    (re.compile(r"(?<![a-z0-9])q5[_-]?[01](?![a-z0-9])", re.IGNORECASE), 5.7),
    (re.compile(r"(?<![a-z0-9])q6[_-]?k(?![a-z0-9])", re.IGNORECASE), 6.5),
    (re.compile(r"(?<![a-z0-9])q8[_-]?[01](?![a-z0-9])", re.IGNORECASE), 8.0),
    # FP8 / INT8 / explicit bit-widths
    (re.compile(r"(?<![a-z0-9])(?:fp8|f8[_-]?e4m3(?:fn)?|f8[_-]?e5m2|float8|int8|uint8|w8a8)(?![a-z0-9])", re.IGNORECASE), 8.0),
    (re.compile(r"(?<![a-z0-9])8[_-]?bits?(?![a-z0-9])", re.IGNORECASE), 8.0),
    (re.compile(r"(?<![a-z0-9])6[_-]?bits?(?![a-z0-9])", re.IGNORECASE), 6.0),
    (re.compile(r"(?<![a-z0-9])5[_-]?bits?(?![a-z0-9])", re.IGNORECASE), 5.0),
    (re.compile(r"(?<![a-z0-9])(?:4[_-]?bits?|awq|gptq|nf4|int4|uint4|w4a16|exl2)(?![a-z0-9])", re.IGNORECASE), 4.0),
    (re.compile(r"(?<![a-z0-9])3[_-]?bits?(?![a-z0-9])", re.IGNORECASE), 3.0),
    (re.compile(r"(?<![a-z0-9])2[_-]?bits?(?![a-z0-9])", re.IGNORECASE), 2.0),
)

_FLOAT_BIT_PATTERNS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(?<![a-z0-9])(?:bf16|bfloat16|fp16|float16|f16|half)(?![a-z0-9])", re.IGNORECASE), 16.0),
    (re.compile(r"(?<![a-z0-9])(?:fp32|float32|f32)(?![a-z0-9])", re.IGNORECASE), 32.0),
)

_SUPPORTED_BRIDGE_DTYPES = frozenset({"bf16", "fp16"})


def _normalize_enum_str(value: str | Enum) -> str:
    if isinstance(value, Enum):
        return str(value.value).strip().lower()
    return str(value).strip().lower()


def _validate_safe_path(value: str, label: str = "path") -> str:
    """Validate a path string and reject empty values, control chars, or leading-`-` flags."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")
    if "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError(f"{label} contains forbidden control characters.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{label} must not be empty.")
    if cleaned.startswith("-"):
        raise ValueError(f"Rejected flag-like {label} starting with '-': {cleaned!r}")
    return cleaned


def _validate_safe_token(value: str, label: str = "token") -> str:
    """Validate a CLI argument token (e.g., quant spec or dtype) against flag injection."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")
    if "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError(f"{label} contains forbidden control characters.")
    cleaned = value.strip()
    if cleaned.startswith("-"):
        raise ValueError(f"Rejected flag-like {label} starting with '-': {cleaned!r}")
    return cleaned


def _match_bits_in_text(text: str, *, include_floats: bool = True) -> float | None:
    if not text:
        return None
    for pattern, bits in _QUANT_BIT_PATTERNS:
        if pattern.search(text):
            return bits
    if include_floats:
        for pattern, bits in _FLOAT_BIT_PATTERNS:
            if pattern.search(text):
                return bits
    return None


def _extract_bits_from_quant_obj(obj: Any) -> float | None:
    if obj is None:
        return None
    if isinstance(obj, bool):
        return None
    if isinstance(obj, (int, float)) and obj > 0:
        return float(obj)
    if isinstance(obj, str):
        return _match_bits_in_text(obj, include_floats=True)
    if isinstance(obj, dict):
        raw_bits = obj.get("bits")
        if isinstance(raw_bits, (int, float)) and not isinstance(raw_bits, bool) and raw_bits > 0:
            return float(raw_bits)
        for key in ("quant_method", "quant_type", "quantization", "format", "dtype"):
            val = obj.get(key)
            if isinstance(val, str):
                matched = _match_bits_in_text(val, include_floats=True)
                if matched is not None:
                    return matched
    return None


def estimate_source_bits(inspection: ModelInspection) -> float | None:
    """Infer effective bit-width from quantization hints, format, dtype, or filename."""
    # 1. Explicit quantization attribute (forward-compatible) or metadata blocks
    explicit_quant = getattr(inspection, "quantization", None)
    bits = _extract_bits_from_quant_obj(explicit_quant)
    if bits is not None:
        return bits

    meta = inspection.metadata if isinstance(inspection.metadata, dict) else {}
    for key in ("quantization", "quantization_config", "bits", "quant_type", "quant_method"):
        bits = _extract_bits_from_quant_obj(meta.get(key))
        if bits is not None:
            return bits

    # 2. Explicitly quantized ModelFormat enum values
    src_fmt = _normalize_enum_str(inspection.format)
    if src_fmt in {ModelFormat.GPU_INT8.value, ModelFormat.GPU_FP8.value}:
        return 8.0
    if src_fmt == ModelFormat.GPU_NF4.value:
        return 4.0

    # 3. Quantization tokens in the filename / directory name (before generic FP16 dtype)
    path_name = inspection.path.name if isinstance(inspection.path, Path) else str(inspection.path)
    bits = _match_bits_in_text(path_name, include_floats=False)
    if bits is not None:
        return bits

    # 4. ModelInspection.dtype
    bits = _match_bits_in_text(str(inspection.dtype or ""), include_floats=True)
    if bits is not None:
        return bits

    # 5. Float precision hints in the filename / directory name
    return _match_bits_in_text(path_name, include_floats=True)


def _estimate_target_bits(target_format: str, requested_quant: str) -> float | None:
    matched = _match_bits_in_text(requested_quant, include_floats=True)
    if matched is not None:
        return matched

    fmt = _normalize_enum_str(target_format)
    if fmt in {TargetFormat.GPU_NF4.value, TargetFormat.AWQ.value, TargetFormat.GPTQ.value, TargetFormat.EXL2.value}:
        return 4.0
    if fmt in {TargetFormat.GPU_INT8.value, TargetFormat.GPU_FP8.value, TargetFormat.DIFFUSION_FP8.value}:
        return 8.0
    if fmt in {TargetFormat.HF_SAFETENSORS.value, TargetFormat.ONNX.value, TargetFormat.COREML.value}:
        return 16.0
    return None


def _safe_upbit_quant(target_format: str, source_bits: float) -> str:
    fmt = _normalize_enum_str(target_format)
    if fmt == TargetFormat.GGUF.value:
        return "Q8_0" if source_bits < 3.5 else "Q6_K"
    if fmt == TargetFormat.MLX.value:
        return "6-bit"
    if fmt in {TargetFormat.ONNX.value, TargetFormat.COREML.value}:
        return "fp16"
    if fmt in {TargetFormat.HF_SAFETENSORS.value, ModelFormat.SAFETENSORS.value}:
        return "bf16"
    return "Q6_K" if "gguf" in fmt else "bf16"


def recommend_safe_quant(
    source_bits: float | None,
    target_format: str | TargetFormat,
    requested_quant: str,
    *,
    auto_upbit: bool = True,
) -> tuple[str, bool, RequantRisk, str]:
    """Recommend a safe quantization target and assess double-quantization risk."""
    tgt_fmt = _normalize_enum_str(target_format)
    req_quant = _validate_safe_token(requested_quant, "requested_quant")

    if source_bits is None:
        return (
            req_quant,
            False,
            RequantRisk.NONE,
            "Source bit-width unknown; keeping requested quantization without up-bit override.",
        )

    if source_bits >= 16.0:
        return (
            req_quant,
            False,
            RequantRisk.NONE,
            f"Full/half-precision source (~{source_bits:.1f}-bit); safe to quantize to {req_quant or tgt_fmt}.",
        )

    if source_bits >= 7.0:
        return (
            req_quant,
            False,
            RequantRisk.LOW,
            f"8-bit class source (~{source_bits:.1f}-bit); low requantization loss for {req_quant or tgt_fmt}.",
        )

    target_bits = _estimate_target_bits(tgt_fmt, req_quant)
    if target_bits is not None and target_bits <= 5.0:
        if auto_upbit:
            upgraded = _safe_upbit_quant(tgt_fmt, source_bits)
            return (
                upgraded,
                True,
                RequantRisk.HIGH_DOUBLE_QUANT,
                (
                    f"Source is already low-bit (~{source_bits:.1f}-bit). Auto up-bit upgraded target "
                    f"from {req_quant or tgt_fmt} to {upgraded} to reduce double-quantization loss."
                ),
            )
        return (
            req_quant,
            False,
            RequantRisk.HIGH_DOUBLE_QUANT,
            (
                f"Source is already low-bit (~{source_bits:.1f}-bit); targeting {req_quant or tgt_fmt} "
                f"(~{target_bits:.1f}-bit) risks severe double-quantization degradation."
            ),
        )

    return (
        req_quant,
        False,
        RequantRisk.LOW,
        f"Low-bit source (~{source_bits:.1f}-bit) targeting higher-precision {req_quant or tgt_fmt}; keeping requested quant.",
    )


def _build_steps(
    *,
    source_path: str,
    source_format: str,
    source_bits: float | None,
    target_format: str,
    output_path: str,
    recommended_quant: str,
    needs_bridge: bool,
    bridge_dtype: str,
    intermediate_dir: str | None,
) -> list[dict[str, Any]]:
    if needs_bridge:
        base_dir = intermediate_dir if intermediate_dir is not None else str(Path(output_path).parent / ".dequant_bridge")
        bridge_path = _validate_safe_path(
            str(Path(base_dir) / f"bridge_{bridge_dtype}"),
            "bridge_path",
        )
        return [
            {
                "step": "dequantize_to_bridge",
                "description": (
                    f"Dequantize {source_format} source to intermediate {bridge_dtype.upper()} representation."
                ),
                "argv": [
                    "dataforge-bridge",
                    "dequantize",
                    "--input",
                    source_path,
                    "--source-format",
                    source_format,
                    "--dtype",
                    bridge_dtype,
                    "--output",
                    bridge_path,
                ],
            },
            {
                "step": "convert_from_bridge",
                "description": (
                    f"Convert intermediate {bridge_dtype.upper()} bridge to {target_format} ({recommended_quant})."
                ),
                "argv": [
                    "dataforge-bridge",
                    "convert",
                    "--input",
                    bridge_path,
                    "--target-format",
                    target_format,
                    "--quant",
                    recommended_quant,
                    "--output",
                    output_path,
                ],
            },
        ]

    if (
        source_format == ModelFormat.GGUF.value
        and target_format == TargetFormat.GGUF.value
        and source_bits is not None
        and source_bits < 16.0
    ):
        quant_arg = recommended_quant.upper() if recommended_quant else "Q4_K_M"
        return [
            {
                "step": "direct_llama_quantize",
                "description": (
                    f"Direct GGUF requantization ({source_bits:.1f}-bit -> {quant_arg}) without BF16 round-trip."
                ),
                "argv": ["llama-quantize", source_path, output_path, quant_arg],
            }
        ]

    return [
        {
            "step": "direct_convert",
            "description": f"Direct conversion from {source_format} to {target_format} ({recommended_quant}).",
            "argv": [
                "dataforge-bridge",
                "convert",
                "--input",
                source_path,
                "--target-format",
                target_format,
                "--quant",
                recommended_quant,
                "--output",
                output_path,
            ],
        }
    ]


def build_dequant_bridge_plan(
    inspection: ModelInspection,
    *,
    target_format: str | TargetFormat,
    requested_quant: str,
    output_path: str,
    auto_upbit: bool = True,
    allow_lossy: bool = False,
    intermediate_dir: str | None = None,
    bridge_dtype: str = "bf16",
) -> DequantBridgePlan:
    """Build a declarative dequantization bridge & double-quantization guard plan."""
    source_path = _validate_safe_path(str(inspection.path), "source_path")
    out_path = _validate_safe_path(output_path, "output_path")
    inter_dir = (
        _validate_safe_path(intermediate_dir, "intermediate_dir")
        if intermediate_dir is not None
        else None
    )
    dtype_norm = _validate_safe_token(bridge_dtype, "bridge_dtype").lower()
    if dtype_norm not in _SUPPORTED_BRIDGE_DTYPES:
        raise ValueError(f"Unsupported bridge_dtype {bridge_dtype!r}; expected 'bf16' or 'fp16'.")

    src_fmt = _normalize_enum_str(inspection.format)
    tgt_fmt = _normalize_enum_str(target_format)
    req_quant = _validate_safe_token(requested_quant, "requested_quant")

    source_bits = estimate_source_bits(inspection)
    recommended_quant, auto_upbit_applied, risk, reason = recommend_safe_quant(
        source_bits,
        tgt_fmt,
        req_quant,
        auto_upbit=auto_upbit,
    )
    _validate_safe_token(recommended_quant, "recommended_quant")

    # Determine whether an intermediate BF16/FP16 dequantize bridge is required.
    if source_bits is None or source_bits >= 16.0:
        needs_bridge = False
    elif src_fmt == ModelFormat.GGUF.value and tgt_fmt == TargetFormat.GGUF.value and source_bits >= 7.0:
        # GGUF Q8_0 -> GGUF can use direct llama-quantize without BF16 round-trip.
        needs_bridge = False
    elif src_fmt == tgt_fmt and source_bits >= 7.0:
        needs_bridge = False
    else:
        needs_bridge = True

    blocked = False
    if risk == RequantRisk.HIGH_DOUBLE_QUANT and not auto_upbit:
        if not allow_lossy:
            blocked = True
            reason = (
                f"{reason} Blocked: enable auto_upbit=True to upgrade automatically, "
                "or pass allow_lossy=True to override."
            )
        else:
            reason = (
                f"{reason} Warning: proceeding with lossy double-quantization due to allow_lossy=True."
            )

    steps = _build_steps(
        source_path=source_path,
        source_format=src_fmt,
        source_bits=source_bits,
        target_format=tgt_fmt,
        output_path=out_path,
        recommended_quant=recommended_quant,
        needs_bridge=needs_bridge,
        bridge_dtype=dtype_norm,
        intermediate_dir=inter_dir,
    )

    return DequantBridgePlan(
        source_path=source_path,
        source_format=src_fmt,
        source_bits=source_bits,
        target_format=tgt_fmt,
        requested_quant=req_quant,
        recommended_quant=recommended_quant,
        needs_bridge=needs_bridge,
        bridge_dtype=dtype_norm,
        risk=risk,
        auto_upbit_applied=auto_upbit_applied,
        blocked=blocked,
        reason=reason,
        steps=steps,
    )
