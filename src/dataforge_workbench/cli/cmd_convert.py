"""CLI and MCP handler for DataForge model conversion workflows.

Provides:
- `register_convert_parser(subparsers)` for CLI registration
- `handle_convert_command(args) -> int` for CLI execution (0=ok, 1=error/verify fail, 2=preflight blocked)
- `mcp_dataforge_convert(action: str, payload: dict) -> dict` for MCP integration
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Exit codes
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_PREFLIGHT_BLOCKED = 2

GGUF_MAGIC = b"GGUF"
MANIFEST_FILENAME = "dataforge_convert_manifest.json"


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvertPreset:
    id: str
    name: str
    target_format: str
    quantization: str | None
    description: str
    required_binaries: tuple[str, ...] = ()
    required_python_packages: tuple[str, ...] = ()
    requires_base_model: bool = False
    requires_imatrix: bool = False
    supports_moe: bool = False
    compression_ratio: float = 1.0
    default_visible: bool = True


@dataclass
class ToolchainStatus:
    name: str
    kind: str  # "binary" | "python_package"
    available: bool
    path_or_version: str | None = None


@dataclass
class SourceInspection:
    source_path: str
    exists: bool
    is_dir: bool
    detected_format: str
    total_size_bytes: int
    file_count: int
    architecture: str | None = None
    model_type: str | None = None
    is_lora_adapter: bool = False
    base_model_hint: str | None = None
    is_moe: bool = False
    num_experts: int | None = None
    experts_per_tok: int | None = None
    gguf_version: int | None = None
    weight_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class PlanStep:
    step_id: str
    title: str
    command: list[str]
    working_dir: str | None = None


@dataclass
class PreflightPlan:
    status: str  # "ready" | "blocked"
    preset_id: str
    source_path: str
    output_dir: str
    base_model: str | None
    imatrix_path: str | None
    experts: int | None
    top_k: int | None
    estimated_output_bytes: int
    available_disk_bytes: int | None
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    steps: list[PlanStep] = field(default_factory=list)
    inspection: dict[str, Any] = field(default_factory=dict)
    group_size: int | None = None
    allow_lossy: bool = False


@dataclass
class VerifyCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class VerifyResult:
    output_path: str
    passed: bool
    detected_format: str
    total_size_bytes: int
    file_count: int
    sha256: dict[str, str] = field(default_factory=dict)
    checks: list[VerifyCheck] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Preset Registry
# ---------------------------------------------------------------------------

PRESETS: dict[str, ConvertPreset] = {
    "gguf-q4_k_m": ConvertPreset(
        id="gguf-q4_k_m",
        name="GGUF Q4_K_M (Balanced 4-bit)",
        target_format="gguf",
        quantization="Q4_K_M",
        description="Convert HuggingFace/Safetensors to F16 GGUF then quantize to Q4_K_M.",
        required_binaries=("llama-quantize",),
        required_python_packages=("gguf",),
        supports_moe=True,
        compression_ratio=0.30,
        default_visible=True,
    ),
    "gguf-q5_k_m": ConvertPreset(
        id="gguf-q5_k_m",
        name="GGUF Q5_K_M (High Quality 5-bit)",
        target_format="gguf",
        quantization="Q5_K_M",
        description="Convert to F16 GGUF then quantize to Q5_K_M for higher accuracy.",
        required_binaries=("llama-quantize",),
        required_python_packages=("gguf",),
        supports_moe=True,
        compression_ratio=0.36,
        default_visible=True,
    ),
    "gguf-q8_0": ConvertPreset(
        id="gguf-q8_0",
        name="GGUF Q8_0 (Near-Lossless 8-bit)",
        target_format="gguf",
        quantization="Q8_0",
        description="Convert to F16 GGUF then quantize to Q8_0.",
        required_binaries=("llama-quantize",),
        required_python_packages=("gguf",),
        supports_moe=True,
        compression_ratio=0.53,
        default_visible=True,
    ),
    "gguf-f16": ConvertPreset(
        id="gguf-f16",
        name="GGUF F16 (Unquantized Half Precision)",
        target_format="gguf",
        quantization="F16",
        description="Convert HuggingFace/Safetensors directly to F16 GGUF.",
        required_binaries=(),
        required_python_packages=("gguf",),
        supports_moe=True,
        compression_ratio=1.0,
        default_visible=True,
    ),
    "gguf-iq4_xs": ConvertPreset(
        id="gguf-iq4_xs",
        name="GGUF IQ4_XS (Importance Matrix 4-bit)",
        target_format="gguf",
        quantization="IQ4_XS",
        description="Ultra-compact 4-bit GGUF quantization using an importance matrix.",
        required_binaries=("llama-quantize",),
        required_python_packages=("gguf",),
        requires_imatrix=True,
        supports_moe=True,
        compression_ratio=0.27,
        default_visible=False,
    ),
    "lora-merge-gguf-q4_k_m": ConvertPreset(
        id="lora-merge-gguf-q4_k_m",
        name="Merge LoRA + GGUF Q4_K_M",
        target_format="gguf",
        quantization="Q4_K_M",
        description="Merge a PEFT/LoRA adapter into a base model and export GGUF Q4_K_M.",
        required_binaries=("llama-quantize",),
        required_python_packages=("torch", "transformers", "peft", "gguf"),
        requires_base_model=True,
        supports_moe=True,
        compression_ratio=0.30,
        default_visible=True,
    ),
    "mlx-4bit": ConvertPreset(
        id="mlx-4bit",
        name="Apple MLX 4-bit",
        target_format="mlx",
        quantization="4bit",
        description="Convert and quantize model to Apple Silicon MLX 4-bit format.",
        required_binaries=(),
        required_python_packages=("mlx_lm",),
        supports_moe=False,
        compression_ratio=0.28,
        default_visible=True,
    ),
    "onnx-fp16": ConvertPreset(
        id="onnx-fp16",
        name="ONNX FP16",
        target_format="onnx",
        quantization="FP16",
        description="Export HuggingFace model to ONNX FP16 via Optimum.",
        required_binaries=("optimum-cli",),
        required_python_packages=("onnx",),
        supports_moe=False,
        compression_ratio=1.0,
        default_visible=False,
    ),
    "safetensors-copy": ConvertPreset(
        id="safetensors-copy",
        name="Safetensors Package (Normalized)",
        target_format="safetensors",
        quantization=None,
        description="Validate and package Safetensors weights with DataForge manifest.",
        required_binaries=(),
        required_python_packages=(),
        supports_moe=True,
        compression_ratio=1.0,
        default_visible=False,
    ),
    "int8": ConvertPreset(
        id="int8",
        name="INT8 (bitsandbytes)",
        target_format="bitsandbytes",
        quantization="int8",
        description="Quantize HuggingFace/Safetensors model to 8-bit integer (bitsandbytes).",
        required_binaries=(),
        required_python_packages=("torch", "transformers", "bitsandbytes"),
        supports_moe=False,
        compression_ratio=0.55,
        default_visible=True,
    ),
    "nf4_4bit": ConvertPreset(
        id="nf4_4bit",
        name="NF4 4-bit (bitsandbytes)",
        target_format="bitsandbytes",
        quantization="nf4",
        description="Quantize HuggingFace/Safetensors model to 4-bit NormalFloat (NF4).",
        required_binaries=(),
        required_python_packages=("torch", "transformers", "bitsandbytes"),
        supports_moe=False,
        compression_ratio=0.30,
        default_visible=True,
    ),
    "merge_lora": ConvertPreset(
        id="merge_lora",
        name="Merge LoRA (Safetensors)",
        target_format="safetensors",
        quantization="bf16",
        description="Merge a PEFT/LoRA adapter into a base model and export Safetensors.",
        required_binaries=(),
        required_python_packages=("torch", "transformers", "peft", "safetensors"),
        requires_base_model=True,
        supports_moe=True,
        compression_ratio=1.0,
        default_visible=True,
    ),
    "fp8": ConvertPreset(
        id="fp8",
        name="FP8 (E4M3FN)",
        target_format="fp8",
        quantization="e4m3fn",
        description="Quantize HuggingFace/Safetensors model to FP8 (E4M3FN).",
        required_binaries=(),
        required_python_packages=("torch", "transformers"),
        supports_moe=False,
        compression_ratio=0.53,
        default_visible=False,
    ),
    "dense_to_moe": ConvertPreset(
        id="dense_to_moe",
        name="Dense -> MoE (Safetensors)",
        target_format="moe_safetensors",
        quantization="moe_ffn_split",
        description="Convert a dense Transformer into a Mixture-of-Experts (MoE) Safetensors model.",
        required_binaries=(),
        required_python_packages=("torch", "safetensors"),
        supports_moe=True,
        compression_ratio=2.0,
        default_visible=False,
    ),
    "gguf_dynamic_q4": ConvertPreset(
        id="gguf_dynamic_q4",
        name="GGUF Dynamic Mixed-Precision (Q4_K_M)",
        target_format="gguf",
        quantization="Q4_K_M",
        description="Dynamic mixed-precision GGUF Q4_K_M using the unsloth_dynamic_q4 recipe.",
        required_binaries=("llama-quantize",),
        required_python_packages=("gguf",),
        supports_moe=True,
        compression_ratio=0.31,
        default_visible=True,
    ),
    "gguf_iq4_xs_imatrix": ConvertPreset(
        id="gguf_iq4_xs_imatrix",
        name="GGUF IQ4_XS + imatrix (SOTA)",
        target_format="gguf",
        quantization="IQ4_XS",
        description="SOTA IQ4_XS GGUF with imatrix and mixed-precision sensitive tensor rules.",
        required_binaries=("llama-quantize",),
        required_python_packages=("gguf",),
        requires_imatrix=True,
        supports_moe=True,
        compression_ratio=0.27,
        default_visible=False,
    ),
    "mlx_mixed_hq": ConvertPreset(
        id="mlx_mixed_hq",
        name="MLX Mixed-Bit High Quality (4-bit)",
        target_format="mlx",
        quantization="4-bit",
        description="Apple MLX 4-bit with mixed higher-bit sensitive layers (mlx_mixed_high_quality).",
        required_binaries=(),
        required_python_packages=("mlx_lm",),
        supports_moe=False,
        compression_ratio=0.30,
        default_visible=True,
    ),
    "mlx_6bit": ConvertPreset(
        id="mlx_6bit",
        name="MLX 6-bit Near-Lossless",
        target_format="mlx",
        quantization="6-bit",
        description="Apple MLX 6-bit near-lossless quantization (mlx_q6_near_lossless).",
        required_binaries=(),
        required_python_packages=("mlx_lm",),
        supports_moe=False,
        compression_ratio=0.40,
        default_visible=True,
    ),
}

PRESET_ALIASES: dict[str, str] = {
    "gguf_q4_k_m": "gguf-q4_k_m",
    "gguf_dynamic_q4": "gguf_dynamic_q4",
    "gguf_q5_k_m": "gguf-q5_k_m",
    "gguf_q8_0": "gguf-q8_0",
    "gguf_f16": "gguf-f16",
    "gguf_iq4_xs": "gguf-iq4_xs",
    "gguf_iq4_xs_imatrix": "gguf_iq4_xs_imatrix",
    "lora_merge_gguf_q4_k_m": "lora-merge-gguf-q4_k_m",
    "lora_merge_bf16": "merge_lora",
    "lora-merge-safetensors": "merge_lora",
    "mlx_4bit": "mlx-4bit",
    "mlx_mixed_hq": "mlx_mixed_hq",
    "mlx_6bit": "mlx_6bit",
    "onnx_fp16": "onnx-fp16",
    "safetensors_copy": "safetensors-copy",
    "gpu_int8": "int8",
    "gpu_nf4_4bit": "nf4_4bit",
    "gpu_fp8": "fp8",
    "dense_to_moe_8x": "dense_to_moe",
}

_CONVERTER_SERVICE_PRESET_MAP: dict[str, str] = {
    "int8": "gpu_int8",
    "nf4_4bit": "gpu_nf4_4bit",
    "fp8": "gpu_fp8",
    "dense_to_moe": "dense_to_moe_8x",
    "merge_lora": "lora_merge_bf16",
    "gguf_dynamic_q4": "gguf_dynamic_q4",
    "gguf_iq4_xs_imatrix": "gguf_iq4_xs_imatrix",
    "mlx_mixed_hq": "mlx_mixed_hq",
    "mlx_6bit": "mlx_6bit",
}


def _resolve_preset(preset_id: str) -> ConvertPreset | None:
    if preset_id in PRESETS:
        return PRESETS[preset_id]
    canonical = PRESET_ALIASES.get(preset_id)
    if canonical is not None:
        return PRESETS.get(canonical)
    return None


# ---------------------------------------------------------------------------
# Toolchain Detection
# ---------------------------------------------------------------------------

TRACKED_BINARIES: tuple[str, ...] = (
    "llama-quantize",
    "llama-imatrix",
    "convert_hf_to_gguf.py",
    "optimum-cli",
    "git",
)

TRACKED_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "safetensors",
    "peft",
    "gguf",
    "onnx",
    "mlx_lm",
    "bitsandbytes",
)


def _find_convert_hf_to_gguf() -> str | None:
    """Locate convert_hf_to_gguf.py on PATH, via LLAMA_CPP_DIR/DATAFORGE_LLAMA_CPP_DIR, or ~/.dataforge."""
    found = shutil.which("convert_hf_to_gguf.py")
    if found:
        return found
    for env_var in ("DATAFORGE_LLAMA_CPP_DIR", "LLAMA_CPP_DIR"):
        llama_dir = os.environ.get(env_var)
        if llama_dir:
            candidate = Path(llama_dir).expanduser() / "convert_hf_to_gguf.py"
            if candidate.is_file():
                return str(candidate)
    default_script = Path.home() / ".dataforge" / "toolchains" / "llama.cpp" / "convert_hf_to_gguf.py"
    if default_script.is_file():
        return str(default_script)
    return None


def detect_toolchains() -> list[ToolchainStatus]:
    """Probe local binaries and Python packages used by conversion pipelines."""
    results: list[ToolchainStatus] = []

    for binary in TRACKED_BINARIES:
        if binary == "convert_hf_to_gguf.py":
            path = _find_convert_hf_to_gguf()
        else:
            path = shutil.which(binary)
        results.append(
            ToolchainStatus(
                name=binary,
                kind="binary",
                available=path is not None,
                path_or_version=path,
            )
        )

    for pkg in TRACKED_PACKAGES:
        spec = importlib.util.find_spec(pkg)
        version: str | None = None
        if spec is not None:
            try:
                from importlib.metadata import version as pkg_version

                version = pkg_version(pkg.replace("_", "-"))
            except Exception:
                version = "installed"
        results.append(
            ToolchainStatus(
                name=pkg,
                kind="python_package",
                available=spec is not None,
                path_or_version=version,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Inspection Logic
# ---------------------------------------------------------------------------


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _inspect_gguf_header(path: Path) -> tuple[bool, int | None]:
    try:
        with path.open("rb") as fh:
            header = fh.read(8)
        if len(header) < 8 or header[:4] != GGUF_MAGIC:
            return False, None
        (version,) = struct.unpack("<I", header[4:8])
        return True, version
    except Exception:
        return False, None


def _validate_safetensors_header(path: Path) -> tuple[bool, str]:
    try:
        file_size = path.stat().st_size
        if file_size < 8:
            return False, "File smaller than 8-byte safetensors header."
        with path.open("rb") as fh:
            (header_len,) = struct.unpack("<Q", fh.read(8))
            if header_len == 0 or header_len > file_size - 8 or header_len > 100 * 1024 * 1024:
                return False, f"Invalid safetensors header length: {header_len}"
            raw_header = fh.read(header_len)
        parsed = json.loads(raw_header.decode("utf-8"))
        if not isinstance(parsed, dict):
            return False, "Safetensors header is not a JSON object."
        tensor_count = sum(1 for k in parsed if k != "__metadata__")
        return True, f"Valid safetensors header ({tensor_count} tensors)."
    except Exception as exc:
        return False, f"Failed to parse safetensors header: {exc}"


def inspect_source(source_path: str) -> SourceInspection:
    """Inspect a model file or directory to determine format, architecture, and MoE/LoRA traits."""
    p = Path(source_path).expanduser().resolve()
    if not p.exists():
        return SourceInspection(
            source_path=str(p),
            exists=False,
            is_dir=False,
            detected_format="missing",
            total_size_bytes=0,
            file_count=0,
            warnings=[f"Source path does not exist: {p}"],
        )

    warnings: list[str] = []
    if p.is_file():
        size = p.stat().st_size
        suffix = p.suffix.lower()
        gguf_ok, gguf_ver = _inspect_gguf_header(p)
        if gguf_ok or suffix == ".gguf":
            if not gguf_ok:
                warnings.append("File has .gguf extension but failed GGUF magic header check.")
            return SourceInspection(
                source_path=str(p),
                exists=True,
                is_dir=False,
                detected_format="gguf",
                total_size_bytes=size,
                file_count=1,
                gguf_version=gguf_ver,
                weight_files=[p.name],
                warnings=warnings,
            )
        if suffix == ".safetensors":
            ok, msg = _validate_safetensors_header(p)
            if not ok:
                warnings.append(msg)
            return SourceInspection(
                source_path=str(p),
                exists=True,
                is_dir=False,
                detected_format="safetensors",
                total_size_bytes=size,
                file_count=1,
                weight_files=[p.name],
                warnings=warnings,
            )
        if suffix == ".onnx":
            return SourceInspection(
                source_path=str(p),
                exists=True,
                is_dir=False,
                detected_format="onnx",
                total_size_bytes=size,
                file_count=1,
                weight_files=[p.name],
                warnings=warnings,
            )
        return SourceInspection(
            source_path=str(p),
            exists=True,
            is_dir=False,
            detected_format="unknown_file",
            total_size_bytes=size,
            file_count=1,
            weight_files=[p.name],
            warnings=[f"Unrecognized single-file extension: {suffix or '(none)'}"],
        )

    # Directory inspection
    files = [f for f in p.rglob("*") if f.is_file()]
    total_size = sum(f.stat().st_size for f in files)
    rel_names = sorted(str(f.relative_to(p)) for f in files)

    safetensors_files = [n for n in rel_names if n.endswith(".safetensors")]
    bin_files = [n for n in rel_names if n.endswith(".bin") or n.endswith(".pt")]
    gguf_files = [n for n in rel_names if n.endswith(".gguf")]
    onnx_files = [n for n in rel_names if n.endswith(".onnx")]

    config = _read_json_safe(p / "config.json")
    adapter_config = _read_json_safe(p / "adapter_config.json")

    is_lora = adapter_config is not None
    base_model_hint = (
        str(adapter_config.get("base_model_name_or_path"))
        if adapter_config and adapter_config.get("base_model_name_or_path")
        else None
    )

    architecture: str | None = None
    model_type: str | None = None
    num_experts: int | None = None
    experts_per_tok: int | None = None
    is_moe = False

    if config:
        archs = config.get("architectures")
        if isinstance(archs, list) and archs:
            architecture = str(archs[0])
        if config.get("model_type"):
            model_type = str(config["model_type"])
        for key in ("num_local_experts", "num_experts", "n_routed_experts"):
            if isinstance(config.get(key), int) and config[key] > 1:
                num_experts = int(config[key])
                is_moe = True
                break
        for key in ("num_experts_per_tok", "num_selected_experts"):
            if isinstance(config.get(key), int) and config[key] >= 1:
                experts_per_tok = int(config[key])
                break

    if is_lora:
        detected_format = "peft_lora"
        weight_files = safetensors_files or bin_files
    elif safetensors_files and config:
        detected_format = "hf_safetensors"
        weight_files = safetensors_files
    elif bin_files and config:
        detected_format = "hf_pytorch"
        weight_files = bin_files
    elif gguf_files:
        detected_format = "gguf_dir"
        weight_files = gguf_files
    elif onnx_files:
        detected_format = "onnx_dir"
        weight_files = onnx_files
    elif safetensors_files:
        detected_format = "safetensors_dir"
        weight_files = safetensors_files
        warnings.append("Safetensors files found without config.json.")
    else:
        detected_format = "unknown_dir"
        weight_files = []
        warnings.append("No recognized model weights or config.json found in directory.")

    return SourceInspection(
        source_path=str(p),
        exists=True,
        is_dir=True,
        detected_format=detected_format,
        total_size_bytes=total_size,
        file_count=len(files),
        architecture=architecture,
        model_type=model_type,
        is_lora_adapter=is_lora,
        base_model_hint=base_model_hint,
        is_moe=is_moe,
        num_experts=num_experts,
        experts_per_tok=experts_per_tok,
        weight_files=weight_files,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Preflight & Planning
# ---------------------------------------------------------------------------


def build_preflight_plan(
    source_path: str,
    preset_id: str,
    output_dir: str | None = None,
    base_model: str | None = None,
    imatrix_path: str | None = None,
    experts: int | None = None,
    top_k: int | None = None,
    group_size: int | None = None,
    allow_lossy: bool = False,
) -> PreflightPlan:
    """Validate inputs, toolchains, and disk space, and construct an execution plan."""
    inspection = inspect_source(source_path)
    resolved_output = (
        str(Path(output_dir).expanduser().resolve())
        if output_dir
        else str((Path.cwd() / "converted_output" / preset_id).resolve())
    )

    blockers: list[str] = []
    warnings: list[str] = list(inspection.warnings)
    steps: list[PlanStep] = []

    preset = _resolve_preset(preset_id)
    if preset is None:
        blockers.append(
            f"Unknown preset '{preset_id}'. Available: {', '.join(sorted(PRESETS.keys()))}"
        )
        return PreflightPlan(
            status="blocked",
            preset_id=preset_id,
            source_path=inspection.source_path,
            output_dir=resolved_output,
            base_model=base_model,
            imatrix_path=imatrix_path,
            experts=experts,
            top_k=top_k,
            estimated_output_bytes=0,
            available_disk_bytes=None,
            blockers=blockers,
            warnings=warnings,
            steps=steps,
            inspection=asdict(inspection),
            group_size=group_size,
            allow_lossy=allow_lossy,
        )

    if not inspection.exists:
        blockers.append(f"Source path does not exist: {inspection.source_path}")
    elif inspection.detected_format in ("unknown_file", "unknown_dir", "missing"):
        blockers.append(f"Unsupported or unrecognized source format: {inspection.detected_format}")

    # LoRA / base model checks
    if preset.requires_base_model or inspection.is_lora_adapter:
        if not base_model:
            hint = f" (adapter hint: {inspection.base_model_hint})" if inspection.base_model_hint else ""
            blockers.append(f"--base-model is required for LoRA/adapter conversion{hint}.")
        else:
            bm = Path(base_model).expanduser().resolve()
            if not bm.exists():
                blockers.append(f"Base model path does not exist: {bm}")

    # Imatrix checks
    if preset.requires_imatrix:
        if not imatrix_path:
            blockers.append(f"Preset '{preset.id}' requires --imatrix <path>.")
        elif not Path(imatrix_path).expanduser().is_file():
            blockers.append(f"Imatrix file not found: {imatrix_path}")
    elif imatrix_path and not Path(imatrix_path).expanduser().is_file():
        blockers.append(f"Provided --imatrix file not found: {imatrix_path}")

    # MoE parameter checks
    if experts is not None and experts < 2:
        blockers.append("--experts must be >= 2.")
    if top_k is not None and top_k < 1:
        blockers.append("--top-k must be >= 1.")
    if experts is not None and top_k is not None and top_k > experts:
        blockers.append(f"--top-k ({top_k}) cannot exceed --experts ({experts}).")
    if (experts is not None or top_k is not None) and not preset.supports_moe:
        warnings.append(f"Preset '{preset.id}' does not explicitly support MoE overrides.")
    if group_size is not None and group_size <= 0:
        blockers.append("--group-size must be a positive integer.")

    # Toolchain checks
    toolchains = {t.name: t for t in detect_toolchains()}
    for binary in preset.required_binaries:
        tc = toolchains.get(binary)
        if not tc or not tc.available:
            blockers.append(f"Required binary not found on PATH: {binary}")
    for pkg in preset.required_python_packages:
        tc = toolchains.get(pkg)
        available = tc.available if tc is not None else (importlib.util.find_spec(pkg) is not None)
        if not available:
            blockers.append(f"Required Python package not installed: {pkg}")

    # Disk space check
    estimated_bytes = int(inspection.total_size_bytes * preset.compression_ratio)
    available_disk: int | None = None
    try:
        probe_dir = Path(resolved_output)
        while not probe_dir.exists() and probe_dir.parent != probe_dir:
            probe_dir = probe_dir.parent
        usage = shutil.disk_usage(probe_dir)
        available_disk = usage.free
        required_headroom = int(estimated_bytes * 1.15)
        if available_disk < required_headroom:
            blockers.append(
                f"Insufficient disk space: need ~{required_headroom:,} bytes, "
                f"available {available_disk:,} bytes."
            )
    except Exception as exc:
        warnings.append(f"Could not determine available disk space: {exc}")

    # Build concrete execution steps
    out_path = Path(resolved_output)
    model_stem = Path(inspection.source_path).stem or "model"

    if preset.id in _CONVERTER_SERVICE_PRESET_MAP:
        steps.append(
            PlanStep(
                step_id=f"convert_{preset.id}",
                title=f"Run DataForge converter for {preset.name}",
                command=[
                    "internal:convert_service",
                    preset.id,
                    inspection.source_path,
                    resolved_output,
                ],
            )
        )
    elif preset.target_format == "gguf":
        convert_script = _find_convert_hf_to_gguf()
        f16_gguf = str(out_path / f"{model_stem}-f16.gguf")
        final_gguf = str(out_path / f"{model_stem}-{(preset.quantization or 'f16').lower()}.gguf")

        if inspection.detected_format == "gguf":
            f16_gguf = inspection.source_path
        else:
            if not convert_script:
                blockers.append(
                    "convert_hf_to_gguf.py not found on PATH or $LLAMA_CPP_DIR."
                )
            else:
                cmd = [
                    sys.executable,
                    convert_script,
                    inspection.source_path,
                    "--outfile",
                    f16_gguf,
                    "--outtype",
                    "f16",
                ]
                steps.append(
                    PlanStep(
                        step_id="convert_to_f16_gguf",
                        title="Convert source weights to F16 GGUF",
                        command=cmd,
                    )
                )

        if preset.quantization and preset.quantization.upper() != "F16":
            q_cmd = ["llama-quantize"]
            if imatrix_path:
                q_cmd.extend(["--imatrix", str(Path(imatrix_path).expanduser().resolve())])
            q_cmd.extend([f16_gguf, final_gguf, preset.quantization])
            steps.append(
                PlanStep(
                    step_id="quantize_gguf",
                    title=f"Quantize GGUF to {preset.quantization}",
                    command=q_cmd,
                )
            )
    elif preset.target_format == "mlx":
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm.convert",
            "--hf-path",
            inspection.source_path,
            "--mlx-path",
            resolved_output,
            "-q",
        ]
        if group_size is not None:
            cmd.extend(["--q-group-size", str(group_size)])
        steps.append(
            PlanStep(
                step_id="convert_mlx",
                title="Convert and quantize to Apple MLX",
                command=cmd,
            )
        )
    elif preset.target_format == "onnx":
        cmd = [
            "optimum-cli",
            "export",
            "onnx",
            "--model",
            inspection.source_path,
            "--fp16",
            resolved_output,
        ]
        steps.append(
            PlanStep(
                step_id="export_onnx",
                title="Export model to ONNX FP16",
                command=cmd,
            )
        )
    elif preset.target_format == "safetensors":
        steps.append(
            PlanStep(
                step_id="package_safetensors",
                title="Copy and package Safetensors artifacts",
                command=["internal:package_safetensors", inspection.source_path, resolved_output],
            )
        )

    status = "blocked" if blockers else "ready"
    return PreflightPlan(
        status=status,
        preset_id=preset.id,
        source_path=inspection.source_path,
        output_dir=resolved_output,
        base_model=str(Path(base_model).expanduser().resolve()) if base_model else None,
        imatrix_path=str(Path(imatrix_path).expanduser().resolve()) if imatrix_path else None,
        experts=experts,
        top_k=top_k,
        estimated_output_bytes=estimated_bytes,
        available_disk_bytes=available_disk,
        blockers=blockers,
        warnings=warnings,
        steps=steps,
        inspection=asdict(inspection),
        group_size=group_size,
        allow_lossy=allow_lossy,
    )


# ---------------------------------------------------------------------------
# Execution & Verification
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_internal_package_safetensors(source: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.copy2(source, output_dir / source.name)
    else:
        for item in source.iterdir():
            dest = output_dir / item.name
            if item.is_file():
                shutil.copy2(item, dest)
            elif item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)


def _compute_path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _run_internal_convert_service(
    preset_id: str,
    source_path: str,
    output_dir: str,
    base_model: str | None = None,
    experts: int | None = None,
    top_k: int | None = None,
    group_size: int | None = None,
    allow_lossy: bool = False,
) -> None:
    from dataforge_workbench.converter import ConvertRequest, ModelConverterService

    svc_preset_id = _CONVERTER_SERVICE_PRESET_MAP.get(preset_id, preset_id)
    options: dict[str, Any] = {}
    if group_size is not None:
        options["group_size"] = group_size
    if experts is not None:
        options["num_experts"] = experts
    if top_k is not None:
        options["top_k"] = top_k
    service = ModelConverterService()
    req = ConvertRequest(
        source_path=source_path,
        output_path=output_dir,
        preset_id=svc_preset_id,
        base_model_path=base_model,
        allow_lossy=allow_lossy,
        dry_run=False,
        options=options,
    )
    res = service.run_sync(req)
    if not res.success:
        raise RuntimeError(res.error or f"Conversion failed for preset '{preset_id}'.")


def run_conversion(
    source_path: str,
    preset_id: str,
    output_dir: str,
    base_model: str | None = None,
    dry_run: bool = False,
    imatrix_path: str | None = None,
    experts: int | None = None,
    top_k: int | None = None,
    group_size: int | None = None,
    allow_lossy: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Execute a conversion plan. Returns (exit_code, result_dict)."""
    plan = build_preflight_plan(
        source_path=source_path,
        preset_id=preset_id,
        output_dir=output_dir,
        base_model=base_model,
        imatrix_path=imatrix_path,
        experts=experts,
        top_k=top_k,
        group_size=group_size,
        allow_lossy=allow_lossy,
    )

    if plan.status == "blocked":
        return EXIT_PREFLIGHT_BLOCKED, {
            "ok": False,
            "status": "blocked",
            "exit_code": EXIT_PREFLIGHT_BLOCKED,
            "error": "; ".join(plan.blockers) if plan.blockers else "Preflight blocked.",
            "plan": asdict(plan),
        }

    if dry_run:
        return EXIT_OK, {
            "ok": True,
            "status": "dry_run",
            "exit_code": EXIT_OK,
            "output_path": plan.output_dir,
            "output_size_bytes": 0,
            "plan": asdict(plan),
        }

    out_path = Path(plan.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    started_at = time.time()
    step_logs: list[dict[str, Any]] = []

    for step in plan.steps:
        step_start = time.time()
        try:
            if step.command and step.command[0] == "internal:package_safetensors":
                _run_internal_package_safetensors(Path(step.command[1]), Path(step.command[2]))
                step_logs.append(
                    {
                        "step_id": step.step_id,
                        "returncode": 0,
                        "duration_sec": round(time.time() - step_start, 3),
                    }
                )
            elif step.command and step.command[0] == "internal:convert_service":
                _run_internal_convert_service(
                    preset_id=step.command[1],
                    source_path=step.command[2],
                    output_dir=step.command[3],
                    base_model=plan.base_model,
                    experts=plan.experts,
                    top_k=plan.top_k,
                    group_size=plan.group_size,
                    allow_lossy=plan.allow_lossy,
                )
                step_logs.append(
                    {
                        "step_id": step.step_id,
                        "returncode": 0,
                        "duration_sec": round(time.time() - step_start, 3),
                    }
                )
            else:
                proc = subprocess.run(
                    step.command,
                    cwd=step.working_dir,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                step_logs.append(
                    {
                        "step_id": step.step_id,
                        "command": step.command,
                        "returncode": proc.returncode,
                        "duration_sec": round(time.time() - step_start, 3),
                        "stdout_tail": proc.stdout[-1000:] if proc.stdout else "",
                        "stderr_tail": proc.stderr[-1000:] if proc.stderr else "",
                    }
                )
                if proc.returncode != 0:
                    err_detail = (
                        proc.stderr.strip()
                        or proc.stdout.strip()
                        or f"Step '{step.step_id}' failed with exit code {proc.returncode}"
                    )
                    return EXIT_ERROR, {
                        "ok": False,
                        "status": "failed",
                        "exit_code": EXIT_ERROR,
                        "failed_step": step.step_id,
                        "error": err_detail,
                        "steps": step_logs,
                        "plan": asdict(plan),
                    }
        except Exception as exc:
            step_logs.append(
                {
                    "step_id": step.step_id,
                    "returncode": -1,
                    "error": str(exc),
                    "duration_sec": round(time.time() - step_start, 3),
                }
            )
            return EXIT_ERROR, {
                "ok": False,
                "status": "failed",
                "exit_code": EXIT_ERROR,
                "failed_step": step.step_id,
                "error": str(exc),
                "steps": step_logs,
                "plan": asdict(plan),
            }

    manifest = {
        "schema_version": "1.0",
        "preset_id": plan.preset_id,
        "source_path": plan.source_path,
        "output_dir": plan.output_dir,
        "base_model": plan.base_model,
        "imatrix_path": plan.imatrix_path,
        "experts": plan.experts,
        "top_k": plan.top_k,
        "group_size": plan.group_size,
        "allow_lossy": plan.allow_lossy,
        "completed_at_epoch": round(time.time(), 3),
        "duration_sec": round(time.time() - started_at, 3),
        "host": platform.platform(),
    }
    manifest_path = out_path / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    output_size_bytes = _compute_path_size_bytes(out_path)

    return EXIT_OK, {
        "ok": True,
        "status": "completed",
        "exit_code": EXIT_OK,
        "output_dir": plan.output_dir,
        "output_path": plan.output_dir,
        "output_size_bytes": output_size_bytes,
        "manifest_path": str(manifest_path),
        "duration_sec": manifest["duration_sec"],
        "steps": step_logs,
    }


def verify_output(output_path: str) -> VerifyResult:
    """Verify converted output artifacts for structural integrity and non-emptiness."""
    p = Path(output_path).expanduser().resolve()
    checks: list[VerifyCheck] = []
    sha_map: dict[str, str] = {}

    if not p.exists():
        checks.append(VerifyCheck("exists", False, f"Output path does not exist: {p}"))
        return VerifyResult(
            output_path=str(p),
            passed=False,
            detected_format="missing",
            total_size_bytes=0,
            file_count=0,
            checks=checks,
        )

    checks.append(VerifyCheck("exists", True, "Output path exists."))
    inspection = inspect_source(str(p))

    if inspection.total_size_bytes <= 0:
        checks.append(VerifyCheck("non_empty", False, "Output artifact has 0 bytes."))
    else:
        checks.append(
            VerifyCheck(
                "non_empty",
                True,
                f"Total size {inspection.total_size_bytes:,} bytes across {inspection.file_count} file(s).",
            )
        )

    target_files: list[Path] = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
    weight_targets = [
        f
        for f in target_files
        if f.suffix.lower() in (".gguf", ".safetensors", ".onnx", ".bin", ".pt")
    ]

    if not weight_targets:
        checks.append(
            VerifyCheck(
                "weight_artifacts_present",
                False,
                "No recognized model weight files (.gguf, .safetensors, .onnx, .bin, .pt) found.",
            )
        )
    else:
        checks.append(
            VerifyCheck(
                "weight_artifacts_present",
                True,
                f"Found {len(weight_targets)} weight file(s).",
            )
        )

    for wf in weight_targets:
        rel = wf.name if p.is_file() else str(wf.relative_to(p))
        if wf.suffix.lower() == ".gguf":
            ok, ver = _inspect_gguf_header(wf)
            checks.append(
                VerifyCheck(
                    f"gguf_header:{rel}",
                    ok,
                    f"Valid GGUF v{ver}" if ok else "Invalid GGUF magic header.",
                )
            )
        elif wf.suffix.lower() == ".safetensors":
            ok, detail = _validate_safetensors_header(wf)
            checks.append(VerifyCheck(f"safetensors_header:{rel}", ok, detail))
        sha_map[rel] = _sha256_file(wf)

    if p.is_dir():
        manifest_file = p / MANIFEST_FILENAME
        if manifest_file.is_file():
            parsed = _read_json_safe(manifest_file)
            checks.append(
                VerifyCheck(
                    "manifest_valid",
                    parsed is not None,
                    "Valid DataForge manifest." if parsed else "Corrupted manifest JSON.",
                )
            )

    passed = all(c.passed for c in checks)
    return VerifyResult(
        output_path=str(p),
        passed=passed,
        detected_format=inspection.detected_format,
        total_size_bytes=inspection.total_size_bytes,
        file_count=inspection.file_count,
        sha256=sha_map,
        checks=checks,
    )


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------


def _emit(data: Any, as_json: bool, text_formatter: Any) -> None:
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(text_formatter(data))


def _format_presets_text(items: list[dict[str, Any]]) -> str:
    lines = [f"{'ID':<26} {'FORMAT':<12} {'QUANT':<10} DESCRIPTION"]
    lines.append("-" * 88)
    for item in items:
        q = item.get("quantization") or "-"
        lines.append(
            f"{item['id']:<26} {item['target_format']:<12} {q:<10} {item['description']}"
        )
    return "\n".join(lines)


def _format_toolchains_text(items: list[dict[str, Any]]) -> str:
    lines = [f"{'NAME':<24} {'KIND':<16} {'STATUS':<10} LOCATION / VERSION"]
    lines.append("-" * 84)
    for item in items:
        status = "OK" if item["available"] else "MISSING"
        loc = item.get("path_or_version") or "-"
        lines.append(f"{item['name']:<24} {item['kind']:<16} {status:<10} {loc}")
    return "\n".join(lines)


def _format_inspect_text(info: dict[str, Any]) -> str:
    lines = [
        f"Source:       {info['source_path']}",
        f"Exists:       {info['exists']}",
        f"Format:       {info['detected_format']}",
        f"Size:         {info['total_size_bytes']:,} bytes ({info['file_count']} files)",
        f"Architecture: {info.get('architecture') or '-'}",
        f"Model Type:   {info.get('model_type') or '-'}",
        f"LoRA Adapter: {info['is_lora_adapter']}",
        f"MoE:          {info['is_moe']}"
        + (
            f" (experts={info['num_experts']}, top_k={info['experts_per_tok']})"
            if info["is_moe"]
            else ""
        ),
    ]
    if info.get("warnings"):
        lines.append("Warnings:")
        for w in info["warnings"]:
            lines.append(f"  - {w}")
    return "\n".join(lines)


def _format_plan_text(plan: dict[str, Any]) -> str:
    lines = [
        f"Status:       {plan['status'].upper()}",
        f"Preset:       {plan['preset_id']}",
        f"Source:       {plan['source_path']}",
        f"Output Dir:   {plan['output_dir']}",
        f"Est. Size:    {plan['estimated_output_bytes']:,} bytes",
    ]
    if plan.get("blockers"):
        lines.append("Blockers:")
        for b in plan["blockers"]:
            lines.append(f"  [X] {b}")
    if plan.get("warnings"):
        lines.append("Warnings:")
        for w in plan["warnings"]:
            lines.append(f"  [!] {w}")
    if plan.get("steps"):
        lines.append("Steps:")
        for idx, s in enumerate(plan["steps"], start=1):
            lines.append(f"  {idx}. {s['title']}: {' '.join(s['command'])}")
    return "\n".join(lines)


def _format_verify_text(res: dict[str, Any]) -> str:
    lines = [
        f"Output:  {res['output_path']}",
        f"Result:  {'PASS' if res['passed'] else 'FAIL'}",
        f"Format:  {res['detected_format']}",
        f"Size:    {res['total_size_bytes']:,} bytes ({res['file_count']} files)",
        "Checks:",
    ]
    for c in res["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        lines.append(f"  [{mark}] {c['name']}: {c['detail']}")
    return "\n".join(lines)


def _format_recipes_text(items: list[dict[str, Any]]) -> str:
    if not items:
        return "No compression recipes available."
    lines = [f"{'ID':<28} {'TARGET':<10} {'QUANT':<10} NAME"]
    lines.append("-" * 84)
    for item in items:
        rid = str(item.get("recipe_id") or item.get("id") or "-")
        target = str(item.get("target_format") or "-")
        quant = str(item.get("base_quantization") or item.get("quantization") or item.get("default_quant") or "-")
        name = str(item.get("name") or rid)
        lines.append(f"{rid:<28} {target:<10} {quant:<10} {name}")
    return "\n".join(lines)


def _format_learned_recipe_text(recipe: dict[str, Any]) -> str:
    rid = recipe.get("recipe_id") or recipe.get("id") or "-"
    lines = [
        f"Recipe ID:    {rid}",
        f"Name:         {recipe.get('name') or rid}",
        f"Target:       {recipe.get('target_format') or '-'}",
        f"Quantization: {recipe.get('base_quantization') or recipe.get('quantization') or recipe.get('default_quant') or '-'}",
    ]
    if recipe.get("saved_path"):
        lines.append(f"Saved Path:   {recipe['saved_path']}")
    return "\n".join(lines)


def _build_service_request_from_cli(
    *,
    source_path: str,
    preset_id: str | None,
    output_dir: str | None,
    base_model: str | None = None,
    dry_run: bool = False,
    imatrix_path: str | None = None,
    experts: int | None = None,
    top_k: int | None = None,
    group_size: int | None = None,
    allow_lossy: bool = False,
    recipe_id: str | None = None,
) -> Any:
    from dataforge_workbench.converter import ConvertRequest

    options: dict[str, Any] = {}
    if recipe_id:
        options["recipe_id"] = recipe_id
    if imatrix_path:
        options["imatrix_path"] = imatrix_path
    if group_size is not None:
        options["q_group_size"] = group_size
        options["group_size"] = group_size
    if experts is not None:
        options["num_experts"] = experts
    if top_k is not None:
        options["top_k"] = top_k

    svc_preset_id: str | None = None
    if preset_id:
        svc_preset_id = _CONVERTER_SERVICE_PRESET_MAP.get(preset_id, preset_id.replace("-", "_"))

    return ConvertRequest(
        source_path=source_path,
        output_path=output_dir,
        preset_id=svc_preset_id,
        base_model_path=base_model,
        allow_lossy=allow_lossy,
        dry_run=dry_run,
        options=options,
    )


# ---------------------------------------------------------------------------
# CLI Registration & Handler
# ---------------------------------------------------------------------------


def register_convert_parser(subparsers: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register the `convert` command and all its subcommands."""
    convert_parser = subparsers.add_parser(
        "convert",
        help="Inspect, plan, run, and verify model format conversions.",
    )
    convert_sub = convert_parser.add_subparsers(
        dest="convert_subcommand",
        required=True,
        help="Conversion subcommands",
    )

    # presets [--all] [--json]
    p_presets = convert_sub.add_parser("presets", help="List available conversion presets.")
    p_presets.add_argument("--all", action="store_true", help="Include advanced/hidden presets.")
    p_presets.add_argument("--json", action="store_true", help="Output as JSON.")

    # recipes [--json]
    p_recipes = convert_sub.add_parser("recipes", help="List built-in and learned compression recipes.")
    p_recipes.add_argument("--json", action="store_true", help="Output as JSON.")

    # learn-recipe --source <path> [--id <id>] [--name <name>] [--no-save] [--json]
    p_learn = convert_sub.add_parser(
        "learn-recipe",
        help="Learn a reusable compression recipe from an existing quantized model.",
    )
    p_learn.add_argument("--source", required=True, help="Path to reference quantized GGUF/MLX model.")
    p_learn.add_argument("--id", dest="recipe_id", default=None, help="Optional custom recipe ID.")
    p_learn.add_argument("--name", default=None, help="Optional human-readable recipe name.")
    p_learn.add_argument("--no-save", action="store_true", help="Do not persist the learned recipe to disk.")
    p_learn.add_argument("--json", action="store_true", help="Output as JSON.")

    # inspect <source_path> [--json]
    p_inspect = convert_sub.add_parser("inspect", help="Inspect a model file or directory.")
    p_inspect.add_argument("source_path", help="Path to source model file or directory.")
    p_inspect.add_argument("--json", action="store_true", help="Output as JSON.")

    # plan <source_path> [--preset <id>] [--recipe <recipe_id>] [--output <dir>] [--base-model <path>] [--group-size N] [--allow-lossy] [--json]
    p_plan = convert_sub.add_parser("plan", help="Run preflight checks and print conversion plan.")
    p_plan.add_argument("source_path", help="Path to source model file or directory.")
    p_plan.add_argument("--preset", default=None, help="Conversion preset ID.")
    p_plan.add_argument("--recipe", default=None, help="Compression recipe ID.")
    p_plan.add_argument("--output", default=None, help="Target output directory.")
    p_plan.add_argument("--base-model", default=None, help="Base model path (for LoRA adapters).")
    p_plan.add_argument("--group-size", type=int, default=None, help="Quantization group size.")
    p_plan.add_argument("--allow-lossy", action="store_true", help="Allow lossy dequantization/conversion.")
    p_plan.add_argument("--json", action="store_true", help="Output as JSON.")

    # run <source_path> [--preset <id>] [--recipe <recipe_id>] --output <dir> [--base-model <path>] [--dry-run]
    #     [--imatrix <path>] [--experts N] [--top-k K] [--group-size N] [--allow-lossy] [--json]
    p_run = convert_sub.add_parser("run", help="Execute a model conversion.")
    p_run.add_argument("source_path", help="Path to source model file or directory.")
    p_run.add_argument("--preset", default=None, help="Conversion preset ID.")
    p_run.add_argument("--recipe", default=None, help="Compression recipe ID.")
    p_run.add_argument("--output", required=True, help="Target output directory.")
    p_run.add_argument("--base-model", default=None, help="Base model path (for LoRA adapters).")
    p_run.add_argument("--dry-run", action="store_true", help="Run preflight only without executing.")
    p_run.add_argument("--imatrix", default=None, help="Path to importance matrix file.")
    p_run.add_argument("--experts", type=int, default=None, help="Override MoE expert count.")
    p_run.add_argument("--top-k", type=int, default=None, help="Override MoE active experts (top-k).")
    p_run.add_argument("--group-size", type=int, default=None, help="Quantization group size.")
    p_run.add_argument("--allow-lossy", action="store_true", help="Allow lossy dequantization/conversion.")
    p_run.add_argument("--json", action="store_true", help="Output as JSON.")

    # verify <output_path> [--json]
    p_verify = convert_sub.add_parser("verify", help="Verify converted model output integrity.")
    p_verify.add_argument("output_path", help="Path to converted output file or directory.")
    p_verify.add_argument("--json", action="store_true", help="Output as JSON.")

    # toolchains [--json]
    p_toolchains = convert_sub.add_parser("toolchains", help="Check installed conversion toolchains.")
    p_toolchains.add_argument("--json", action="store_true", help="Output as JSON.")

    # format-schema [--json]
    p_fmt_schema = convert_sub.add_parser("format-schema", help="Print JSON Schema v1 for Model Format SDK specs.")
    p_fmt_schema.add_argument("--json", action="store_true", help="Output as JSON.")

    # format-validate --spec <path_or_json> [--json]
    p_fmt_val = convert_sub.add_parser("format-validate", help="Validate a declarative format spec JSON.")
    p_fmt_val.add_argument("--spec", required=True, help="Path to spec JSON file or inline JSON string.")
    p_fmt_val.add_argument("--json", action="store_true", help="Output as JSON.")

    # format-plan <source_path> [--format-ref <ref>] [--spec <path_or_json>] [--workspace-root <dir>] [--allow-lossy] [--json]
    p_fmt_plan = convert_sub.add_parser("format-plan", help="Build a deterministic format conversion plan.")
    p_fmt_plan.add_argument("source_path", help="Path to source checkpoint.")
    p_fmt_plan.add_argument("--format-ref", default=None, help="FormatRef e.g. builtin.moe_cold@1.0.0.")
    p_fmt_plan.add_argument("--spec", default=None, help="Path to spec JSON file or inline JSON string.")
    p_fmt_plan.add_argument("--workspace-root", default=None, help="Confine paths inside workspace root.")
    p_fmt_plan.add_argument("--allow-lossy", action="store_true", help="Acknowledge lossy conversion.")
    p_fmt_plan.add_argument("--json", action="store_true", help="Output as JSON.")

    # format-run <source_path> --output <path> [--format-ref <ref>] [--spec <path_or_json>] [--expected-digest <sha>] ...
    p_fmt_run = convert_sub.add_parser("format-run", help="Run verified indexed_v1 conversion.")
    p_fmt_run.add_argument("source_path", help="Path to source checkpoint.")
    p_fmt_run.add_argument("--output", required=True, help="Destination output file path.")
    p_fmt_run.add_argument("--format-ref", default=None, help="FormatRef e.g. builtin.moe_cold@1.0.0.")
    p_fmt_run.add_argument("--spec", default=None, help="Path to spec JSON file or inline JSON string.")
    p_fmt_run.add_argument("--expected-digest", default=None, help="Fail with PLAN_STALE if plan digest changed.")
    p_fmt_run.add_argument("--workspace-root", default=None, help="Confine paths inside workspace root.")
    p_fmt_run.add_argument("--overwrite", action="store_true", help="Allow overwriting output file.")
    p_fmt_run.add_argument("--allow-lossy", action="store_true", help="Acknowledge lossy conversion.")
    p_fmt_run.add_argument("--json", action="store_true", help="Output as JSON.")

    # format-verify <output_path> [--source <path>] [--mode lossless|lossy] [--json]
    p_fmt_ver = convert_sub.add_parser("format-verify", help="Verify an indexed_v1 artifact.")
    p_fmt_ver.add_argument("output_path", help="Path to indexed_v1 artifact.")
    p_fmt_ver.add_argument("--source", default=None, help="Optional source checkpoint for byte-exact comparison.")
    p_fmt_ver.add_argument("--mode", default="lossless", choices=["lossless", "lossy"], help="Verification mode.")
    p_fmt_ver.add_argument("--json", action="store_true", help="Output as JSON.")

    # format-inspect <path> [--json]
    p_fmt_insp = convert_sub.add_parser("format-inspect", help="Inspect a SafeTensors or indexed_v1 artifact.")
    p_fmt_insp.add_argument("path", help="Path to checkpoint or indexed_v1 file.")
    p_fmt_insp.add_argument("--json", action="store_true", help="Output as JSON.")

    convert_parser.set_defaults(func=handle_convert_command)
    return convert_parser


def handle_convert_command(args: argparse.Namespace) -> int:
    """Execute the parsed `convert` CLI command.

    Exit codes:
    - 0: Success
    - 1: Runtime error or verification failure
    - 2: Preflight blocked
    """
    subcmd = getattr(args, "convert_subcommand", None)
    as_json = bool(getattr(args, "json", False))

    try:
        if subcmd == "presets":
            show_all = bool(getattr(args, "all", False))
            items = [
                asdict(p)
                for p in PRESETS.values()
                if show_all or p.default_visible
            ]
            _emit(items, as_json, _format_presets_text)
            return EXIT_OK

        if subcmd == "recipes":
            from dataforge_workbench.converter import ModelConverterService

            items = ModelConverterService().recipes()
            _emit(items, as_json, _format_recipes_text)
            return EXIT_OK

        if subcmd in {
            "format-schema",
            "format-validate",
            "format-plan",
            "format-run",
            "format-verify",
            "format-inspect",
        }:
            return _handle_format_sdk_subcommand(subcmd, args, as_json)

        if subcmd == "learn-recipe":
            from dataforge_workbench.converter import ModelConverterService

            learned = ModelConverterService().learn_recipe(
                args.source,
                recipe_id=getattr(args, "recipe_id", None),
                name=getattr(args, "name", None),
                save=not bool(getattr(args, "no_save", False)),
            )
            _emit(learned, as_json, _format_learned_recipe_text)
            return EXIT_OK

        if subcmd == "toolchains":
            items = [asdict(t) for t in detect_toolchains()]
            _emit(items, as_json, _format_toolchains_text)
            return EXIT_OK

        if subcmd == "inspect":
            info = asdict(inspect_source(args.source_path))
            _emit(info, as_json, _format_inspect_text)
            return EXIT_OK if info["exists"] else EXIT_ERROR

        if subcmd == "plan":
            recipe_id = getattr(args, "recipe", None)
            if not args.preset and not recipe_id:
                raise ValueError("Either --preset or --recipe must be provided for `convert plan`.")
            if recipe_id:
                from dataforge_workbench.converter import ModelConverterService

                svc = ModelConverterService()
                req = _build_service_request_from_cli(
                    source_path=args.source_path,
                    preset_id=args.preset,
                    output_dir=args.output,
                    base_model=args.base_model,
                    dry_run=True,
                    group_size=getattr(args, "group_size", None),
                    allow_lossy=bool(getattr(args, "allow_lossy", False)),
                    recipe_id=recipe_id,
                )
                report = svc.preflight(req)
                payload = {
                    "status": "ready" if report.ok else "blocked",
                    "preset_id": args.preset or "",
                    "recipe_id": recipe_id,
                    "source_path": str(Path(args.source_path).expanduser().resolve()),
                    "output_dir": str(Path(args.output).expanduser().resolve()) if args.output else "",
                    "estimated_output_bytes": report.estimated_output_bytes,
                    "available_disk_bytes": report.disk_free_bytes,
                    "disk_free_bytes": report.disk_free_bytes,
                    "blockers": list(report.errors),
                    "warnings": list(report.warnings),
                    "preflight": report.to_dict(),
                }
                _emit(payload, as_json, _format_plan_text)
                return EXIT_PREFLIGHT_BLOCKED if not report.ok else EXIT_OK

            plan = build_preflight_plan(
                source_path=args.source_path,
                preset_id=args.preset,
                output_dir=args.output,
                base_model=args.base_model,
                group_size=getattr(args, "group_size", None),
                allow_lossy=bool(getattr(args, "allow_lossy", False)),
            )
            plan_dict = asdict(plan)
            _emit(plan_dict, as_json, _format_plan_text)
            return EXIT_PREFLIGHT_BLOCKED if plan.status == "blocked" else EXIT_OK

        if subcmd == "run":
            recipe_id = getattr(args, "recipe", None)
            if not args.preset and not recipe_id:
                raise ValueError("Either --preset or --recipe must be provided for `convert run`.")
            if recipe_id:
                from dataforge_workbench.converter import ModelConverterService

                svc = ModelConverterService()
                req = _build_service_request_from_cli(
                    source_path=args.source_path,
                    preset_id=args.preset,
                    output_dir=args.output,
                    base_model=args.base_model,
                    dry_run=bool(args.dry_run),
                    imatrix_path=args.imatrix,
                    experts=args.experts,
                    top_k=args.top_k,
                    group_size=getattr(args, "group_size", None),
                    allow_lossy=bool(getattr(args, "allow_lossy", False)),
                    recipe_id=recipe_id,
                )
                res = svc.run_sync(req)
                res_dict = res.to_dict()
                res_dict["ok"] = res.success
                res_dict["recipe_id"] = recipe_id
                code = EXIT_OK if res.success else (
                    EXIT_PREFLIGHT_BLOCKED if res.backend == "preflight" else EXIT_ERROR
                )
                res_dict["exit_code"] = code
                if as_json:
                    print(json.dumps(res_dict, indent=2, ensure_ascii=False))
                elif res.success:
                    print(
                        f"Conversion {'planned (dry-run)' if res.dry_run else 'completed'} "
                        f"in {res.duration_seconds}s -> {res.output_path}"
                    )
                else:
                    print(f"Conversion failed: {res.error}", file=sys.stderr)
                return code

            code, result = run_conversion(
                source_path=args.source_path,
                preset_id=args.preset,
                output_dir=args.output,
                base_model=args.base_model,
                dry_run=bool(args.dry_run),
                imatrix_path=args.imatrix,
                experts=args.experts,
                top_k=args.top_k,
                group_size=getattr(args, "group_size", None),
                allow_lossy=bool(getattr(args, "allow_lossy", False)),
            )
            if as_json:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                if code == EXIT_PREFLIGHT_BLOCKED:
                    print(_format_plan_text(result["plan"]))
                elif result.get("status") == "dry_run":
                    print("DRY RUN (no commands executed)\n")
                    print(_format_plan_text(result["plan"]))
                elif code == EXIT_OK:
                    print(
                        f"Conversion completed in {result['duration_sec']}s -> {result['output_dir']}"
                    )
                else:
                    print(
                        f"Conversion failed at step '{result.get('failed_step')}': "
                        f"{result.get('error', 'non-zero exit code')}",
                        file=sys.stderr,
                    )
            return code

        if subcmd == "verify":
            res = verify_output(args.output_path)
            res_dict = asdict(res)
            _emit(res_dict, as_json, _format_verify_text)
            return EXIT_OK if res.passed else EXIT_ERROR

        err = {"ok": False, "error": f"Unknown convert subcommand: {subcmd}"}
        if as_json:
            print(json.dumps(err, indent=2))
        else:
            print(err["error"], file=sys.stderr)
        return EXIT_ERROR

    except Exception as exc:
        err = {"ok": False, "error": str(exc), "exit_code": EXIT_ERROR}
        if as_json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR


# ---------------------------------------------------------------------------
# MCP Entrypoint
# ---------------------------------------------------------------------------


def mcp_dataforge_convert(action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """MCP tool entrypoint for DataForge conversion actions.

    Supported actions:
    - `presets`: optional `all` (bool)
    - `toolchains`: no required fields
    - `inspect`: requires `source_path`
    - `preflight`: requires `source_path`, `preset`; optional `output`, `base_model`, `imatrix`, `experts`, `top_k`
    - `run`: requires `source_path`, `preset`, `output`; optional `base_model`, `dry_run`, `imatrix`, `experts`, `top_k`
    - `verify`: requires `output_path`
    """
    data = payload if isinstance(payload, dict) else {}

    try:
        if action == "presets":
            show_all = bool(data.get("all", False))
            items = [
                asdict(p)
                for p in PRESETS.values()
                if show_all or p.default_visible
            ]
            return {
                "ok": True,
                "action": action,
                "exit_code": EXIT_OK,
                "presets": items,
            }

        if action == "toolchains":
            items = [asdict(t) for t in detect_toolchains()]
            return {
                "ok": True,
                "action": action,
                "exit_code": EXIT_OK,
                "toolchains": items,
            }

        if action == "inspect":
            source_path = data.get("source_path")
            if not source_path or not isinstance(source_path, str):
                return {
                    "ok": False,
                    "action": action,
                    "exit_code": EXIT_ERROR,
                    "error": "Missing required string field: 'source_path'.",
                }
            info = inspect_source(source_path)
            return {
                "ok": info.exists,
                "action": action,
                "exit_code": EXIT_OK if info.exists else EXIT_ERROR,
                "inspection": asdict(info),
            }

        if action == "preflight":
            source_path = data.get("source_path")
            preset = data.get("preset")
            if not source_path or not preset:
                return {
                    "ok": False,
                    "action": action,
                    "exit_code": EXIT_ERROR,
                    "error": "Missing required fields: 'source_path' and 'preset'.",
                }
            plan = build_preflight_plan(
                source_path=str(source_path),
                preset_id=str(preset),
                output_dir=data.get("output"),
                base_model=data.get("base_model"),
                imatrix_path=data.get("imatrix"),
                experts=int(data["experts"]) if data.get("experts") is not None else None,
                top_k=int(data["top_k"]) if data.get("top_k") is not None else None,
                group_size=int(data["group_size"]) if data.get("group_size") is not None else None,
                allow_lossy=bool(data.get("allow_lossy", False)),
            )
            blocked = plan.status == "blocked"
            return {
                "ok": not blocked,
                "action": action,
                "exit_code": EXIT_PREFLIGHT_BLOCKED if blocked else EXIT_OK,
                "plan": asdict(plan),
            }

        if action == "run":
            source_path = data.get("source_path")
            preset = data.get("preset")
            output_dir = data.get("output")
            if not source_path or not preset or not output_dir:
                return {
                    "ok": False,
                    "action": action,
                    "exit_code": EXIT_ERROR,
                    "error": "Missing required fields: 'source_path', 'preset', and 'output'.",
                }
            code, result = run_conversion(
                source_path=str(source_path),
                preset_id=str(preset),
                output_dir=str(output_dir),
                base_model=data.get("base_model"),
                dry_run=bool(data.get("dry_run", False)),
                imatrix_path=data.get("imatrix"),
                experts=int(data["experts"]) if data.get("experts") is not None else None,
                top_k=int(data["top_k"]) if data.get("top_k") is not None else None,
                group_size=int(data["group_size"]) if data.get("group_size") is not None else None,
                allow_lossy=bool(data.get("allow_lossy", False)),
            )
            return {
                "action": action,
                **result,
                "exit_code": code,
            }

        if action == "verify":
            output_path = data.get("output_path")
            if not output_path or not isinstance(output_path, str):
                return {
                    "ok": False,
                    "action": action,
                    "exit_code": EXIT_ERROR,
                    "error": "Missing required string field: 'output_path'.",
                }
            res = verify_output(output_path)
            return {
                "ok": res.passed,
                "action": action,
                "exit_code": EXIT_OK if res.passed else EXIT_ERROR,
                "verification": asdict(res),
            }

        return {
            "ok": False,
            "action": action,
            "exit_code": EXIT_ERROR,
            "error": (
                f"Unsupported action '{action}'. "
                "Supported actions: presets, toolchains, inspect, preflight, run, verify."
            ),
        }

    except Exception as exc:
        return {
            "ok": False,
            "action": action,
            "exit_code": EXIT_ERROR,
            "error": str(exc),
        }


def _load_spec_arg(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError("SPEC_INVALID $: JSON object required")
        return parsed
    p = Path(stripped)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("SPEC_INVALID $: JSON object required")
    return data


def _check_workspace_root(target: str | Path, workspace_root: str | None, label: str) -> None:
    if not workspace_root:
        return
    root = Path(workspace_root).resolve(strict=True)
    resolved = Path(target).resolve(strict=False)
    if not resolved.is_relative_to(root):
        from dataforge_workbench.converter.formats.bridge import FormatBridgeError

        raise FormatBridgeError(
            "PATH_OUTSIDE_WORKSPACE",
            f"{label} '{target}' is outside workspace root '{root}'.",
        )


def _handle_format_sdk_subcommand(subcmd: str, args: argparse.Namespace, as_json: bool) -> int:
    from dataforge_workbench.converter.formats.bridge import (
        FormatBridgeError,
        build_format_plan,
        get_format_schema_v1,
        inspect_format_artifact,
        run_format_conversion,
        verify_format_output,
    )
    from dataforge_workbench.converter.formats.spec import validate as validate_spec

    try:
        if subcmd == "format-schema":
            payload = get_format_schema_v1()
            _emit(payload, as_json, lambda d: json.dumps(d, indent=2, ensure_ascii=False))
            return EXIT_OK

        if subcmd == "format-validate":
            spec = _load_spec_arg(getattr(args, "spec", None))
            assert spec is not None
            validated = validate_spec(spec)
            payload = {
                "ok": True,
                "format_ref": f"{validated['id']}@{validated['version']}",
                "spec": validated,
            }
            _emit(payload, as_json, lambda d: json.dumps(d, indent=2, ensure_ascii=False))
            return EXIT_OK

        if subcmd == "format-plan":
            src = getattr(args, "source_path")
            ws_root = getattr(args, "workspace_root", None)
            _check_workspace_root(src, ws_root, "source_path")
            spec = _load_spec_arg(getattr(args, "spec", None))
            plan_data = build_format_plan(
                src,
                format_ref=getattr(args, "format_ref", None),
                format_spec=spec,
                allow_lossy=bool(getattr(args, "allow_lossy", False)),
            )
            _emit(plan_data, as_json, lambda d: json.dumps(d, indent=2, ensure_ascii=False))
            return EXIT_OK

        if subcmd == "format-run":
            src = getattr(args, "source_path")
            out = getattr(args, "output")
            ws_root = getattr(args, "workspace_root", None)
            _check_workspace_root(src, ws_root, "source_path")
            _check_workspace_root(out, ws_root, "output")
            spec = _load_spec_arg(getattr(args, "spec", None))
            receipt = run_format_conversion(
                src,
                out,
                format_ref=getattr(args, "format_ref", None),
                format_spec=spec,
                expected_plan_digest=getattr(args, "expected_digest", None),
                overwrite=bool(getattr(args, "overwrite", False)),
                allow_lossy=bool(getattr(args, "allow_lossy", False)),
            )
            _emit(receipt, as_json, lambda d: json.dumps(d, indent=2, ensure_ascii=False))
            return EXIT_OK

        if subcmd == "format-verify":
            out = getattr(args, "output_path")
            ver = verify_format_output(
                out,
                source_path=getattr(args, "source", None),
                mode=str(getattr(args, "mode", "lossless")),
            )
            _emit(ver, as_json, lambda d: json.dumps(d, indent=2, ensure_ascii=False))
            return EXIT_OK

        if subcmd == "format-inspect":
            insp = inspect_format_artifact(getattr(args, "path"))
            _emit(insp, as_json, lambda d: json.dumps(d, indent=2, ensure_ascii=False))
            return EXIT_OK

        return EXIT_ERROR
    except FormatBridgeError as exc:
        err = {"ok": False, **exc.to_dict()}
        _emit(err, as_json, lambda d: json.dumps(d, indent=2, ensure_ascii=False))
        return EXIT_ERROR
    except Exception as exc:
        msg = str(exc)
        code = "SPEC_INVALID" if msg.startswith("SPEC_INVALID") else "FORMAT_ERROR"
        err = {"ok": False, "error_code": code, "message": msg}
        _emit(err, as_json, lambda d: json.dumps(d, indent=2, ensure_ascii=False))
        return EXIT_ERROR


def main(argv: list[str] | None = None) -> int:
    """Standalone CLI entrypoint for direct execution."""
    parser = argparse.ArgumentParser(prog="dataforge")
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_convert_parser(subparsers)
    args = parser.parse_args(argv)
    return handle_convert_command(args)


if __name__ == "__main__":
    raise SystemExit(main())