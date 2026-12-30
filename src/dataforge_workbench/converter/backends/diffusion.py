"""Diffusion model conversion backend (SD 1.5, SDXL, Pony, Flux).

Supports Diffusers directory layouts (``unet/`` or ``transformer/`` + ``vae/``)
and single-file ``.safetensors`` checkpoints with:
- Target dtypes: ``fp16``, ``bf16``, ``fp8_e4m3fn`` (UNet/Transformer only)
- Mandatory VAE Preservation Guard: ``vae`` / ``first_stage_model`` tensors are
  ALWAYS kept at ``fp16`` or ``fp32`` and NEVER quantized to 4-bit/8-bit/FP8.
- Single-file repackage metadata planning and zero-weight-load ``dry_run``.
- Strict stdlib-only top-level imports (``torch``, ``safetensors``, ``diffusers``
  are lazily imported only inside runtime conversion methods).
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import shutil
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..base import (
    ConversionCancelledError,
    ConversionError,
    ConverterBackend,
    ConvertRequest,
    ConvertResult,
    ModelFormat,
    ModelInspection,
    TargetFormat,
    ToolchainMissingError,
    ToolchainStatus,
    atomic_output_dir,
    emit_progress,
    safe_atomic_move,
)

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[float, str], None]

MAX_SAFETENSORS_HEADER_BYTES = 10 * 1024 * 1024  # 10 MiB DoS cap

SUPPORTED_DIFFUSION_TARGET_DTYPES: frozenset[str] = frozenset(
    {"fp16", "bf16", "fp8_e4m3fn"}
)
ALLOWED_VAE_DTYPES: frozenset[str] = frozenset({"fp16", "fp32"})
DISALLOWED_VAE_QUANT_DTYPES: frozenset[str] = frozenset(
    {
        "fp8",
        "fp8_e4m3fn",
        "fp8_e5m2",
        "int8",
        "uint8",
        "8bit",
        "8-bit",
        "int4",
        "uint4",
        "nf4",
        "fp4",
        "4bit",
        "4-bit",
        "q4",
        "q8",
    }
)

_DTYPE_ALIASES: dict[str, str] = {
    "fp16": "fp16",
    "float16": "fp16",
    "f16": "fp16",
    "half": "fp16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp32": "fp32",
    "float32": "fp32",
    "f32": "fp32",
    "fp8": "fp8_e4m3fn",
    "fp8_e4m3": "fp8_e4m3fn",
    "fp8_e4m3fn": "fp8_e4m3fn",
    "float8_e4m3fn": "fp8_e4m3fn",
    "diffusion_fp8": "fp8_e4m3fn",
    "fp8_e5m2": "fp8_e5m2",
    "float8_e5m2": "fp8_e5m2",
    "int8": "int8",
    "8bit": "int8",
    "8-bit": "int8",
    "gpu_int8": "int8",
    "int4": "int4",
    "4bit": "int4",
    "4-bit": "int4",
    "nf4": "nf4",
    "gpu_nf4": "nf4",
}

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

_TARGET_DTYPE_BYTES: dict[str, int] = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "fp8_e4m3fn": 1,
    "fp8_e5m2": 1,
    "int8": 1,
}

_VAE_PREFIXES: tuple[str, ...] = (
    "first_stage_model.",
    "vae.",
    "vae/",
    "vae:",
    "ae.encoder.",
    "ae.decoder.",
    "ae.quant_conv.",
    "ae.post_quant_conv.",
    "quant_conv.",
    "post_quant_conv.",
)

_T5_ENCODER_PREFIXES: tuple[str, ...] = (
    "encoder.block.",
    "encoder.final_layer_norm.",
    "encoder.embed_tokens.",
)

_TEXT_ENCODER_PREFIXES: tuple[str, ...] = (
    "cond_stage_model.",
    "conditioner.",
    "text_encoder.",
    "text_encoder_2.",
    "text_encoder_3.",
    "text_encoders.",
    "clip_l.",
    "clip_g.",
    "t5xxl.",
    "t5.",
    "text_model.",
) + _T5_ENCODER_PREFIXES

_UNET_TRANSFORMER_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "unet.",
    "transformer.",
    "double_blocks.",
    "single_blocks.",
    "transformer_blocks.",
    "single_transformer_blocks.",
    "down_blocks.",
    "up_blocks.",
    "mid_block.",
    "input_blocks.",
    "middle_block.",
    "output_blocks.",
    "conv_in.",
    "conv_out.",
    "conv_norm_out.",
    "time_embedding.",
    "time_embed.",
    "time_in.",
    "img_in.",
    "txt_in.",
    "vector_in.",
    "guidance_in.",
    "final_layer.",
    "x_embedder.",
    "context_embedder.",
    "time_text_embed.",
    "proj_out.",
    "norm_out.",
)

_FLUX_KEY_PREFIXES: tuple[str, ...] = (
    "double_blocks.",
    "single_blocks.",
    "transformer_blocks.",
    "single_transformer_blocks.",
    "transformer.transformer_blocks.",
    "transformer.single_transformer_blocks.",
    "model.diffusion_model.double_blocks.",
    "model.diffusion_model.single_blocks.",
    "model.diffusion_model.guidance_in.",
    "model.diffusion_model.img_in.",
    "model.diffusion_model.txt_in.",
    "guidance_in.",
    "img_in.",
    "txt_in.",
    "x_embedder.",
    "context_embedder.",
)

_AUXILIARY_DIR_FILES: tuple[str, ...] = (
    "model_index.json",
    "config.json",
    "scheduler_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "spiece.model",
    "preprocessor_config.json",
)


def _pkg_version(dist_name: str) -> str | None:
    """Return distribution version without importing the package."""
    if importlib.util.find_spec(dist_name) is None:
        return None
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def _normalize_dtype(raw: str | None) -> str:
    key = (raw or "").strip().lower()
    if not key:
        return "fp16"
    return _DTYPE_ALIASES.get(key, key)


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                return {}
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
                return {}
            header_bytes = fh.read(header_len)
            if len(header_bytes) < header_len:
                return {}
            parsed = json.loads(header_bytes.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error):
        return {}


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelledError(f"Diffusion conversion cancelled during: {stage}")


def is_vae_tensor(name: str, *, component: str | None = None) -> bool:
    """Return True if a tensor belongs to the VAE and must never be quantized."""
    comp = (component or "").strip().lower()
    lower = name.strip().lower()

    if lower.startswith(_VAE_PREFIXES):
        return True
    if ".vae." in lower or "_vae." in lower or "first_stage_model" in lower:
        return True

    if comp == "vae":
        return True
    if comp in {"unet", "transformer", "text_encoder", "text_encoder_2", "text_encoder_3"}:
        return False

    # Bare VAE component keys (outside text_encoder/unet/transformer)
    if lower.startswith("decoder."):
        return True
    if lower.startswith("encoder.") and not lower.startswith(_T5_ENCODER_PREFIXES):
        return True
    return False


def classify_diffusion_component(name: str, *, component: str | None = None) -> str:
    """Classify a tensor into ``vae``, ``unet_transformer``, ``text_encoder``, or ``other``."""
    if is_vae_tensor(name, component=component):
        return "vae"

    comp = (component or "").strip().lower()
    if comp in {"unet", "transformer"}:
        return "unet_transformer"
    if comp.startswith("text_encoder"):
        return "text_encoder"

    lower = name.strip().lower()
    if lower.startswith(_TEXT_ENCODER_PREFIXES):
        return "text_encoder"
    if lower.startswith(_UNET_TRANSFORMER_PREFIXES):
        return "unet_transformer"
    if "diffusion_model" in lower or "transformer_blocks" in lower:
        return "unet_transformer"
    return "other"


def classify_diffusion_tensor_dtype(
    name: str,
    target_dtype: str,
    *,
    component: str | None = None,
    vae_dtype: str = "fp16",
    source_dtype: str | None = None,
) -> str:
    """Classify target precision for a single Diffusion tensor.

    Enforces the mandatory VAE Preservation Guard:
    - VAE tensors (``first_stage_model.*``, ``vae.*``, ``decoder.*`` / ``encoder.*``
      in VAE component, Flux ``ae.*``) are ALWAYS kept at ``fp16`` or ``fp32`` and
      are NEVER quantized to 4-bit, 8-bit, or FP8.
    - ``fp8_e4m3fn`` is applied ONLY to UNet / Transformer tensors; text encoders
      and auxiliary tensors remain in floating-point (``fp16`` / ``bf16``).
    """
    norm_target = _normalize_dtype(target_dtype)
    norm_vae = _normalize_dtype(vae_dtype)
    if norm_vae not in ALLOWED_VAE_DTYPES:
        raise ConversionError(
            f"VAE Preservation Guard blocked disallowed vae_dtype='{vae_dtype}'. "
            "VAE tensors must stay at 'fp16' or 'fp32'."
        )

    role = classify_diffusion_component(name, component=component)
    lower = name.strip().lower()

    if role == "vae":
        if norm_target == "fp32" or (
            source_dtype is not None and _normalize_dtype(source_dtype) == "fp32" and norm_vae == "fp32"
        ):
            return "fp32"
        return norm_vae

    # Never quantize scale metadata tensors
    if lower.endswith((".weight_scale", ".input_scale", ".scale", "_scale")):
        return "fp32"

    if norm_target == "fp8_e4m3fn":
        if role == "unet_transformer":
            return "fp8_e4m3fn"
        if role == "text_encoder":
            return "bf16" if _normalize_dtype(source_dtype) == "bf16" else "fp16"
        return "fp16"

    if norm_target in {"fp16", "bf16", "fp32"}:
        return norm_target

    # Defensive fallback for quantized target names (e.g., 4bit/8bit/int8/nf4)
    if role == "unet_transformer":
        return norm_target
    return "fp16"


@dataclass(frozen=True, slots=True)
class DiffusionInspectionSummary:
    """Zero-weight-load structural inspection of a Diffusion model."""

    source_path: Path
    layout: str  # "diffusers_directory" | "single_file_safetensors"
    family: str  # "sd15" | "sdxl" | "pony" | "flux" | "unknown"
    architecture: str
    components: list[str]
    shard_paths: list[Path]
    total_size_bytes: int
    tensor_count: int
    vae_tensor_count: int
    unet_tensor_count: int
    text_encoder_tensor_count: int
    other_tensor_count: int
    vae_sample_keys: list[str] = field(default_factory=list)
    unet_sample_keys: list[str] = field(default_factory=list)
    source_metadata: dict[str, Any] = field(default_factory=dict)
    tensor_records: list[tuple[str, str | None, str, int]] = field(default_factory=list)


def _detect_family_from_metadata_and_keys(
    source_path: Path,
    model_index: dict[str, Any],
    unet_cfg: dict[str, Any],
    transformer_cfg: dict[str, Any],
    st_metadata: dict[str, Any],
    tensor_names: list[str],
    cross_attn_dims: set[int],
    has_transformer_dir: bool,
    has_text_encoder_2: bool,
) -> tuple[str, str]:
    hint_blob = " ".join(
        [
            source_path.name,
            str(model_index.get("_class_name", "")),
            str(st_metadata.get("modelspec.architecture", "")),
            str(st_metadata.get("modelspec.title", "")),
            str(st_metadata.get("ss_sd_model_name", "")),
        ]
    ).lower()

    class_name = str(model_index.get("_class_name", ""))

    # 1. Flux
    if (
        has_transformer_dir
        or "flux" in hint_blob
        or bool(transformer_cfg)
        or any(k.startswith(_FLUX_KEY_PREFIXES) for k in tensor_names[:500])
    ):
        return "flux", class_name or "FluxPipeline"

    # 2. Pony (SDXL-derived checkpoint/pipeline)
    if "pony" in hint_blob:
        return "pony", class_name or "StableDiffusionXLPipeline"

    # 3. Structural SDXL signals (authoritative over filename heuristics)
    cross_dim = unet_cfg.get("cross_attention_dim")
    if (
        has_text_encoder_2
        or cross_dim == 2048
        or 2048 in cross_attn_dims
        or any(k.startswith("conditioner.embedders.") for k in tensor_names[:500])
    ):
        return "sdxl", class_name or "StableDiffusionXLPipeline"

    # 4. Structural SD 1.5 signals (evaluated before filename/hint "xl" heuristic)
    if (
        cross_dim == 768
        or 768 in cross_attn_dims
        or any(k.startswith("cond_stage_model.") for k in tensor_names[:500])
    ):
        return "sd15", class_name or "StableDiffusionPipeline"

    # 5. Filename / metadata heuristics when structural hints are absent
    if "xl" in hint_blob:
        return "sdxl", class_name or "StableDiffusionXLPipeline"

    if (
        "stablediffusion" in hint_blob
        or any(k.startswith("model.diffusion_model.") for k in tensor_names[:500])
        or unet_cfg
    ):
        return "sd15", class_name or "StableDiffusionPipeline"

    return "unknown", class_name or "DiffusionPipeline"


def inspect_diffusion_source(source_path: str | Path) -> DiffusionInspectionSummary:
    """Inspect a Diffusers directory or single-file ``.safetensors`` without loading weights."""
    path = Path(source_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Diffusion model path does not exist: {path}")

    tensor_records: list[tuple[str, str | None, str, int]] = []
    tensor_names: list[str] = []
    cross_attn_dims: set[int] = set()
    st_metadata: dict[str, Any] = {}

    def _collect_header(shard: Path, component: str | None) -> None:
        header = _read_safetensors_header(shard)
        meta = header.get("__metadata__")
        if isinstance(meta, dict) and not st_metadata:
            st_metadata.update(meta)
        for name, info in header.items():
            if name == "__metadata__" or not isinstance(info, dict):
                continue
            dtype = str(info.get("dtype", "F16"))
            shape = info.get("shape")
            param_count = 1
            if isinstance(shape, list) and shape:
                for dim in shape:
                    if isinstance(dim, int) and dim > 0:
                        param_count *= dim
                if ("attn2.to_k.weight" in name or "attn2.to_v.weight" in name) and len(shape) == 2:
                    if isinstance(shape[1], int):
                        cross_attn_dims.add(shape[1])
            else:
                param_count = 0
            elem_bytes = _SAFETENSORS_DTYPE_BYTES.get(dtype, 2)
            byte_len = param_count * elem_bytes
            offsets = info.get("data_offsets")
            if isinstance(offsets, list) and len(offsets) == 2:
                try:
                    byte_len = max(0, int(offsets[1]) - int(offsets[0]))
                except (TypeError, ValueError):
                    pass
            tensor_records.append((name, component, dtype, byte_len))
            tensor_names.append(name)

    if path.is_file():
        if path.suffix.lower() != ".safetensors":
            raise ConversionError(
                f"Unsupported single-file diffusion source '{path.name}'. Expected '.safetensors'."
            )
        _collect_header(path, None)
        shard_paths = [path]
        total_size = path.stat().st_size
        layout = "single_file_safetensors"
        components_found: list[str] = []
        model_index: dict[str, Any] = {}
        unet_cfg: dict[str, Any] = {}
        transformer_cfg: dict[str, Any] = {}
        has_transformer_dir = False
        has_text_encoder_2 = False
    else:
        layout = "diffusers_directory"
        model_index = _read_json_safe(path / "model_index.json")
        unet_cfg = _read_json_safe(path / "unet" / "config.json")
        transformer_cfg = _read_json_safe(path / "transformer" / "config.json")
        has_transformer_dir = (path / "transformer").is_dir()
        has_text_encoder_2 = (path / "text_encoder_2").is_dir()

        candidate_components = (
            "unet",
            "transformer",
            "vae",
            "text_encoder",
            "text_encoder_2",
            "text_encoder_3",
        )
        components_found = [c for c in candidate_components if (path / c).is_dir()]
        shard_paths = []
        for comp in components_found:
            comp_shards = sorted((path / comp).glob("*.safetensors"))
            for shard in comp_shards:
                shard_paths.append(shard)
                _collect_header(shard, comp)

        if not shard_paths:
            # Fallback: root-level .safetensors inside directory
            for shard in sorted(path.glob("*.safetensors")):
                shard_paths.append(shard)
                _collect_header(shard, None)

        if not shard_paths:
            raise ConversionError(
                f"No '.safetensors' shard files found in diffusion directory '{path}'."
            )

        total_size = sum(
            p.stat().st_size for p in path.rglob("*") if p.is_file()
        )

    family, architecture = _detect_family_from_metadata_and_keys(
        source_path=path,
        model_index=model_index,
        unet_cfg=unet_cfg,
        transformer_cfg=transformer_cfg,
        st_metadata=st_metadata,
        tensor_names=tensor_names,
        cross_attn_dims=cross_attn_dims,
        has_transformer_dir=has_transformer_dir,
        has_text_encoder_2=has_text_encoder_2,
    )

    vae_count = 0
    unet_count = 0
    te_count = 0
    other_count = 0
    vae_samples: list[str] = []
    unet_samples: list[str] = []

    for name, comp, _dtype, _bytes in tensor_records:
        role = classify_diffusion_component(name, component=comp)
        if role == "vae":
            vae_count += 1
            if len(vae_samples) < 5:
                vae_samples.append(f"{comp}/{name}" if comp else name)
        elif role == "unet_transformer":
            unet_count += 1
            if len(unet_samples) < 5:
                unet_samples.append(f"{comp}/{name}" if comp else name)
        elif role == "text_encoder":
            te_count += 1
        else:
            other_count += 1

    if layout == "single_file_safetensors":
        if unet_count:
            components_found.append("transformer" if family == "flux" else "unet")
        if vae_count:
            components_found.append("vae")
        if te_count:
            components_found.append("text_encoder")

    return DiffusionInspectionSummary(
        source_path=path,
        layout=layout,
        family=family,
        architecture=architecture,
        components=components_found,
        shard_paths=shard_paths,
        total_size_bytes=total_size,
        tensor_count=len(tensor_records),
        vae_tensor_count=vae_count,
        unet_tensor_count=unet_count,
        text_encoder_tensor_count=te_count,
        other_tensor_count=other_count,
        vae_sample_keys=vae_samples,
        unet_sample_keys=unet_samples,
        source_metadata=st_metadata,
        tensor_records=tensor_records,
    )


def _single_file_key_mapping(family: str) -> dict[str, str]:
    if family == "flux":
        return {
            "transformer": "model.diffusion_model.",
            "vae": "vae.",
            "text_encoder": "text_encoders.clip_l.",
            "text_encoder_2": "text_encoders.t5xxl.",
        }
    if family in {"sdxl", "pony"}:
        return {
            "unet": "model.diffusion_model.",
            "vae": "first_stage_model.",
            "text_encoder": "conditioner.embedders.0.transformer.",
            "text_encoder_2": "conditioner.embedders.1.model.",
        }
    return {
        "unet": "model.diffusion_model.",
        "vae": "first_stage_model.",
        "text_encoder": "cond_stage_model.transformer.",
    }


def _modelspec_arch(family: str) -> str:
    return {
        "sd15": "stable-diffusion-v1",
        "sdxl": "stable-diffusion-xl-v1-base",
        "pony": "stable-diffusion-xl-v1-pony",
        "flux": "flux.1-dev",
    }.get(family, "diffusion-unknown")


class DiffusionBackend(ConverterBackend):
    """Converter backend for SD 1.5, SDXL, Pony, and Flux diffusion models."""

    name: str = "diffusion"
    supported_families: frozenset[str] = frozenset({"sd15", "sdxl", "pony", "flux"})
    supported_target_dtypes: frozenset[str] = SUPPORTED_DIFFUSION_TARGET_DTYPES

    @property
    def backend_id(self) -> str:
        return self.name

    def supported_targets(self) -> set[TargetFormat]:
        return {TargetFormat.DIFFUSION_FP8, TargetFormat.HF_SAFETENSORS}

    def check_toolchain(self) -> ToolchainStatus:
        """Inspect torch/safetensors/diffusers availability without importing them."""
        required = ("torch", "safetensors")
        optional = ("diffusers",)
        versions: dict[str, str] = {}
        missing: list[str] = []

        for pkg in required:
            ver = _pkg_version(pkg)
            if ver is None:
                missing.append(pkg)
            else:
                versions[pkg] = ver

        for pkg in optional:
            ver = _pkg_version(pkg)
            if ver is not None:
                versions[pkg] = ver

        available = len(missing) == 0
        install_hint = "pip install torch safetensors diffusers  # Zero-root venv install"
        if available:
            msg = "Diffusion toolchain ready: " + ", ".join(
                f"{k}=={v}" for k, v in versions.items()
            )
        else:
            msg = (
                f"Missing required diffusion conversion packages: {', '.join(missing)}. "
                f"Install with: {install_hint}"
            )
        return ToolchainStatus(
            backend=self.name,
            available=available,
            version=versions.get("diffusers") or versions.get("torch"),
            missing_packages=missing,
            versions=versions,
            message=msg,
            install_hint=install_hint,
        )

    def estimate_bytes(
        self,
        inspection: ModelInspection,
        request: ConvertRequest,
    ) -> tuple[int, int]:
        """Estimate (output_bytes, peak_disk_bytes) preserving VAE at FP16/FP32."""
        src_bytes = max(1, int(getattr(inspection, "size_bytes", 0) or getattr(inspection, "total_size_bytes", 0)))
        options = getattr(request, "options", None) or getattr(request, "extra_args", None) or {}
        target_dtype = self._resolve_target_dtype(request, options, strict=False)
        if target_dtype == "fp8_e4m3fn":
            # UNet/Transformer halves in FP8 while VAE + text encoders remain FP16/FP32
            out_bytes = max(1, int(src_bytes * 0.58))
        elif target_dtype in {"fp16", "bf16"}:
            src_dtype = _normalize_dtype(getattr(inspection, "dtype", "fp16"))
            out_bytes = max(1, int(src_bytes * 0.5)) if src_dtype == "fp32" else src_bytes
        else:
            out_bytes = src_bytes
        peak_bytes = out_bytes + src_bytes
        return out_bytes, peak_bytes

    def _resolve_target_dtype(
        self,
        request: Any,
        options: dict[str, Any],
        *,
        strict: bool = True,
    ) -> str:
        raw = (
            options.get("target_dtype")
            or options.get("dtype")
            or getattr(request, "quantization", None)
            or getattr(request, "outtype", None)
        )
        if raw is None:
            tgt = getattr(request, "target_format", None)
            if tgt == TargetFormat.DIFFUSION_FP8:
                return "fp8_e4m3fn"
            return "fp16"

        norm = _normalize_dtype(str(raw))
        if strict and norm not in SUPPORTED_DIFFUSION_TARGET_DTYPES:
            raise ConversionError(
                f"Unsupported diffusion target_dtype '{raw}'. "
                "Supported targets: 'fp16', 'bf16', 'fp8_e4m3fn' (UNet/Transformer only, VAE preserved at FP16/FP32)."
            )
        return norm

    def _resolve_vae_dtype(self, options: dict[str, Any], target_dtype: str) -> str:
        if options.get("quantize_vae") or options.get("force_vae_quant"):
            raise ConversionError(
                "VAE Preservation Guard: quantizing the VAE is strictly prohibited. "
                "VAE tensors must remain at FP16 or FP32."
            )
        raw_vae = options.get("vae_dtype")
        if raw_vae is None:
            return "fp32" if target_dtype == "fp32" else "fp16"
        norm_vae = _normalize_dtype(str(raw_vae))
        if norm_vae not in ALLOWED_VAE_DTYPES:
            raise ConversionError(
                f"VAE Preservation Guard: disallowed vae_dtype '{raw_vae}'. "
                "VAE must be preserved at 'fp16' or 'fp32' (never 4-bit/8-bit/FP8)."
            )
        return norm_vae

    def _build_plan(
        self,
        summary: DiffusionInspectionSummary,
        output_path: Path,
        target_dtype: str,
        vae_dtype: str,
        repackage_single_file: bool,
        toolchain: ToolchainStatus,
    ) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
        warnings: list[str] = []
        precision_counts: dict[str, int] = {}
        component_bytes: dict[str, int] = {"vae": 0, "unet_transformer": 0, "text_encoder": 0, "other": 0}
        estimated_out_bytes = 0
        vae_excluded_count = 0

        for name, comp, src_dtype, src_bytes in summary.tensor_records:
            role = classify_diffusion_component(name, component=comp)
            assigned = classify_diffusion_tensor_dtype(
                name,
                target_dtype,
                component=comp,
                vae_dtype=vae_dtype,
                source_dtype=src_dtype,
            )
            precision_counts[assigned] = precision_counts.get(assigned, 0) + 1
            src_elem = _SAFETENSORS_DTYPE_BYTES.get(src_dtype, 2)
            tgt_elem = _TARGET_DTYPE_BYTES.get(assigned, 2)
            scaled_bytes = int(src_bytes * (tgt_elem / max(1, src_elem)))
            component_bytes[role] = component_bytes.get(role, 0) + scaled_bytes
            estimated_out_bytes += scaled_bytes
            if role == "vae" and target_dtype == "fp8_e4m3fn":
                vae_excluded_count += 1

        if summary.vae_tensor_count > 0 and target_dtype == "fp8_e4m3fn":
            warnings.append(
                f"VAE Preservation Guard active: automatically excluded {summary.vae_tensor_count} "
                f"VAE tensor(s) from FP8 quantization and preserved them at {vae_dtype.upper()}."
            )
        elif summary.vae_tensor_count > 0:
            warnings.append(
                f"VAE Preservation Guard active: {summary.vae_tensor_count} VAE tensor(s) "
                f"locked to {vae_dtype.upper()}."
            )

        if repackage_single_file and summary.layout == "diffusers_directory":
            repackage_mode = "diffusers_to_single_file"
        elif summary.layout == "single_file_safetensors" and output_path.suffix.lower() != ".safetensors":
            repackage_mode = "single_file_to_diffusers"
        elif summary.layout == "single_file_safetensors":
            repackage_mode = "single_file_to_single_file"
        else:
            repackage_mode = "diffusers_to_diffusers"

        safetensors_metadata = {
            "format": "pt",
            "dataforge.converter": self.name,
            "dataforge.family": summary.family,
            "dataforge.target_dtype": target_dtype,
            "dataforge.vae_dtype": vae_dtype,
            "dataforge.vae_preserved": "true",
            "modelspec.sai_model_spec": "1.0.0",
            "modelspec.architecture": _modelspec_arch(summary.family),
        }

        vae_preservation = {
            "enforced": True,
            "vae_dtype": vae_dtype,
            "protected_tensor_count": summary.vae_tensor_count,
            "excluded_from_quantization": vae_excluded_count if target_dtype == "fp8_e4m3fn" else summary.vae_tensor_count,
            "sample_protected_keys": summary.vae_sample_keys,
            "blocked_quant_dtypes": sorted(DISALLOWED_VAE_QUANT_DTYPES),
            "warning": warnings[0] if warnings else None,
        }

        repackage_plan = {
            "mode": repackage_mode,
            "single_file_output": repackage_mode.endswith("single_file"),
            "output_path": str(output_path),
            "safetensors_metadata": safetensors_metadata,
            "component_key_mapping": _single_file_key_mapping(summary.family),
        }

        plan: dict[str, Any] = {
            "backend": self.name,
            "source_path": str(summary.source_path),
            "output_path": str(output_path),
            "layout": summary.layout,
            "family": summary.family,
            "architecture": summary.architecture,
            "target_dtype": target_dtype,
            "vae_dtype": vae_dtype,
            "components": summary.components,
            "tensor_counts": {
                "total": summary.tensor_count,
                "unet_transformer": summary.unet_tensor_count,
                "vae": summary.vae_tensor_count,
                "text_encoder": summary.text_encoder_tensor_count,
                "other": summary.other_tensor_count,
            },
            "precision_distribution": precision_counts,
            "estimated_output_bytes": estimated_out_bytes or summary.total_size_bytes,
            "estimated_component_bytes": component_bytes,
            "vae_preservation": vae_preservation,
            "repackage_plan": repackage_plan,
            "warnings": list(warnings),
            "toolchain": toolchain.to_dict(),
        }

        metrics: dict[str, Any] = {
            "family": summary.family,
            "layout": summary.layout,
            "target_dtype": target_dtype,
            "vae_dtype": vae_dtype,
            "total_tensors": summary.tensor_count,
            "unet_transformer_tensors": summary.unet_tensor_count,
            "vae_preserved_tensors": summary.vae_tensor_count,
            "estimated_output_bytes": plan["estimated_output_bytes"],
        }
        return plan, warnings, metrics

    def convert(
        self,
        request: ConvertRequest | Any,
        inspection: ModelInspection | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        *,
        dry_run: bool = False,
    ) -> ConvertResult:
        """Plan or execute Diffusion model precision conversion & repackaging."""
        del inspection
        t0 = time.monotonic()
        effective_dry_run = bool(dry_run or getattr(request, "dry_run", False))
        options = dict(getattr(request, "options", None) or getattr(request, "extra_args", None) or {})
        target_format = getattr(request, "target_format", None) or TargetFormat.DIFFUSION_FP8

        source_path = Path(request.source_path).expanduser()
        if not source_path.exists():
            return ConvertResult(
                success=False,
                backend=self.name,
                target_format=target_format,
                status="failed",
                dry_run=effective_dry_run,
                error=f"Diffusion source path does not exist: {source_path}",
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        try:
            target_dtype = self._resolve_target_dtype(request, options, strict=True)
            vae_dtype = self._resolve_vae_dtype(options, target_dtype)
            summary = inspect_diffusion_source(source_path)
        except ConversionError as exc:
            return ConvertResult(
                success=False,
                backend=self.name,
                target_format=target_format,
                status="failed",
                dry_run=effective_dry_run,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        # Block quantizing a standalone VAE artifact
        if (
            target_dtype == "fp8_e4m3fn"
            and summary.vae_tensor_count > 0
            and summary.unet_tensor_count == 0
        ):
            msg = (
                "VAE Preservation Guard: cannot convert a standalone VAE artifact to FP8/quantized "
                "precision. VAE weights must remain at FP16 or FP32."
            )
            return ConvertResult(
                success=False,
                backend=self.name,
                target_format=target_format,
                status="failed",
                dry_run=effective_dry_run,
                error=msg,
                warnings=[msg],
                metadata={"vae_preservation": {"enforced": True, "blocked": True}},
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        repackage_single_file = bool(options.get("repackage_single_file", False))
        raw_out = getattr(request, "output_path", None)
        if raw_out is not None:
            output_path = Path(raw_out).expanduser()
            if output_path.suffix.lower() == ".safetensors":
                repackage_single_file = True
        else:
            if repackage_single_file or summary.layout == "single_file_safetensors":
                output_path = source_path.parent / f"{source_path.stem}-{target_dtype}.safetensors"
                repackage_single_file = True
            else:
                output_path = source_path.parent / f"{source_path.name}-{target_dtype}"

        toolchain = self.check_toolchain()
        plan, warnings, metrics = self._build_plan(
            summary=summary,
            output_path=output_path,
            target_dtype=target_dtype,
            vae_dtype=vae_dtype,
            repackage_single_file=repackage_single_file,
            toolchain=toolchain,
        )

        emit_progress(progress_cb, 0.10, f"Inspected {summary.family} ({summary.layout}) diffusion model")

        if effective_dry_run:
            emit_progress(progress_cb, 1.0, "Diffusion dry-run plan complete")
            return ConvertResult(
                success=True,
                backend=self.name,
                target_format=target_format,
                output_path=output_path,
                status="dry_run",
                dry_run=True,
                duration_seconds=round(time.monotonic() - t0, 3),
                output_size_bytes=0,
                plan=plan,
                metrics=metrics,
                warnings=warnings,
                metadata={
                    "family": summary.family,
                    "layout": summary.layout,
                    "target_dtype": target_dtype,
                    "vae_dtype": vae_dtype,
                    "vae_preservation": plan["vae_preservation"],
                    "repackage_plan": plan["repackage_plan"],
                    "toolchain_available": toolchain.available,
                },
            )

        if not toolchain.available:
            return ConvertResult(
                success=False,
                backend=self.name,
                target_format=target_format,
                output_path=None,
                status="failed",
                dry_run=False,
                duration_seconds=round(time.monotonic() - t0, 3),
                plan=plan,
                metrics=metrics,
                warnings=warnings,
                error=toolchain.message,
                metadata={
                    "missing_packages": toolchain.missing_packages,
                    "install_hint": toolchain.install_hint,
                    "vae_preservation": plan["vae_preservation"],
                },
            )

        if output_path.exists() and not bool(getattr(request, "overwrite", False)):
            return ConvertResult(
                success=False,
                backend=self.name,
                target_format=target_format,
                output_path=None,
                status="failed",
                dry_run=False,
                duration_seconds=round(time.monotonic() - t0, 3),
                plan=plan,
                metrics=metrics,
                warnings=warnings,
                error=f"Output path already exists and overwrite=False: {output_path}",
            )

        try:
            final_path, actual_size, artifacts = self._execute_conversion(
                summary=summary,
                output_path=output_path,
                target_dtype=target_dtype,
                vae_dtype=vae_dtype,
                plan=plan,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
        except ConversionCancelledError as exc:
            return ConvertResult(
                success=False,
                backend=self.name,
                target_format=target_format,
                status="cancelled",
                cancelled=True,
                dry_run=False,
                duration_seconds=round(time.monotonic() - t0, 3),
                plan=plan,
                metrics=metrics,
                warnings=warnings,
                error=str(exc),
            )
        except Exception as exc:
            return ConvertResult(
                success=False,
                backend=self.name,
                target_format=target_format,
                status="failed",
                dry_run=False,
                duration_seconds=round(time.monotonic() - t0, 3),
                plan=plan,
                metrics=metrics,
                warnings=warnings,
                error=str(exc),
            )

        emit_progress(progress_cb, 1.0, "Diffusion conversion completed")
        return ConvertResult(
            success=True,
            backend=self.name,
            target_format=target_format,
            output_path=final_path,
            status="completed",
            dry_run=False,
            duration_seconds=round(time.monotonic() - t0, 3),
            output_size_bytes=actual_size,
            plan=plan,
            metrics=metrics,
            artifacts=artifacts,
            warnings=warnings,
            metadata={
                "family": summary.family,
                "layout": summary.layout,
                "target_dtype": target_dtype,
                "vae_dtype": vae_dtype,
                "vae_preservation": plan["vae_preservation"],
                "repackage_plan": plan["repackage_plan"],
            },
        )

    def _execute_conversion(
        self,
        *,
        summary: DiffusionInspectionSummary,
        output_path: Path,
        target_dtype: str,
        vae_dtype: str,
        plan: dict[str, Any],
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> tuple[Path, int, dict[str, str]]:
        """Lazy-import ML libraries and write converted tensors atomically."""
        try:
            torch = importlib.import_module("torch")
            from safetensors import safe_open
            from safetensors.torch import save_file
        except ImportError as exc:
            raise ToolchainMissingError(
                f"Missing required runtime package for diffusion conversion: {exc}. "
                "Install with: pip install torch safetensors diffusers"
            ) from exc

        # Optional diffusers hook (validated lazily if installed)
        if importlib.util.find_spec("diffusers") is not None:
            try:
                _diffusers = importlib.import_module("diffusers")  # noqa: F841
            except ImportError:
                pass

        dtype_map: dict[str, Any] = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }
        if hasattr(torch, "float8_e4m3fn"):
            dtype_map["fp8_e4m3fn"] = torch.float8_e4m3fn
        elif target_dtype == "fp8_e4m3fn":
            raise ConversionError(
                "Installed PyTorch build does not support `torch.float8_e4m3fn`."
            )

        repackage_info = plan["repackage_plan"]
        single_file_out = bool(repackage_info["single_file_output"])
        key_mapping: dict[str, str] = repackage_info["component_key_mapping"]
        sf_meta: dict[str, str] = {
            str(k): str(v) for k, v in repackage_info["safetensors_metadata"].items()
        }

        _check_cancelled(cancel_event, "runtime initialization")
        emit_progress(progress_cb, 0.25, "Loading and converting diffusion tensors")

        def _convert_tensor(name: str, tensor: Any, comp: str | None) -> Any:
            target_str = classify_diffusion_tensor_dtype(
                name,
                target_dtype,
                component=comp,
                vae_dtype=vae_dtype,
            )
            if is_vae_tensor(name, component=comp) and target_str not in ALLOWED_VAE_DTYPES:
                raise ConversionError(
                    f"VAE Preservation Guard violation on tensor '{name}': {target_str}"
                )
            torch_dt = dtype_map[target_str]
            return tensor.to(dtype=torch_dt) if tensor.dtype != torch_dt else tensor

        with atomic_output_dir(output_path.parent) as work_dir:
            artifacts: dict[str, str] = {}

            if single_file_out:
                merged_tensors: dict[str, Any] = {}
                total_shards = max(1, len(summary.shard_paths))
                for idx, shard in enumerate(summary.shard_paths):
                    _check_cancelled(cancel_event, f"loading shard {shard.name}")
                    comp = (
                        shard.parent.name
                        if summary.layout == "diffusers_directory" and shard.parent != summary.source_path
                        else None
                    )
                    prefix = key_mapping.get(comp or "", "")
                    with safe_open(str(shard), framework="pt", device="cpu") as fh:
                        for key in fh.keys():
                            out_key = f"{prefix}{key}" if (prefix and not key.startswith(prefix)) else key
                            merged_tensors[out_key] = _convert_tensor(key, fh.get_tensor(key), comp)
                    emit_progress(
                        progress_cb,
                        0.25 + 0.55 * ((idx + 1) / total_shards),
                        f"Processed {shard.name}",
                    )

                stage_file = work_dir / output_path.name
                save_file(merged_tensors, str(stage_file), metadata=sf_meta)
                final_path = safe_atomic_move(stage_file, output_path, overwrite=True)
                actual_size = final_path.stat().st_size
                artifacts["checkpoint"] = str(final_path)
                return final_path, actual_size, artifacts

            # Diffusers directory output
            stage_dir = work_dir / "diffusers_out"
            stage_dir.mkdir(parents=True, exist_ok=True)
            for aux_name in _AUXILIARY_DIR_FILES:
                src_aux = summary.source_path / aux_name
                if src_aux.is_file():
                    shutil.copy2(src_aux, stage_dir / aux_name)

            total_shards = max(1, len(summary.shard_paths))
            for idx, shard in enumerate(summary.shard_paths):
                _check_cancelled(cancel_event, f"converting shard {shard.name}")
                rel = shard.relative_to(summary.source_path) if summary.layout == "diffusers_directory" else Path(shard.name)
                comp = rel.parts[0] if len(rel.parts) > 1 else None
                out_shard = stage_dir / rel
                out_shard.parent.mkdir(parents=True, exist_ok=True)

                # Copy auxiliary files inside component dir (config.json, tokenizer files)
                if comp and (summary.source_path / comp).is_dir():
                    for item in (summary.source_path / comp).iterdir():
                        if item.is_file() and item.suffix.lower() != ".safetensors":
                            dst_item = out_shard.parent / item.name
                            if not dst_item.exists():
                                shutil.copy2(item, dst_item)

                converted: dict[str, Any] = {}
                with safe_open(str(shard), framework="pt", device="cpu") as fh:
                    for key in fh.keys():
                        converted[key] = _convert_tensor(key, fh.get_tensor(key), comp)

                save_file(converted, str(out_shard), metadata=sf_meta)
                artifacts[str(rel)] = str(output_path / rel)
                emit_progress(
                    progress_cb,
                    0.25 + 0.55 * ((idx + 1) / total_shards),
                    f"Converted {rel}",
                )

            final_path = safe_atomic_move(stage_dir, output_path, overwrite=True)
            actual_size = sum(p.stat().st_size for p in final_path.rglob("*") if p.is_file())
            return final_path, actual_size, artifacts


__all__ = [
    "ALLOWED_VAE_DTYPES",
    "DISALLOWED_VAE_QUANT_DTYPES",
    "SUPPORTED_DIFFUSION_TARGET_DTYPES",
    "DiffusionBackend",
    "DiffusionInspectionSummary",
    "classify_diffusion_component",
    "classify_diffusion_tensor_dtype",
    "inspect_diffusion_source",
    "is_vae_tensor",
]
