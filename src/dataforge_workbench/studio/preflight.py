"""Read-only VRAM estimates for LoRA training before a runtime is launched."""

from __future__ import annotations

import math
import re
import sys
from typing import Any

from .huggingface import validate_hf_repo_id
from .models import StudioError, require_text
from .training_config import TARGET_FAMILIES, ProTrainingConfig

_MODEL_SIZE = r"(\d{1,4}(?:\.\d{1,3})?)([bm])"
_SIZE_MARKER = re.compile(rf"(?<![a-z0-9.]){_MODEL_SIZE}(?![a-z0-9])", re.ASCII)
_SIZED_MODEL_FAMILY = re.compile(
    r"^(?:qwen|gemma|nllb|mistral|phi|deepseek)(?=[0-9._-])|(?:^|[-._])llama(?=[0-9._-])",
    re.ASCII,
)
_CHECKPOINT_NAME = re.compile(r"(?:snapshots?|checkpoints?|ckpts?)(?:[-_.]|$)")
_WHISPER_VARIANT = re.compile(r"(?:whisper-)?(tiny|base|small|medium|large-v3-turbo|large(?:-v[123])?|turbo)(?:\.en)?")
# OpenAI Whisper README parameter counts, in billions.
_WHISPER_PARAMS = {"tiny": 0.039, "base": 0.074, "small": 0.244, "medium": 0.769, "large": 1.55, "turbo": 0.809}
_BYTES_PER_WEIGHT = {"none": (2.0, 4.0), "4bit": (0.65, 0.9), "8bit": (1.15, 1.5)}
_VALID_PREFLIGHT_OBJECTIVES = frozenset({"sft", "dpo", "orpo", "whisper_stt", "vlm_sft"})


def _model_params_b(model: str, family: str) -> float | None:
    try:
        repo_id = validate_hf_repo_id(model).lower()
    except StudioError:
        return None
    if "--" in repo_id or repo_id.endswith(".git") or any(
        part.endswith(("-", ".")) for part in repo_id.split("/")
    ):
        return None

    name = repo_id.rsplit("/", 1)[-1]
    if _CHECKPOINT_NAME.match(name):
        return None
    whisper = _WHISPER_VARIANT.fullmatch(name)
    if whisper and (name.startswith("whisper-") or family == "whisper"):
        variant = whisper[1]
        if variant.endswith("turbo"):
            return _WHISPER_PARAMS["turbo"]
        return _WHISPER_PARAMS[variant.split("-")[0]]
    if not _SIZED_MODEL_FAMILY.search(name):
        return None
    sizes = {float(size) / (1000 if unit == "m" else 1) for size, unit in _SIZE_MARKER.findall(name)}
    if len(sizes) == 1:
        return sizes.pop() or None
    return None


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def estimate_training_vram(
    *,
    base_model: str,
    target_family: str = "text_causal",
    batch_size: int = 2,
    max_seq_length: int = 2048,
    lora_r: int = 16,
    quantization_mode: str | None = None,
    gradient_checkpointing: str | None = None,
    available_vram_gb: float | None = None,
    pro_config: ProTrainingConfig | None = None,
    max_pixels: int | None = None,
    known_model_params_b: float | None = None,
    objective: str = "sft",
    images_per_sample: int = 1,
    audio_duration_s: float | None = None,
) -> dict[str, Any]:
    """Estimate a range in GiB using explicit runtime settings, without probing hardware."""
    model = require_text(base_model, "base_model", max_chars=256)
    params_b = None
    if known_model_params_b is None:
        params_b = _model_params_b(model, target_family)
    elif (
        isinstance(known_model_params_b, (int, float))
        and not isinstance(known_model_params_b, bool)
        and 0 < known_model_params_b <= sys.float_info.max
    ):
        params_b = float(known_model_params_b)
    available = None
    if (
        isinstance(available_vram_gb, (int, float))
        and not isinstance(available_vram_gb, bool)
        and 0 < available_vram_gb <= sys.float_info.max
    ):
        available = float(available_vram_gb)

    warnings: list[str] = []
    assumptions: list[str] = []
    result = {
        "min_gb": None,
        "max_gb": None,
        "status": "unknown",
        "known_model_params_b": params_b,
        "available_vram_gb": available,
        "warnings": warnings,
        "assumptions": assumptions,
    }
    if available is None:
        warnings.append("A positive available VRAM value is required to estimate fit.")

    missing = []
    if params_b is None:
        missing.append("a recognizable model name or a positive, finite known_model_params_b override")
    if not isinstance(target_family, str) or target_family not in TARGET_FAMILIES:
        missing.append("a supported target_family")
    for name, value in (("batch_size", batch_size), ("max_seq_length", max_seq_length), ("lora_r", lora_r)):
        if not _positive_int(value):
            missing.append(f"a positive {name}")

    if pro_config is not None:
        if quantization_mode is None:
            quantization_mode = pro_config.quantization_mode
        if gradient_checkpointing is None:
            gradient_checkpointing = pro_config.gradient_checkpointing
    if not isinstance(quantization_mode, str) or quantization_mode not in _BYTES_PER_WEIGHT:
        missing.append("a known quantization_mode")
    if gradient_checkpointing not in ("off", "standard", "unsloth"):
        missing.append("a known gradient_checkpointing mode")
    if target_family == "vlm" and not _positive_int(max_pixels):
        missing.append("a positive max_pixels for VLM input")
    if not isinstance(objective, str) or objective not in _VALID_PREFLIGHT_OBJECTIVES:
        missing.append("a supported training objective")
    if target_family == "vlm" and not _positive_int(images_per_sample):
        missing.append("a positive images_per_sample for VLM input")
    valid_audio_duration = None
    if audio_duration_s is not None:
        if (
            isinstance(audio_duration_s, (int, float))
            and not isinstance(audio_duration_s, bool)
            and math.isfinite(audio_duration_s)
            and 0 < audio_duration_s <= sys.float_info.max
        ):
            valid_audio_duration = float(audio_duration_s)
        else:
            missing.append("a positive finite audio_duration_s")
    if missing:
        warnings.append(f"VRAM range requires {', '.join(missing)}.")
        return result

    assumptions.extend([
        "The model name gives an approximate parameter count." if known_model_params_b is None
        else "The estimate uses the supplied parameter count.",
        "The range assumes LoRA with frozen base weights and estimates adapter state, activations and runtime overhead.",
        f"Memory is in GiB with quantization={quantization_mode} and checkpointing={gradient_checkpointing}.",
    ])
    family_factor = 1.0
    if target_family in ("text_seq2seq", "whisper"):
        family_factor = 1.5
        assumptions.append("The estimate includes memory for both the encoder and decoder.")
        if target_family == "whisper":
            assumptions.append("The audio estimate assumes standard Whisper audio windows.")
            if valid_audio_duration is not None and valid_audio_duration > 30.0:
                chunks = math.ceil(valid_audio_duration / 30.0)
                family_factor *= chunks
                assumptions.append(f"Whisper audio duration ({valid_audio_duration:.1f}s) adds {chunks} window factor(s).")
    elif target_family == "vlm":
        family_factor = 1.25
        if images_per_sample > 1:
            assumptions.append(
                f"The image estimate uses {images_per_sample} images at max_pixels per sample and one token per 14×14 patch.",
            )
        else:
            assumptions.append(
                "The image estimate uses one image at max_pixels per sample and one token per 14×14 patch.",
            )

    objective_activation_factor = 1.0
    ref_weight_factor = 1.0
    if objective == "dpo":
        objective_activation_factor = 2.0
        ref_weight_factor = 1.35
        assumptions.append("DPO estimates double sequence activations for chosen/rejected pairs plus reference logprobs.")
    elif objective == "orpo":
        objective_activation_factor = 2.0
        assumptions.append("ORPO estimates double sequence activations for chosen/rejected pairs.")

    # Heuristic envelope for dense LoRA. The upper bound budgets quadratic attention at long sequence lengths.
    try:
        tokens = max_seq_length
        if target_family == "vlm":
            tokens += images_per_sample * ((max_pixels + 195) // 196)
        length_factor = tokens / 2048
        scale = family_factor * math.sqrt(params_b) * batch_size
        activations = 0.75 * scale * length_factor * objective_activation_factor
        if gradient_checkpointing != "off":
            activations *= 0.55
        attention = 0.6 * scale * length_factor**2 * objective_activation_factor
        adapter = 0.1 * params_b * (lora_r / 16)
        weight_lo, weight_hi = _BYTES_PER_WEIGHT[quantization_mode]
        weight_scale = params_b * 1e9 / 1024**3 * ref_weight_factor
        lower = weight_scale * weight_lo + adapter + 0.6 * activations + 0.75
        upper = weight_scale * weight_hi + 2 * adapter + 1.5 * activations + attention + 1.5
        min_gb = math.floor(100 * lower) / 100
        max_gb = math.ceil(100 * upper) / 100
    except OverflowError:
        warnings.append("Training settings exceed the estimator's numeric range.")
        return result

    result.update(min_gb=min_gb, max_gb=max_gb)
    if available is not None and max_gb > 0:
        if available >= max_gb:
            result["status"] = "fits"
        elif available < min_gb:
            result["status"] = "exceeds"
        else:
            result["status"] = "tight"
            warnings.append("Available VRAM falls inside the estimated range.")
    return result
