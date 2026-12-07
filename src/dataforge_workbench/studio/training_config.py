"""Version-independent overrides and capability checks for Studio training."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, get_args

from dataforge_workbench.security.paths import open_artifact_file
from dataforge_workbench.state.repository import canonical_json

from .bundles import DecodeBudget
from .models import VALID_EXECUTION_MODES, StudioError

Scheduler = Literal["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"]
Optimizer = Literal["adamw_8bit", "paged_adamw_8bit", "adamw_torch", "adamw_torch_fused", "adafactor", "sgd"]
QuantizationMode = Literal["none", "4bit", "8bit"]
GradientCheckpointing = Literal["off", "standard", "unsloth"]

_INTEGER_BOUNDS = {
    "lora_alpha": (1, None),
    "gradient_accumulation_steps": (1, 128),
    "seed": (0, 2147483647),
    "eval_steps": (1, 10000),
    "early_stopping_patience": (1, 50),
}
_FLOAT_BOUNDS = {
    "lora_dropout": 0.5,
    "warmup_ratio": 0.5,
    "weight_decay": 0.3,
    "max_grad_norm": 10.0,
    "neftune_noise_alpha": 20.0,
    "eval_split_ratio": 0.5,
}
_CHOICES = {
    "lr_scheduler_type": get_args(Scheduler),
    "optim": get_args(Optimizer),
    "quantization_mode": get_args(QuantizationMode),
    "gradient_checkpointing": get_args(GradientCheckpointing),
}
_TARGET_PRESETS = ("auto", "all_linear", "attention_only", "attention_mlp")
_MODULE_NAME = re.compile(r"[A-Za-z0-9_]+(?:\.(?=-*[A-Za-z0-9_])[A-Za-z0-9_-]+)*")

_TORCH_MODES = frozenset(VALID_EXECUTION_MODES) - {"local_mlx"}
_SFT_ONLY = frozenset({"sft"})
_TARGET_CAPABILITIES = {
    "text_causal": (_TORCH_MODES, frozenset({"sft", "dpo", "orpo"})),
    "text_seq2seq": (_TORCH_MODES, _SFT_ONLY),
    "text_mlx": (frozenset({"local_mlx"}), _SFT_ONLY),
    "vlm": (_TORCH_MODES, _SFT_ONLY),
    "whisper": (_TORCH_MODES, _SFT_ONLY),
}
TARGET_FAMILIES = frozenset(_TARGET_CAPABILITIES)
_CUDA_OPTIMIZERS = ("adamw_8bit", "paged_adamw_8bit", "adamw_torch_fused")
_MIN_IMAGE_PIXELS = 256
_MAX_IMAGE_PIXELS = DecodeBudget().max_image_pixels
_DEFAULT_MIN_PIXELS = 256 * 28 * 28
_DEFAULT_MAX_PIXELS = 1024 * 28 * 28


def _integer(value: Any, name: str, low: int, high: int | None) -> int:
    bounds = f"at least {low}" if high is None else f"between {low} and {high}"
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise StudioError("DF618", f"{name} must be an integer {bounds}")
    try:
        parsed = int(value)
        if (isinstance(value, float) and value != parsed) or parsed < low or (high is not None and parsed > high):
            raise ValueError
    except (ValueError, OverflowError):
        raise StudioError("DF618", f"{name} must be an integer {bounds}") from None
    return parsed


def _number(value: Any, name: str, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise StudioError("DF618", f"{name} must be a finite number between 0 and {high}")
    try:
        parsed = float(value)
        if not 0.0 <= parsed <= high:
            raise ValueError
    except (ValueError, OverflowError):
        raise StudioError("DF618", f"{name} must be a finite number between 0 and {high}") from None
    return parsed or 0.0


@dataclass(frozen=True)
class ProTrainingConfig:
    """Explicit overrides for the runtime's existing training defaults."""

    lora_alpha: int | None = None
    lora_dropout: float | None = None
    target_modules: str | tuple[str, ...] | None = None
    gradient_accumulation_steps: int | None = None
    lr_scheduler_type: Scheduler | None = None
    warmup_ratio: float | None = None
    weight_decay: float | None = None
    max_grad_norm: float | None = None
    seed: int | None = None
    optim: Optimizer | None = None
    quantization_mode: QuantizationMode | None = None
    gradient_checkpointing: GradientCheckpointing | None = None
    neftune_noise_alpha: float | None = None
    packing: bool | None = None
    eval_split_ratio: float | None = None
    eval_steps: int | None = None
    early_stopping_patience: int | None = None
    load_best_model_at_end: bool | None = None

    def __post_init__(self) -> None:
        for name, (low, high) in _INTEGER_BOUNDS.items():
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _integer(value, name, low, high))
        for name, high in _FLOAT_BOUNDS.items():
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _number(value, name, high))
        for name, choices in _CHOICES.items():
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or value not in choices):
                raise StudioError("DF618", f"{name} must be one of {', '.join(choices)}")
        for name in ("packing", "load_best_model_at_end"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise StudioError("DF618", f"{name} must be a boolean")

        modules = self.target_modules
        if modules is not None and not (isinstance(modules, str) and modules in _TARGET_PRESETS):
            if not isinstance(modules, (tuple, list)) or not 1 <= len(modules) <= 16 or any(
                not isinstance(item, str) or not 1 <= len(item) <= 64 or not _MODULE_NAME.fullmatch(item)
                for item in modules
            ):
                raise StudioError("DF618", "target_modules must be a preset or 1..16 safe module identifiers")
            object.__setattr__(self, "target_modules", tuple(modules))

        if self.eval_split_ratio is not None and 0.0 < self.eval_split_ratio < 0.05:
            raise StudioError("DF618", "eval_split_ratio must be 0 or between 0.05 and 0.5")
        if (self.early_stopping_patience is not None or self.load_best_model_at_end is True) and (
            not self.eval_split_ratio or self.eval_steps is None
        ):
            raise StudioError(
                "DF618", "Early stopping and best-model loading require eval_split_ratio > 0 and eval_steps",
            )
        if self.early_stopping_patience is not None and self.load_best_model_at_end is False:
            raise StudioError("DF618", "Early stopping is incompatible with load_best_model_at_end=False")

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return JSON-compatible overrides, omitting unset values."""
        result = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                result[field.name] = list(value) if isinstance(value, tuple) else value
        return result


def parse_pro_training_config(raw: Mapping[str, Any] | ProTrainingConfig | None) -> ProTrainingConfig:
    if isinstance(raw, ProTrainingConfig):
        return raw
    if raw is None:
        return ProTrainingConfig()
    if not isinstance(raw, Mapping):
        raise StudioError("DF618", "pro_config must be a mapping")
    if any(not isinstance(key, str) for key in raw):
        raise StudioError("DF618", "pro_config keys must be strings")
    allowed = {field.name for field in fields(ProTrainingConfig)}
    unknown = sorted(repr(key) for key in raw.keys() - allowed)
    if unknown:
        raise StudioError("DF618", f"Unknown pro_config fields: {', '.join(unknown)}")
    return ProTrainingConfig(**raw)


def validate_pro_config_for_target(
    config: ProTrainingConfig,
    *,
    target_family: str,
    execution_mode: str,
    objective: str = "sft",
    max_pixels: int | None = None,
    min_pixels: int | None = None,
    unsloth_active: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Return normalized overrides and any hardware checks the runtime still needs."""
    if not isinstance(target_family, str) or target_family not in TARGET_FAMILIES:
        raise StudioError("DF618", "Unsupported target_family")
    modes, objectives = _TARGET_CAPABILITIES[target_family]
    if not isinstance(execution_mode, str) or execution_mode not in modes:
        raise StudioError("DF618", f"Unsupported execution_mode for {target_family}")
    if not isinstance(objective, str) or objective not in objectives:
        raise StudioError("DF618", f"Unsupported training objective for {target_family}")

    if config.packing and (target_family != "text_causal" or objective != "sft"):
        raise StudioError("DF618", "packing requires text_causal with the sft objective")
    if target_family == "text_mlx":
        if config.quantization_mode in ("4bit", "8bit"):
            raise StudioError("DF618", "text_mlx uses the checkpoint's quantization")
        if config.optim in (*_CUDA_OPTIMIZERS, "adamw_torch"):
            raise StudioError("DF618", "The selected optim is unavailable on text_mlx")
        if config.neftune_noise_alpha is not None:
            raise StudioError("DF618", "neftune_noise_alpha is unavailable on text_mlx")
    if config.gradient_checkpointing == "unsloth" and (
        unsloth_active is not True
        or target_family not in ("text_causal", "vlm")
        or execution_mode not in ("local", "ssh_remote", "colab_api", "notebook_fallback")
    ):
        raise StudioError("DF618", "Unsloth checkpointing requires an active Unsloth runtime for text_causal or VLM")

    effective = config.to_canonical_dict()
    if min_pixels is not None or max_pixels is not None:
        if target_family != "vlm":
            raise StudioError("DF618", "min_pixels and max_pixels require a VLM target")
        for name, value in (("min_pixels", min_pixels), ("max_pixels", max_pixels)):
            if value is not None:
                effective[name] = _integer(value, name, _MIN_IMAGE_PIXELS, _MAX_IMAGE_PIXELS)
        if effective.get("min_pixels", _DEFAULT_MIN_PIXELS) > effective.get("max_pixels", _DEFAULT_MAX_PIXELS):
            raise StudioError("DF618", "min_pixels must be less than or equal to max_pixels")

    warnings = []
    if config.quantization_mode in ("4bit", "8bit") or config.optim in _CUDA_OPTIMIZERS:
        warnings.append("Verify CUDA and the required quantization or optimizer support on the training runtime.")
    return effective, warnings


def _canonical_setting(value: Any) -> Any:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise StudioError("DF618", "Effective settings keys must be strings")
        return {key: _canonical_setting(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_setting(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def compute_effective_settings_digest(
    base_settings: Mapping[str, Any],
    pro_config: ProTrainingConfig,
    dataset_path_or_bytes: str | Path | bytes,
) -> str:
    """Hash effective settings and dataset content independently of the dataset location."""
    dataset_hash = hashlib.sha256()
    if isinstance(dataset_path_or_bytes, bytes):
        dataset_hash.update(dataset_path_or_bytes)
    else:
        try:
            with open_artifact_file(Path(dataset_path_or_bytes)) as handle:
                while chunk := handle.read(1024 * 1024):
                    dataset_hash.update(chunk)
        except (OSError, TypeError, ValueError) as exc:
            raise StudioError("DF618", "Dataset must be readable and supplied as a regular file or bytes") from exc

    try:
        payload = canonical_json({
            "dataset_sha256": dataset_hash.hexdigest(),
            "settings": _canonical_setting({**base_settings, **pro_config.to_canonical_dict()}),
        }).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise StudioError("DF618", "Effective settings must be serializable as finite JSON") from exc
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"
