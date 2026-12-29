"""Unit tests for DF-112 open-weight model family presets."""

from __future__ import annotations

import pytest

from dataforge_workbench.studio.finetune_templates import (
    MODEL_FAMILY_PRESETS,
    ModelFamilyPreset,
    get_model_family_preset,
    list_model_family_presets,
    resolve_model_family_preset,
)
from dataforge_workbench.studio.models import DEFAULT_BASE_MODELS
from dataforge_workbench.studio.recipe_io import (
    TRAINING_PRESET_SCHEMA_VERSION,
    dumps_training_preset,
    parse_training_preset_json,
)
from dataforge_workbench.studio.training_config import (
    parse_pro_training_config,
    validate_pro_config_for_target,
)


def test_modern_model_family_presets_cover_required_families() -> None:
    presets = list_model_family_presets()
    assert len(presets) == len(MODEL_FAMILY_PRESETS)
    ids = {preset.preset_id for preset in presets}
    assert {"qwen3-4b", "qwen3-8b", "llama-3.2", "gemma-3", "gemma-4", "deepseek-r1-distill"} <= ids
    families = {preset.family for preset in presets}
    assert {"qwen3", "llama-3.2", "gemma-3", "gemma-4", "deepseek"} <= families


def test_all_presets_pass_pro_config_and_preset_codec_validation() -> None:
    for preset in list_model_family_presets():
        assert isinstance(preset, ModelFamilyPreset)
        assert preset.target_family == "text_causal"
        assert preset.chat_template_source == "tokenizer_builtin"
        assert preset.default_target_modules
        assert preset.recommended_lora_r in {4, 8, 16, 32, 64, 128}
        assert preset.recommended_lora_alpha >= 1
        assert preset.recommended_max_seq_length >= 256
        assert preset.requires_cuda_for_quantization is True
        assert "not measured" in preset.vram_guidance.lower() or "not_measured" in preset.vram_guidance.lower()

        pro_cfg = parse_pro_training_config(preset.to_pro_config_dict())
        effective, warnings = validate_pro_config_for_target(
            pro_cfg,
            target_family=preset.target_family,
            execution_mode="local",
            objective="sft",
        )
        assert effective["target_modules"] == list(preset.default_target_modules)
        assert effective["quantization_mode"] == preset.recommended_quantization
        assert effective["lora_alpha"] == preset.recommended_lora_alpha
        if preset.recommended_quantization in ("4bit", "8bit"):
            assert warnings

        encoded = dumps_training_preset(
            pro_cfg,
            name=preset.display_name,
            target_family=preset.target_family,
            notes=preset.notes,
            hyperparameters={
                "lora_r": preset.recommended_lora_r,
                "lora_alpha": preset.recommended_lora_alpha,
                "max_seq_length": preset.recommended_max_seq_length,
            },
        )
        decoded = parse_training_preset_json(encoded)
        assert decoded["schema_version"] == TRAINING_PRESET_SCHEMA_VERSION
        assert decoded["target_family"] == preset.target_family
        assert decoded["pro_config"].to_canonical_dict() == effective


def test_gemma4_preset_avoids_hardcoded_unverified_params_or_tokens() -> None:
    gemma4 = get_model_family_preset("gemma-4")
    assert gemma4 is not None
    assert gemma4.approx_params_b is None
    assert gemma4.chat_template_source == "tokenizer_builtin"
    assert "not_measured" in gemma4.vram_guidance.lower()
    assert "tokenizer" in gemma4.notes.lower()


@pytest.mark.parametrize(
    ("model_id", "expected_preset_id"),
    [
        ("Qwen/Qwen3-0.6B", "qwen3-4b"),
        ("Qwen/Qwen3-4B", "qwen3-4b"),
        ("Qwen/Qwen3-8B", "qwen3-8b"),
        ("unsloth/Llama-3.2-3B-Instruct-bnb-4bit", "llama-3.2"),
        ("google/gemma-3-4b-it", "gemma-3"),
        ("google/gemma-4-E2B-it", "gemma-4"),
        ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "deepseek-r1-distill"),
        ("facebook/nllb-200-distilled-600M", None),
        ("", None),
    ],
)
def test_resolve_model_family_preset(model_id: str, expected_preset_id: str | None) -> None:
    resolved = resolve_model_family_preset(model_id)
    assert (resolved.preset_id if resolved is not None else None) == expected_preset_id


def test_backward_compatibility_with_default_base_models() -> None:
    assert "Qwen/Qwen2.5-0.5B-Instruct" in DEFAULT_BASE_MODELS
    assert "Qwen/Qwen3-0.6B" in DEFAULT_BASE_MODELS
    assert resolve_model_family_preset("Qwen/Qwen3-0.6B") is not None
    assert get_model_family_preset("nonexistent-preset") is None
