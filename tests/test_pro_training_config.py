"""Contract, preset codec, and read-only VRAM estimation tests."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.preflight import estimate_training_vram
from dataforge_workbench.studio.recipe_io import (
    TRAINING_PRESET_SCHEMA_VERSION,
    dumps_training_preset,
    export_training_preset,
    parse_training_preset_json,
)
from dataforge_workbench.studio.training_config import (
    ProTrainingConfig,
    compute_effective_settings_digest,
    parse_pro_training_config,
    validate_pro_config_for_target,
)


def test_defaults_leave_legacy_runtime_settings_untouched() -> None:
    config = parse_pro_training_config(None)
    assert config == parse_pro_training_config({"lora_alpha": None}) == ProTrainingConfig()
    assert all(getattr(config, field.name) is None for field in fields(config))
    assert config.to_canonical_dict() == {}
    assert parse_pro_training_config(config) is config
    with pytest.raises(FrozenInstanceError):
        config.lora_alpha = 16


def test_config_coercion_and_canonical_dict() -> None:
    modules = ["q_proj", "decoder.layers.0.v-proj"]
    config = parse_pro_training_config({
        "target_modules": modules,
        "lora_alpha": "32",
        "gradient_accumulation_steps": 4.0,
        "warmup_ratio": "0.05",
        "lora_dropout": "-0.0",
        "packing": False,
        "seed": 0,
    })
    modules.append("o_proj")
    assert config.target_modules == ("q_proj", "decoder.layers.0.v-proj")
    assert type(config.gradient_accumulation_steps) is int
    assert type(config.warmup_ratio) is float
    assert config.to_canonical_dict() == {
        "target_modules": ["q_proj", "decoder.layers.0.v-proj"],
        "lora_alpha": 32,
        "gradient_accumulation_steps": 4,
        "warmup_ratio": 0.05,
        "lora_dropout": 0.0,
        "packing": False,
        "seed": 0,
    }
    assert parse_pro_training_config(config.to_canonical_dict()) == config


def test_config_accepts_bounds_and_eval_policy() -> None:
    config = ProTrainingConfig(
        lora_dropout=0.5, target_modules=("a" * 64,) * 16, gradient_accumulation_steps=128,
        lr_scheduler_type="constant_with_warmup", warmup_ratio=0.5, weight_decay=0.3,
        max_grad_norm=10, seed=2147483647, optim="adamw_torch_fused", quantization_mode="8bit",
        gradient_checkpointing="standard", neftune_noise_alpha=20, eval_split_ratio=0.05,
        eval_steps=10000, early_stopping_patience=50, load_best_model_at_end=True,
    )
    assert config.eval_split_ratio == 0.05
    assert parse_pro_training_config({"eval_split_ratio": 0}).eval_split_ratio == 0.0


@pytest.mark.parametrize(("field", "value"), [
    ("lora_alpha", True), ("lora_alpha", 0), ("lora_alpha", 2.5), ("lora_alpha", float("inf")),
    ("lora_dropout", False), ("lora_dropout", -0.01), ("lora_dropout", 0.51),
    ("gradient_accumulation_steps", 0), ("gradient_accumulation_steps", 129),
    ("lr_scheduler_type", "inverse_sqrt"), ("lr_scheduler_type", []),
    ("warmup_ratio", float("nan")), ("warmup_ratio", "NaN"), ("warmup_ratio", 0.5001),
    ("weight_decay", 0.31), ("max_grad_norm", "-inf"), ("max_grad_norm", 10.01),
    ("seed", False), ("seed", -1), ("seed", 2147483648),
    ("optim", "adam"), ("quantization_mode", "int4"), ("gradient_checkpointing", True),
    ("neftune_noise_alpha", 20.001), ("packing", "false"), ("load_best_model_at_end", 1),
    ("eval_split_ratio", 0.049), ("eval_split_ratio", 0.501),
    ("eval_steps", 0), ("eval_steps", 10001), ("early_stopping_patience", 51),
    ("target_modules", "q_proj"), ("target_modules", []), ("target_modules", ["q_proj"] * 17),
    ("target_modules", ["x" * 65]), ("target_modules", ["q_proj\n"]),
    ("target_modules", ["q_proj;import os"]), ("target_modules", [False]),
    ("target_modules", ["."]), ("target_modules", [".."]), ("target_modules", [".q_proj"]),
    ("target_modules", ["q_proj."]), ("target_modules", ["decoder..q_proj"]),
    ("target_modules", ["---"]), ("target_modules", ["decoder.---.q_proj"]),
])
def test_invalid_config_values(field: str, value: Any) -> None:
    with pytest.raises(StudioError, match=field) as error:
        parse_pro_training_config({field: value})
    assert error.value.code == "DF618"


@pytest.mark.parametrize("raw", [{"lora_alhpa": 16}, {3: "seed"}, [], "{}"])
def test_invalid_config_objects(raw: Any) -> None:
    with pytest.raises(StudioError) as error:
        parse_pro_training_config(raw)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("overrides", [
    {"early_stopping_patience": 2},
    {"load_best_model_at_end": True, "eval_split_ratio": 0.1},
    {"early_stopping_patience": 2, "eval_split_ratio": 0, "eval_steps": 1},
    {"early_stopping_patience": 2, "load_best_model_at_end": False, "eval_steps": 1},
])
def test_evaluation_requires_split_and_interval(overrides: dict[str, Any]) -> None:
    with pytest.raises(StudioError, match="eval_split_ratio") as error:
        ProTrainingConfig(**overrides)
    assert error.value.code == "DF618"


def test_early_stopping_rejects_explicitly_disabling_best_model_loading() -> None:
    evaluation = {"eval_split_ratio": 0.1, "eval_steps": 5, "early_stopping_patience": 2}
    with pytest.raises(StudioError, match="load_best_model_at_end=False") as error:
        parse_pro_training_config({**evaluation, "load_best_model_at_end": False})
    assert error.value.code == "DF618"
    assert parse_pro_training_config(evaluation).to_canonical_dict() == evaluation
    enabled = parse_pro_training_config({**evaluation, "load_best_model_at_end": True})
    assert enabled.to_canonical_dict()["load_best_model_at_end"] is True
    assert ProTrainingConfig(load_best_model_at_end=False).to_canonical_dict() == {"load_best_model_at_end": False}


@pytest.mark.parametrize(("family", "mode"), [
    ("text_causal", "colab_api"), ("text_seq2seq", "local"), ("text_mlx", "local_mlx"),
    ("vlm", "ssh_remote"), ("whisper", "notebook_fallback"),
])
def test_capabilities_allow_legacy_defaults(family: str, mode: str) -> None:
    assert validate_pro_config_for_target(ProTrainingConfig(), target_family=family, execution_mode=mode) == ({}, [])


@pytest.mark.parametrize(("family", "mode", "objective", "overrides", "message"), [
    ("text_causal", "colab_api", "dpo", {"packing": True}, "packing"),
    ("text_causal", "colab_api", "sft", {"gradient_checkpointing": "unsloth"}, "active Unsloth"),
    ("text_seq2seq", "local", "sft", {"packing": True}, "packing"),
    ("text_seq2seq", "local", "orpo", {}, "objective"),
    ("text_mlx", "local", "sft", {}, "execution_mode"),
    ("text_mlx", "local_mlx", "sft", {"quantization_mode": "4bit"}, "quantization"),
    ("text_mlx", "local_mlx", "sft", {"optim": "paged_adamw_8bit"}, "optim"),
    ("text_mlx", "local_mlx", "sft", {"neftune_noise_alpha": 0.0}, "neftune"),
    ("text_mlx", "local_mlx", "sft", {"gradient_checkpointing": "unsloth"}, "Unsloth"),
    ("vlm", "local_mlx", "sft", {}, "execution_mode"),
    ("vlm", "colab_api", "sft", {"packing": True}, "packing"),
    ("vlm", "colab_api", "sft", {"gradient_checkpointing": "unsloth"}, "active Unsloth"),
    ("whisper", "local", "sft", {"gradient_checkpointing": "unsloth"}, "Unsloth"),
    ("whisper", "local", "sft", {"packing": True}, "packing"),
    ("invalid", "local", "sft", {}, "target_family"),
])
def test_hard_capability_errors(family: str, mode: str, objective: str, overrides: dict, message: str) -> None:
    with pytest.raises(StudioError, match=message) as error:
        validate_pro_config_for_target(
            ProTrainingConfig(**overrides), target_family=family, execution_mode=mode, objective=objective,
        )
    assert error.value.code == "DF618"


@pytest.mark.parametrize("family", ["text_causal", "vlm"])
@pytest.mark.parametrize("mode", ["local", "ssh_remote", "colab_api", "notebook_fallback"])
def test_unsloth_checkpointing_requires_active_capability(family: str, mode: str) -> None:
    config = ProTrainingConfig(gradient_checkpointing="unsloth")
    target = {"target_family": family, "execution_mode": mode}
    with pytest.raises(StudioError, match="active Unsloth") as error:
        validate_pro_config_for_target(config, **target, unsloth_active=False)
    assert error.value.code == "DF618"
    effective, warnings = validate_pro_config_for_target(config, **target, unsloth_active=True)
    assert effective == config.to_canonical_dict() == {"gradient_checkpointing": "unsloth"}
    assert warnings == []


@pytest.mark.parametrize(("family", "mode"), [
    ("text_mlx", "local_mlx"), ("text_seq2seq", "local"), ("whisper", "ssh_remote"),
    ("text_causal", "local_mlx"), ("vlm", "local_mlx"),
])
def test_active_unsloth_does_not_bypass_target_or_mode_constraints(family: str, mode: str) -> None:
    with pytest.raises(StudioError) as error:
        validate_pro_config_for_target(
            ProTrainingConfig(gradient_checkpointing="unsloth"),
            target_family=family, execution_mode=mode, unsloth_active=True,
        )
    assert error.value.code == "DF618"


def test_capabilities_preserve_overrides_and_warn_about_runtime_support() -> None:
    config = ProTrainingConfig(packing=True, quantization_mode="4bit", target_modules="attention_only")
    effective, warnings = validate_pro_config_for_target(config, target_family="text_causal", execution_mode="local")
    assert effective == config.to_canonical_dict()
    assert any("CUDA" in warning for warning in warnings)


def test_vlm_pixel_overrides() -> None:
    config = ProTrainingConfig()
    effective, warnings = validate_pro_config_for_target(
        config, target_family="vlm", execution_mode="local", min_pixels=256, max_pixels=1024,
    )
    assert effective == {"min_pixels": 256, "max_pixels": 1024}
    assert warnings == []


@pytest.mark.parametrize(("family", "pixels"), [
    ("vlm", {"min_pixels": 4096, "max_pixels": 1024}),
    ("vlm", {"max_pixels": 16_777_217}),
    ("vlm", {"min_pixels": True}),
    ("vlm", {"max_pixels": 1024}),  # Below the legacy processor minimum.
    ("text_causal", {"max_pixels": 1024}),
])
def test_invalid_pixel_settings(family: str, pixels: dict) -> None:
    with pytest.raises(StudioError, match="pixels") as error:
        validate_pro_config_for_target(ProTrainingConfig(), target_family=family, execution_mode="local", **pixels)
    assert error.value.code == "DF618"


def test_effective_settings_digest_uses_content_and_merged_settings(tmp_path: Path) -> None:
    dataset = tmp_path / "samples.jsonl"
    content = b"a" * (1024 * 1024) + b"\nb\n"
    dataset.write_bytes(content)
    base = {"lora_alpha": 16, "epochs": 2}
    config = ProTrainingConfig(lora_alpha=32)
    digest = compute_effective_settings_digest(base, config, dataset)
    assert digest.startswith("sha256:") and len(digest) == 71
    assert digest == compute_effective_settings_digest({"epochs": 2, "lora_alpha": 16}, config, content)
    assert digest == compute_effective_settings_digest({"lora_alpha": 32, "epochs": 2}, ProTrainingConfig(), content)
    assert digest != compute_effective_settings_digest(base, ProTrainingConfig(), content)
    assert digest != compute_effective_settings_digest({**base, "epochs": 3}, config, content)
    dataset.write_bytes(content[:-1] + b"!")
    assert digest != compute_effective_settings_digest(base, config, dataset)
    with pytest.raises(StudioError, match="Dataset") as error:
        compute_effective_settings_digest(base, config, tmp_path / "missing.jsonl")
    assert error.value.code == "DF618"


def test_effective_settings_digest_canonicalizes_equivalent_numbers() -> None:
    defaults = ProTrainingConfig()
    content = b"sample"
    digest = compute_effective_settings_digest({"lora_dropout": 0.0}, defaults, content)
    assert digest == compute_effective_settings_digest({"lora_dropout": 0}, defaults, content)
    assert digest == compute_effective_settings_digest({}, ProTrainingConfig(lora_dropout=0.0), content)
    assert digest != compute_effective_settings_digest({"lora_dropout": False}, defaults, content)
    assert compute_effective_settings_digest({"nested": [{"n": 2}]}, defaults, content) == (
        compute_effective_settings_digest({"nested": ({"n": 2.0},)}, defaults, content)
    )


@pytest.mark.parametrize("settings", [{1: "v"}, {"nested": [{1: "v"}]}])
def test_effective_settings_digest_rejects_non_string_keys(settings: dict) -> None:
    with pytest.raises(StudioError, match="keys must be strings") as error:
        compute_effective_settings_digest(settings, ProTrainingConfig(), b"sample")
    assert error.value.code == "DF618"


def test_preset_round_trip_and_inert_metadata() -> None:
    config = ProTrainingConfig(target_modules=("q_proj", "k_proj"), packing=False, eval_split_ratio=0)
    metadata = {
        "name": "  Qwen\x00 LoRA\u202e\u2069 ",
        "target_family": "text_causal",
        "notes": "  Tune\x1b this model.\x85  ",
        "hyperparameters": {
            "epochs": 2, "lora_r": 16, "learning_rate": 2e-4, "max_seq_length": 2048, "batch_size": 2,
            "runtime_spec": "gpu_t4", "src_lang": "jpn_Jpan", "tgt_lang": "vie_Latn", "lisa_layers": 0,
            "training_objective": "sft", "beta": 0.1, "preference_source": "pairs", "pair_trait_filter": None,
            "min_pixels": 256, "max_pixels": 1024, "max_duration_ms": 10000,
        },
    }
    exported = export_training_preset(config, **metadata)
    raw = dumps_training_preset(config, **metadata)
    assert json.loads(raw) == exported
    assert exported["schema_version"] == TRAINING_PRESET_SCHEMA_VERSION
    assert exported["name"] == "Qwen LoRA"
    assert exported["notes"] == "Tune this model."
    assert exported["hyperparameters"] == metadata["hyperparameters"]
    assert parse_training_preset_json(raw) == {**exported, "pro_config": config}
    assert parse_training_preset_json(json.dumps({**exported, "name": metadata["name"], "notes": metadata["notes"]})) == (
        {**exported, "pro_config": config}
    )


@pytest.mark.parametrize(("hyperparameters", "message"), [
    ({"description": "unknown"}, "unknown fields"),
    ({"epochs": {"value": 2}}, "only scalar"),
    ({"batch_size": [2]}, "only scalar"),
    ({"batch_size": (2,)}, "only scalar"),
])
def test_preset_rejects_unknown_or_non_scalar_hyperparameters(hyperparameters: dict, message: str) -> None:
    config = ProTrainingConfig()
    with pytest.raises(StudioError, match=message) as error:
        export_training_preset(config, hyperparameters=hyperparameters)
    assert error.value.code == "DF618"
    raw = json.dumps({**export_training_preset(config), "hyperparameters": hyperparameters})
    with pytest.raises(StudioError, match=message) as error:
        parse_training_preset_json(raw)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("character", ["\x00", "\x1b", "\x7f", "\x85", "\u202e", "\u2066", "\u2069"])
def test_preset_rejects_controls_in_structured_keys_and_values(character: str) -> None:
    config = ProTrainingConfig()
    preset = export_training_preset(config)
    bad_metadata = (
        {"hyperparameters": {f"epochs{character}": 2}},
        {"hyperparameters": {"pair_trait_filter": f"trait{character}"}},
        {"target_family": f"{character}text_causal"},
    )
    for metadata in bad_metadata:
        with pytest.raises(StudioError, match="control or format") as error:
            export_training_preset(config, **metadata)
        assert error.value.code == "DF618"
    for overrides in (
        *bad_metadata,
        {"pro_config": {f"seed{character}": 3}},
        {"pro_config": {"target_modules": [f"decoder{character}"]}},
        {f"schema_version{character}": TRAINING_PRESET_SCHEMA_VERSION},
        {"schema_version": f"{TRAINING_PRESET_SCHEMA_VERSION}{character}"},
    ):
        with pytest.raises(StudioError, match="control or format") as error:
            parse_training_preset_json(json.dumps({**preset, **overrides}))
        assert error.value.code == "DF618"


@pytest.mark.parametrize(("suffix", "message"), [
    ('"pro_config": {}, "schema_version": "duplicate"', "Duplicate key"),
    ('"pro_config": {"seed": 1, "\\u0073eed": 2}', "Duplicate key"),
    ('"pro_config": {}, "hyperparameters": {"nested": [{"x": 1, "x": 2}]}', "Duplicate key"),
    ('"pro_config": {"lora_dropout": NaN}', "Non-finite"),
    ('"pro_config": {"seed": true}', "seed"),
    ('"pro_config": {"lr_sched": "linear"}', "Unknown pro_config"),
    ('"pro_config": {}, "hyperparameters": {"x": 1e999}', "finite JSON"),
    ('"pro_config": {}, "hyperparameters": {"x": "\\ud800"}', "Unicode"),
    ('"pro_config": {}, "script": "echo test"', "unknown top-level"),
    ('"pro_config": null', "pro_config"),
    ('"pro_config": {}, "hyperparameters": []', "hyperparameters"),
    ('"pro_config": {}, "target_family": "arbitrary"', "target_family"),
])
def test_preset_rejects_invalid_json_data(suffix: str, message: str) -> None:
    raw = f'{{"schema_version": "{TRAINING_PRESET_SCHEMA_VERSION}", {suffix}}}'
    with pytest.raises(StudioError, match=message) as error:
        parse_training_preset_json(raw)
    assert error.value.code == "DF618"


def test_preset_rejects_other_versions_and_oversized_metadata() -> None:
    with pytest.raises(StudioError, match="schema_version"):
        parse_training_preset_json('{"schema_version": "dataforge.training_preset.v2", "pro_config": {}}')
    with pytest.raises(StudioError, match="name"):
        export_training_preset(ProTrainingConfig(), name="x" * 129)
    with pytest.raises(StudioError, match="notes"):
        export_training_preset(ProTrainingConfig(), notes="x" * 4097)


def test_preset_byte_cap_applies_to_utf8_and_cannot_be_raised() -> None:
    raw = dumps_training_preset(ProTrainingConfig(), name="é")
    assert parse_training_preset_json(raw, max_bytes=len(raw.encode("utf-8")))["name"] == "é"
    with pytest.raises(StudioError, match="bytes"):
        parse_training_preset_json(raw, max_bytes=len(raw))
    boundary = raw + " " * (65536 - len(raw.encode("utf-8")))
    assert parse_training_preset_json(boundary)["name"] == "é"
    with pytest.raises(StudioError, match="65536 bytes"):
        parse_training_preset_json(boundary + " ", max_bytes=100000)
    with pytest.raises(StudioError, match="65536 bytes"):
        export_training_preset(ProTrainingConfig(), hyperparameters={"pair_trait_filter": "x" * 65536})


def test_preset_enforces_depth_on_import_and_export() -> None:
    raw = export_training_preset(ProTrainingConfig())
    raw["hyperparameters"] = {"epochs": [[[[[[[0]]]]]]]}
    with pytest.raises(StudioError, match="nesting"):
        parse_training_preset_json(json.dumps(raw))
    with pytest.raises(StudioError, match="nesting"):
        export_training_preset(ProTrainingConfig(), hyperparameters=raw["hyperparameters"])
    with pytest.raises(StudioError, match="nesting"):
        parse_training_preset_json("[" * 2000 + "]" * 2000)
    with pytest.raises(StudioError, match="nesting"):
        parse_training_preset_json("[" * 9 + "]" * 9)


def test_vram_statuses_against_estimated_range() -> None:
    settings = {"base_model": "Qwen/Qwen2.5-7B-Instruct", "quantization_mode": "4bit", "gradient_checkpointing": "standard"}
    result = estimate_training_vram(**settings)
    assert result["status"] == "unknown"
    assert result["known_model_params_b"] == 7.0
    assert result["assumptions"] and result["warnings"]
    lower, upper = result["min_gb"], result["max_gb"]
    assert 0 < lower < upper
    for available, status in ((upper, "fits"), ((lower + upper) / 2, "tight"), (lower / 2, "exceeds")):
        estimate = estimate_training_vram(**settings, available_vram_gb=available)
        assert estimate["status"] == status
        assert estimate["available_vram_gb"] == available
        assert estimate["min_gb"] == lower and estimate["max_gb"] == upper


@pytest.mark.parametrize(("model", "params"), [
    ("Qwen/Qwen2.5-0.5B-Instruct", 0.5), ("Qwen2.5-1.5B", 1.5), ("Llama-3.2-3B", 3),
    ("Llama-3.1-8B", 8), ("Qwen2.5-14B", 14), ("Qwen2.5-32B", 32),
    ("Llama-3.1-70B", 70), ("Qwen2.5-72B", 72), ("facebook/nllb-200-distilled-600M", 0.6),
    ("openai/whisper-small", 0.244), ("openai/whisper-medium.en", 0.769),
    ("openai/whisper-large-v3", 1.55), ("openai/whisper-large-v3-turbo", 0.809),
    ("Qwen3-30B-A3B", 30), ("Mixtral-8x7B", None), ("Qwen3-A3B", None),
    ("Qwen3-0.6B-1.7B", None), ("unknown-model", None),
    ("google/gemma-2-2b-it", 2), ("mistralai/Mistral-7B-Instruct-v0.3", 7),
    ("microsoft/Phi-3-mini-3.8B", 3.8), ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 7),
])
def test_vram_parameter_inference(model: str, params: float | None) -> None:
    result = estimate_training_vram(base_model=model, available_vram_gb=128)
    assert result["known_model_params_b"] == params
    assert result["status"] == "unknown" and result["warnings"]


@pytest.mark.parametrize("model", [
    "/checkpoints/snapshot-600M", "snapshot-600M", "checkpoints/snapshot-600M",
    "/runs/7B/model", "/runs/Qwen2.5-7B-Instruct/snapshot-600M",
    "../Qwen2.5-7B-Instruct", "org/../Qwen2.5-7B-Instruct", "org/Qwen2.5-7B-Instruct/",
    "org--name/Qwen2.5-7B-Instruct", "org./Qwen2.5-7B-Instruct", "org/Qwen2.5-7B-Instruct-",
    "org/Qwen2.5-7B-Instruct.git", "checkpoints/Qwen/Qwen2.5-7B-Instruct",
    "~/checkpoints/Qwen2.5-7B-Instruct", "//server/checkpoints/Qwen2.5-7B-Instruct",
    "C:/checkpoints/Qwen2.5-7B-Instruct", "C:Qwen2.5-7B-Instruct",
    r"\checkpoints\Qwen2.5-7B-Instruct", r"checkpoints\Qwen2.5-7B-Instruct",
    "/checkpoints/large-v3", "/checkpoints/openai/whisper-large-v3",
])
def test_vram_unknown_for_invalid_model_ids(model: str) -> None:
    result = estimate_training_vram(
        base_model=model, target_family="whisper", quantization_mode="4bit",
        gradient_checkpointing="standard", available_vram_gb=128,
    )
    assert result["known_model_params_b"] is None and result["status"] == "unknown"
    assert result["min_gb"] is None and result["max_gb"] is None
    assert any("known_model_params_b" in warning for warning in result["warnings"])


@pytest.mark.parametrize("model", [
    "/checkpoints/Qwen2.5-7B-Instruct", r"C:\checkpoints\Qwen2.5-7B-Instruct",
    "./models/nllb-200-distilled-600M", "org/dataset-600M", "org/model-7B", "model-7B",
])
def test_vram_paths_and_unrecognized_models_require_parameter_override(model: str) -> None:
    settings = {"quantization_mode": "4bit", "gradient_checkpointing": "standard", "available_vram_gb": 128}
    result = estimate_training_vram(base_model=model, **settings)
    assert result["known_model_params_b"] is None and result["status"] == "unknown"
    assert result["min_gb"] is None and result["max_gb"] is None
    assert any("known_model_params_b" in warning for warning in result["warnings"])

    result = estimate_training_vram(base_model=model, known_model_params_b=1.25, **settings)
    assert result["known_model_params_b"] == 1.25 and result["status"] == "fits"
    assert any("supplied parameter count" in assumption for assumption in result["assumptions"])


@pytest.mark.parametrize(("model", "family", "params"), [
    ("Qwen/Qwen2.5-7B-Instruct", "text_causal", 7),
    ("openai/whisper-large-v3", "whisper", 1.55),
    ("large-v3", "whisper", 1.55),
    ("facebook/nllb-200-distilled-600M", "text_seq2seq", 0.6),
    ("meta-llama/Llama-3.1-8B", "text_causal", 8),
])
def test_vram_can_use_recognized_hub_model_ids(model: str, family: str, params: float) -> None:
    result = estimate_training_vram(
        base_model=model, target_family=family, quantization_mode="4bit", gradient_checkpointing="standard",
        available_vram_gb=128,
    )
    assert result["known_model_params_b"] == params and result["status"] == "fits"


def test_vram_parameter_override_takes_precedence_over_model_name_inference() -> None:
    settings = {"quantization_mode": "4bit", "gradient_checkpointing": "standard", "available_vram_gb": 128}
    base_model = "Qwen/Qwen2.5-7B-Instruct"
    result = estimate_training_vram(base_model=base_model, known_model_params_b=1.25, **settings)
    assert result["known_model_params_b"] == 1.25 and result["status"] == "fits"
    assert any("supplied parameter count" in assumption for assumption in result["assumptions"])
    for value in (False, 0, -1, float("nan"), float("inf"), "7"):
        result = estimate_training_vram(base_model=base_model, known_model_params_b=value, **settings)
        assert result["known_model_params_b"] is None and result["status"] == "unknown"


@pytest.mark.parametrize("overrides", [
    {"available_vram_gb": 0}, {"available_vram_gb": float("nan")}, {"available_vram_gb": True},
    {"base_model": "unknown-model"}, {"batch_size": 0}, {"max_seq_length": None}, {"lora_r": True},
    {"quantization_mode": None}, {"gradient_checkpointing": None}, {"target_family": "vlm"},
])
def test_vram_cannot_infer_fit_with_missing_inputs(overrides: dict[str, Any]) -> None:
    settings = {"base_model": "Qwen-7B", "quantization_mode": "4bit", "gradient_checkpointing": "standard", "available_vram_gb": 128}
    estimate = estimate_training_vram(**{**settings, **overrides})
    assert estimate["status"] == "unknown" and estimate["warnings"]


def test_vram_accounts_for_batch_rank_context_quantization_and_images() -> None:
    config = ProTrainingConfig(quantization_mode="4bit", gradient_checkpointing="standard")
    settings = {"base_model": "Qwen-7B", "pro_config": config, "available_vram_gb": 128}
    estimate = estimate_training_vram(**settings)
    assert estimate["status"] == "fits"
    for overrides in ({"batch_size": 4}, {"lora_r": 32}, {"max_seq_length": 4096},
                      {"quantization_mode": "none"}, {"gradient_checkpointing": "off"}):
        assert estimate_training_vram(**settings, **overrides)["max_gb"] > estimate["max_gb"]
    small = estimate_training_vram(**settings, target_family="vlm", max_pixels=240_000)
    large = estimate_training_vram(**settings, target_family="vlm", max_pixels=800_000)
    assert estimate["max_gb"] < small["max_gb"] < large["max_gb"]
