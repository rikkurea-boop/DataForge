"""Compile multimodal runner contracts on every host and exercise real CUDA by opt-in."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import wave

import pytest

from dataforge_workbench.studio.bundles import (
    BUNDLE_SCHEMA_VERSION,
    MultimodalBundleManifest,
    MultimodalBundleStore,
    MultimodalSample,
    cleanup_readonly_view,
)
from dataforge_workbench.studio.recipes import (
    RecipeCapabilities,
    verify_output_manifest,
)
from dataforge_workbench.studio.recipes_vlm import TrlVlmSftRecipe
from dataforge_workbench.studio.recipes_whisper import WhisperLoraRecipe

_CASES = [
    pytest.param("vlm", TrlVlmSftRecipe(), "vlm.trl_sft.v1", "HuggingFaceTB/SmolVLM-256M-Instruct", id="vlm"),
    pytest.param("audio_stt", WhisperLoraRecipe(), "audio.whisper_lora.v1", "openai/whisper-tiny", id="whisper"),
]
_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _compile(recipe, bundle, model, revision, **options):
    return recipe.compile(
        bundle=bundle,
        capabilities=RecipeCapabilities(execution_mode="local", allow_network=True, has_cuda=True),
        options={
            "base_model": model, "model_revision": revision, "require_pinned_revision": True,
            "output_name": "cuda-smoke", "epochs": 1, "lora_r": 4, "batch_size": 1,
            **options,
        },
    )


@pytest.mark.parametrize("modality,recipe,recipe_id,model", _CASES)
def test_cuda_recipe_compiles_safe_pinned_loaders_and_reloadable_outputs(modality, recipe, recipe_id, model):
    bundle = MultimodalBundleManifest(
        bundle_id="cuda-contract", schema_version=BUNDLE_SCHEMA_VERSION, modality=modality,
        bundle_digest="sha256:" + "a" * 64, manifest_artifact_id="cuda-contract-manifest",
        shards=(), assets=(), split_counts={"train": 1}, total_asset_bytes=0, created_at="2026-01-01T00:00:00Z",
    )
    plan = _compile(recipe, bundle, model, _REVISION)
    assert plan.recipe_id == recipe_id
    tree = ast.parse(plan.script_text)
    config = next(
        node.value for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "CONFIG" for target in node.targets)
    )
    settings = json.loads(ast.literal_eval(config.args[0]))
    assert settings == plan.options
    assert re.fullmatch(r"[0-9a-f]{40}", plan.model_revision) and plan.model_revision == _REVISION
    assert settings["revision_pinned"] is True and settings["pinning_policy"] == "strict"
    assert settings["trust_remote_code"] is False and settings["use_safetensors"] is True
    assert settings["batch_size"] == settings["epochs"] == 1

    def calls_with(name):
        return [
            node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and node.func.attr == name
        ]

    loads = calls_with("from_pretrained")
    model_loader = "AutoVlmModel" if modality == "vlm" else "WhisperForConditionalGeneration"
    model_load, = [call for call in loads if ast.unparse(call.func.value) == model_loader]
    keywords = {keyword.arg: keyword.value for keyword in model_load.keywords}
    assert ast.literal_eval(keywords["trust_remote_code"]) is False
    assert ast.literal_eval(keywords["use_safetensors"]) is True
    assert any(ast.unparse(call.func.value) in {"AutoProcessor", "WhisperProcessor"} for call in loads)
    assert "adapter_model.safetensors" in plan.expected_outputs.required_files
    assert "preprocessor_config.json" in plan.expected_outputs.optional_files
    assert "tokenizer_config.json" in plan.expected_outputs.optional_files
    assert any(ast.unparse(call.func.value) == "processor" for call in calls_with("save_pretrained"))

    if modality == "vlm":
        assert any(ast.unparse(call.func.value) == "trainer" for call in calls_with("save_model"))
        namespace = {"__name__": "vlm_contract"}
        exec(compile(tree, "<vlm-contract>", "exec"), namespace)  # noqa: S102
        image_budget = settings["max_total_image_bytes"]
        assert 0 < settings["max_pixels"] <= settings["max_image_pixels"]
        assert 0 < settings["max_images_per_sample"] <= settings["max_images_per_batch"]
        assert settings["max_seq_length"] > 0 and image_budget > 0
        with pytest.raises(ValueError, match="max_total_image_bytes"):
            namespace["_check_image_bytes"](image_budget + 1)
    else:
        adapter_save, = [call for call in calls_with("save_pretrained") if ast.unparse(call.func.value) == "model"]
        assert any(kw.arg == "safe_serialization" and ast.literal_eval(kw.value) is True for kw in adapter_save.keywords)
        assert 0 < settings["max_duration_ms"] <= 30_000
        assert any(
            'CONFIG["max_duration_ms"]' in ast.get_source_segment(plan.script_text, node)
            for node in ast.walk(tree) if isinstance(node, ast.Compare)
        )


def _materialize_bundle(tmp_path, modality):
    if modality == "vlm":
        from PIL import Image

        source = tmp_path / "train.png"
        with Image.new("RGB", (64, 64), "blue") as image:
            image.save(source)
        kind, media_type = "image", "image/png"
        user_content = [{"type": "text", "text": "What colour is the square?"}]
        assistant_text = "Blue."
    else:
        source = tmp_path / "train.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x10\x00\xe0\xff" * 4000)
        kind, media_type = "audio", "audio/wav"
        user_content = []
        assistant_text = "Hello."
    with MultimodalBundleStore.for_workspace(tmp_path / "workspace") as store:
        asset = store.register_asset(source, media_type=media_type)
        bundle = store.build_bundle([MultimodalSample(
            sample_id="smoke", split="train", split_group="smoke",
            messages=(
                {"role": "user", "content": [
                    {"type": kind, "rel_path": source.name, "asset_digest": asset.asset_digest}, *user_content,
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
            ),
        )], modality=modality)
        return bundle, store.materialize_readonly_view(bundle.bundle_id, tmp_path / "bundle")


@pytest.mark.skipif(os.environ.get("DATAFORGE_LIVE_CUDA_E2E") != "1", reason="Live CUDA E2E disabled")
@pytest.mark.parametrize("modality,recipe,recipe_id,default_model", _CASES)
def test_live_cuda_recipe_trains_and_reloads_peft_and_processor(tmp_path, modality, recipe, recipe_id, default_model):
    import torch
    from huggingface_hub import HfApi
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    assert torch.cuda.is_available(), "DATAFORGE_LIVE_CUDA_E2E=1 requires a CUDA-enabled torch runtime"
    assert recipe.recipe_id == recipe_id
    family = "VLM" if modality == "vlm" else "WHISPER"
    model = os.environ.get(f"DATAFORGE_LIVE_{family}_MODEL") or default_model
    revision = os.environ.get(f"DATAFORGE_LIVE_{family}_REV") or HfApi().model_info(model, timeout=30).sha
    assert re.fullmatch(r"[0-9a-fA-F]{40}", revision or "")
    extra = {"max_seq_length": 2048} if modality == "vlm" else {"max_duration_ms": 1000, "language": "en"}
    bundle, view = _materialize_bundle(tmp_path, modality)
    try:
        plan = _compile(recipe, bundle, model, revision, readonly_view_dir=view, **extra)
        script = tmp_path / "train.py"
        script.write_text(plan.script_text, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True,
            timeout=900, check=False,
        )
        assert result.returncode == 0, (result.stdout + "\n" + result.stderr)[-16000:]
        assert '"stage":"training_completed"' in result.stdout
    finally:
        cleanup_readonly_view(view)

    adapter = tmp_path / "dataforge_outputs" / "cuda-smoke" / "adapter"
    verified = verify_output_manifest(
        adapter, plan.expected_outputs, expected_bundle_digest=plan.bundle_digest, expected_plan_digest=plan.plan_digest,
    )
    assert verified["verified"] and verified["model_revision"] == revision.lower()
    with safe_open(adapter / "adapter_model.safetensors", framework="pt") as weights:
        keys = weights.keys()
    assert any("lora_" in key for key in keys)

    if modality == "vlm":
        base_type, processor_type = AutoModelForImageTextToText, AutoProcessor
    else:
        base_type, processor_type = WhisperForConditionalGeneration, WhisperProcessor
    base = base_type.from_pretrained(model, revision=plan.model_revision, trust_remote_code=False, use_safetensors=True)
    reloaded = PeftModel.from_pretrained(base, adapter, use_safetensors=True, local_files_only=True)
    processor = processor_type.from_pretrained(adapter, trust_remote_code=False, local_files_only=True)
    assert reloaded.active_adapter == "default"
    assert processor.tokenizer("Hello").input_ids
    assert getattr(processor, "image_processor" if modality == "vlm" else "feature_extractor") is not None


@pytest.mark.skipif(os.environ.get("DATAFORGE_LIVE_CUDA_E2E") != "1", reason="Live CUDA E2E disabled")
@pytest.mark.parametrize("family", ["vlm", "whisper"])
def test_live_local_tiny_safetensors_checkpoint_round_trip(tmp_path, family):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors import safe_open
    from transformers import (
        Idefics3Config,
        Idefics3ForConditionalGeneration,
        WhisperConfig,
        WhisperForConditionalGeneration,
    )

    if family == "whisper":
        model_type = WhisperForConditionalGeneration
        config = WhisperConfig(
            vocab_size=64, pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
            d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=16, max_target_positions=16,
        )
    else:
        model_type = Idefics3ForConditionalGeneration
        config = Idefics3Config(
            pad_token_id=0,
            image_token_id=63,
            text_config={
                "model_type": "llama", "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
                "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
            },
            vision_config={
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                "num_attention_heads": 2, "image_size": 16, "patch_size": 4,
            },
        )
    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    original = model_type(config)
    original.save_pretrained(base_dir, safe_serialization=True)
    with safe_open(base_dir / "model.safetensors", framework="pt") as checkpoint:
        assert checkpoint.keys()
    base = model_type.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    for key, tensor in original.state_dict().items():
        assert torch.equal(tensor, base.state_dict()[key])
    adapted = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj"]))
    adapted.save_pretrained(adapter_dir, safe_serialization=True)
    loaded = PeftModel.from_pretrained(
        model_type.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True),
        adapter_dir, use_safetensors=True, local_files_only=True,
    )
    lora_weights = {key: tensor for key, tensor in adapted.state_dict().items() if "lora_" in key}
    assert lora_weights and all(torch.equal(tensor, loaded.state_dict()[key]) for key, tensor in lora_weights.items())
