"""Unit tests for the pure-stdlib Compression Recipe Learner & Cloning engine."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from dataforge_workbench.converter.recipe_learner import (
    BUILTIN_RECIPES,
    GGML_TYPE_NAMES,
    CompressionRecipe,
    LayerQuantRule,
    adapt_recipe_for_target,
    default_recipe_store_dir,
    learn_recipe_from_path,
    list_recipes,
    load_recipe,
    save_recipe,
)

# ---------------------------------------------------------------------------
# Binary fixture builders (pure stdlib)
# ---------------------------------------------------------------------------


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf(
    path: Path,
    *,
    version: int = 3,
    metadata: list[tuple[str, int, bytes]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int]],
) -> Path:
    """Write a minimal valid GGUF v2/v3 header + metadata + tensor table."""
    meta = metadata or []
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensors), len(meta))
    for key, vtype, encoded_val in meta:
        buf += _pack_gguf_str(key)
        buf += struct.pack("<I", vtype)
        buf += encoded_val

    offset = 0
    for name, dims, ggml_type_id in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type_id, offset)
        offset += 64

    path.write_bytes(bytes(buf))
    return path


def _build_synthetic_safetensors(path: Path, header: dict[str, object]) -> Path:
    """Write a minimal valid .safetensors file with JSON header."""
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * 16)
    return path


# ---------------------------------------------------------------------------
# Built-in SOTA recipes & serialization
# ---------------------------------------------------------------------------


def test_builtin_recipes_present_and_valid() -> None:
    expected_ids = {
        "unsloth_dynamic_q4",
        "sota_iq4_xs_imatrix",
        "mlx_mixed_high_quality",
        "mlx_q6_near_lossless",
    }
    assert expected_ids.issubset(BUILTIN_RECIPES.keys())

    unsloth = BUILTIN_RECIPES["unsloth_dynamic_q4"]
    assert unsloth.target_format == "gguf"
    assert unsloth.base_quantization == "Q4_K_M"
    assert unsloth.use_imatrix is True
    assert unsloth.builtin is True

    adapted_gguf = adapt_recipe_for_target(unsloth, target_num_layers=24)
    assert adapted_gguf["target_format"] == "gguf"
    assert adapted_gguf["quantization"] == "Q4_K_M"
    assert adapted_gguf["use_imatrix"] is True
    assert adapted_gguf["recipe_id"] == "unsloth_dynamic_q4"
    rules = adapted_gguf["tensor_type_rules"]
    assert r"token_embd\.weight=q6_k" in rules
    assert r"output\.weight=q6_k" in rules
    assert r"attn_v\.weight=q6_k" in rules
    assert r"ffn_down\.weight=q5_k" in rules
    assert r"ffn_gate_inp\.weight=f32" in rules
    assert r"blk\.(0|1)\.=q6_k" in rules
    assert r"blk\.(22|23)\.=q6_k" in rules

    iq4 = BUILTIN_RECIPES["sota_iq4_xs_imatrix"]
    assert iq4.base_quantization == "IQ4_XS"
    assert iq4.use_imatrix is True
    iq4_adapted = adapt_recipe_for_target(iq4, target_num_layers=32)
    assert r"token_embd\.weight=q6_k" in iq4_adapted["tensor_type_rules"]
    assert r"ffn_gate_inp\.weight=f32" in iq4_adapted["tensor_type_rules"]

    mlx_mixed = BUILTIN_RECIPES["mlx_mixed_high_quality"]
    assert mlx_mixed.target_format == "mlx"
    assert mlx_mixed.base_quantization == "4-bit"
    assert mlx_mixed.group_size == 64
    mlx_adapted = adapt_recipe_for_target(mlx_mixed, target_num_layers=24)
    assert mlx_adapted["mlx_layer_bits"] == {
        "embed_tokens": 6,
        "lm_head": 8,
        "v_proj": 6,
        "o_proj": 6,
    }
    assert mlx_adapted["mlx_edge_layer_indices"] == [0, 1, 22, 23]
    assert mlx_adapted["mlx_edge_bits"] == 6

    mlx_q6 = BUILTIN_RECIPES["mlx_q6_near_lossless"]
    assert mlx_q6.base_quantization == "6-bit"
    assert mlx_q6.group_size == 64
    mlx_q6_adapted = adapt_recipe_for_target(mlx_q6, target_num_layers=16)
    assert mlx_q6_adapted["mlx_layer_bits"] == {"lm_head": 8}


def test_dataclass_roundtrip_serialization() -> None:
    orig = BUILTIN_RECIPES["unsloth_dynamic_q4"]
    as_dict = orig.to_dict()
    restored = CompressionRecipe.from_dict(as_dict)
    assert restored == orig

    rule = LayerQuantRule(
        pattern=r"attn_v\.weight",
        role="attn_v",
        quant_type="q6_k",
        bits=6,
        group_size=None,
        depth_range=(0.0, 0.25),
    )
    assert LayerQuantRule.from_dict(rule.to_dict()) == rule


# ---------------------------------------------------------------------------
# Binary GGUF v2/v3 learner & cross-depth adaptation
# ---------------------------------------------------------------------------


def test_learn_recipe_from_synthetic_gguf_v3_and_adapt_4_to_24_layers(tmp_path: Path) -> None:
    # GGML type IDs: 0=F32, 12=Q4_K, 14=Q6_K
    assert GGML_TYPE_NAMES[0] == "F32"
    assert GGML_TYPE_NAMES[12] == "Q4_K"
    assert GGML_TYPE_NAMES[14] == "Q6_K"

    tensors: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (4096, 1024), 14),  # Q6_K
        ("output.weight", (4096, 1024), 14),      # Q6_K
        ("output_norm.weight", (1024,), 0),       # F32 norm (ignored for base)
    ]
    for i in range(4):
        tensors.extend([
            (f"blk.{i}.attn_norm.weight", (1024,), 0),
            (f"blk.{i}.attn_q.weight", (1024, 1024), 12),      # Q4_K
            (f"blk.{i}.attn_k.weight", (1024, 256), 12),       # Q4_K
            (f"blk.{i}.attn_v.weight", (1024, 256), 14 if i == 0 else 12),  # Q6_K on blk.0
            (f"blk.{i}.attn_output.weight", (1024, 1024), 12), # Q4_K
            (f"blk.{i}.ffn_gate.weight", (1024, 2048), 12),    # Q4_K
            (f"blk.{i}.ffn_up.weight", (1024, 2048), 12),      # Q4_K
            (f"blk.{i}.ffn_down.weight", (2048, 1024), 12),    # Q4_K
        ])
    tensors.append(("blk.0.ffn_gate_inp.weight", (1024, 8), 0))  # F32 router

    meta = [
        ("general.architecture", 8, _pack_gguf_str("qwen2")),
        ("general.name", 8, _pack_gguf_str("Donor-4L-Mixed")),
        ("qwen2.block_count", 4, struct.pack("<I", 4)),
        # Include an array metadata KV to verify array skipping works cleanly
        ("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, 3) + struct.pack("<fff", 0.1, 0.2, 0.3)),
    ]
    gguf_file = _build_synthetic_gguf(tmp_path / "donor_q4.gguf", version=3, metadata=meta, tensors=tensors)

    recipe = learn_recipe_from_path(gguf_file, recipe_id="donor_4l_mixed")
    assert recipe.id == "donor_4l_mixed"
    assert recipe.name == "Donor-4L-Mixed"
    assert recipe.target_format == "gguf"
    assert recipe.source_kind == "gguf"
    assert recipe.base_quantization == "Q4_K_M"
    assert recipe.source_num_layers == 4
    assert recipe.metadata["architecture"] == "qwen2"

    by_pattern = {(r.pattern, r.depth_range): r for r in recipe.rules}
    assert (r"token_embd\.weight", None) in by_pattern
    assert by_pattern[(r"token_embd\.weight", None)].quant_type == "q6_k"
    assert (r"output\.weight", None) in by_pattern
    assert by_pattern[(r"output\.weight", None)].quant_type == "q6_k"
    assert (r"ffn_gate_inp\.weight", None) in by_pattern
    assert by_pattern[(r"ffn_gate_inp\.weight", None)].quant_type == "f32"
    assert by_pattern[(r"ffn_gate_inp\.weight", None)].role == "router"
    assert (r"attn_v\.weight", (0.0, 0.25)) in by_pattern
    assert by_pattern[(r"attn_v\.weight", (0.0, 0.25))].quant_type == "q6_k"

    # Adapt 4-layer donor recipe to 24-layer target
    adapted = adapt_recipe_for_target(recipe, target_num_layers=24, target_architecture="llama")
    assert adapted["quantization"] == "Q4_K_M"
    assert adapted["recipe_id"] == "donor_4l_mixed"
    tt_rules = adapted["tensor_type_rules"]
    assert r"token_embd\.weight=q6_k" in tt_rules
    assert r"output\.weight=q6_k" in tt_rules
    assert r"ffn_gate_inp\.weight=f32" in tt_rules
    # depth_range=(0.0, 0.25) on 24 layers -> layers 0..5
    assert r"blk\.(0|1|2|3|4|5)\.attn_v\.weight=q6_k" in tt_rules


def test_learn_recipe_from_gguf_dir_with_whole_edge_layers(tmp_path: Path) -> None:
    tensors: list[tuple[str, tuple[int, ...], int]] = []
    for i in range(4):
        # First and last layers completely Q6_K, middle layers IQ4_XS (23)
        qtype = 14 if i in (0, 3) else 23
        tensors.extend([
            (f"blk.{i}.attn_q.weight", (512, 512), qtype),
            (f"blk.{i}.attn_v.weight", (512, 512), qtype),
            (f"blk.{i}.ffn_down.weight", (1024, 512), qtype),
        ])
    # Add extra IQ4_XS tensors in middle layers so IQ4_XS is dominant
    for i in (1, 2):
        tensors.append((f"blk.{i}.ffn_up.weight", (512, 1024), 23))

    _build_synthetic_gguf(tmp_path / "model-00001.gguf", version=2, tensors=tensors)
    recipe = learn_recipe_from_path(tmp_path)
    assert recipe.base_quantization == "IQ4_XS"
    assert recipe.use_imatrix is True
    assert recipe.source_num_layers == 4
    edge_rules = [r for r in recipe.rules if r.role == "edge_layer"]
    assert len(edge_rules) == 2
    assert {r.depth_range for r in edge_rules} == {(0.0, 0.25), (0.75, 1.0)}


def test_gguf_invalid_magic_raises_value_error(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="Not a valid GGUF"):
        learn_recipe_from_path(bad)


def test_learn_recipe_from_gguf_uses_general_file_type(tmp_path: Path) -> None:
    tensors = [
        ("token_embd.weight", (4096, 1024), 14),  # Q6_K
        ("blk.0.attn_q.weight", (1024, 1024), 12),  # Q4_K
        ("blk.0.ffn_down.weight", (2048, 1024), 12),  # Q4_K
    ]
    meta = [
        ("general.architecture", 8, _pack_gguf_str("llama")),
        ("general.file_type", 4, struct.pack("<I", 14)),  # Q4_K_S
        ("llama.block_count", 4, struct.pack("<I", 1)),
    ]
    gguf_file = _build_synthetic_gguf(tmp_path / "donor_q4ks.gguf", version=3, metadata=meta, tensors=tensors)
    recipe = learn_recipe_from_path(gguf_file)
    assert recipe.base_quantization == "Q4_K_S"
    # Dominant Q4_K tensors should not be emitted as overrides; only Q6_K token_embd should be
    assert len(recipe.rules) == 1
    assert recipe.rules[0].pattern == r"token_embd\.weight"
    assert recipe.rules[0].quant_type == "q6_k"


def test_gguf_malformed_array_length_raises_value_error(tmp_path: Path) -> None:
    # Claim an array of 50_000_000 float32s in a tiny file
    meta = [
        ("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, 50_000_000)),
    ]
    gguf_file = _build_synthetic_gguf(tmp_path / "malformed_array.gguf", version=3, metadata=meta, tensors=[])
    with pytest.raises(ValueError, match="Malformed GGUF array length"):
        learn_recipe_from_path(gguf_file)


# ---------------------------------------------------------------------------
# MLX / HF quantized directory learner
# ---------------------------------------------------------------------------


def test_learn_recipe_from_mlx_directory_and_adapt(tmp_path: Path) -> None:
    mlx_dir = tmp_path / "my_mlx_model"
    mlx_dir.mkdir()
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "num_hidden_layers": 8,
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "model.embed_tokens": {"bits": 6, "group_size": 64},
            "model.layers.0.self_attn.v_proj": {"bits": 6, "group_size": 64},
            "model.layers.7.self_attn.v_proj": {"bits": 6, "group_size": 64},
        },
    }
    (mlx_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    # Safetensors header where lm_head is unquantized F16 (no .scales) while layer 0 q_proj is quantized
    _build_synthetic_safetensors(
        mlx_dir / "model.safetensors",
        {
            "lm_head.weight": {"dtype": "F16", "shape": [1024, 512], "data_offsets": [0, 8]},
            "model.layers.0.self_attn.q_proj.weight": {"dtype": "U32", "shape": [512, 64], "data_offsets": [8, 12]},
            "model.layers.0.self_attn.q_proj.scales": {"dtype": "F16", "shape": [512, 8], "data_offsets": [12, 16]},
        },
    )

    recipe = learn_recipe_from_path(mlx_dir, recipe_id="mlx_donor_8l")
    assert recipe.id == "mlx_donor_8l"
    assert recipe.target_format == "mlx"
    assert recipe.source_kind == "mlx_dir"
    assert recipe.base_quantization == "4-bit"
    assert recipe.group_size == 64
    assert recipe.source_num_layers == 8

    adapted = adapt_recipe_for_target(recipe, target_num_layers=16)
    assert adapted["target_format"] == "mlx"
    assert adapted["quantization"] == "4-bit"
    assert adapted["group_size"] == 64
    assert adapted["mlx_layer_bits"]["embed_tokens"] == 6
    assert adapted["mlx_layer_bits"]["lm_head"] == 16
    # Edge depth ranges (0.0, 0.125) and (0.875, 1.0) on 16 layers -> [0, 1, 14, 15]
    assert adapted["mlx_edge_layer_indices"] == [0, 1, 14, 15]
    assert adapted["mlx_edge_bits"] == 6


def test_learn_recipe_from_hf_quant_dir(tmp_path: Path) -> None:
    hf_dir = tmp_path / "awq_model"
    hf_dir.mkdir()
    config = {
        "model_type": "llama",
        "num_hidden_layers": 32,
        "quantization_config": {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
            "modules_to_not_convert": ["lm_head"],
        },
    }
    (hf_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    recipe = learn_recipe_from_path(hf_dir)
    assert recipe.target_format == "awq"
    assert recipe.source_kind == "hf_quant_dir"
    assert recipe.base_quantization == "4-bit"
    assert recipe.group_size == 128
    assert any(r.pattern == "lm_head" and r.quant_type == "bf16" for r in recipe.rules)


# ---------------------------------------------------------------------------
# README / Model Card fallback
# ---------------------------------------------------------------------------


def test_learn_recipe_from_readme_tensor_type_flags(tmp_path: Path) -> None:
    card_dir = tmp_path / "LookAtMyQuant-Spec"
    card_dir.mkdir()
    readme = card_dir / "README.md"
    readme.write_text(
        "# Dynamic Quant Spec\n\n"
        "Quantized with imatrix and Q4_K_M base:\n\n"
        "```bash\n"
        "llama-quantize --imatrix imatrix.dat \\\n"
        "  --tensor-type token_embd\\.weight=q6_k \\\n"
        "  --tensor-type output\\.weight=q6_k \\\n"
        "  -ot attn_v\\.weight=q6_k \\\n"
        "  --tensor-type ffn_gate_inp\\.weight=f32 \\\n"
        "  model-f16.gguf model-q4.gguf Q4_K_M\n"
        "```\n",
        encoding="utf-8",
    )

    recipe = learn_recipe_from_path(card_dir)
    assert recipe.source_kind == "readme_spec"
    assert recipe.target_format == "gguf"
    assert recipe.base_quantization == "Q4_K_M"
    assert recipe.use_imatrix is True
    rules_map = {r.pattern: (r.role, r.quant_type) for r in recipe.rules}
    assert rules_map[r"token_embd\.weight"] == ("embedding", "q6_k")
    assert rules_map[r"output\.weight"] == ("lm_head", "q6_k")
    assert rules_map[r"attn_v\.weight"] == ("attn_v", "q6_k")
    assert rules_map[r"ffn_gate_inp\.weight"] == ("router", "f32")

    # Also works when passing the .md file directly
    direct = learn_recipe_from_path(readme, recipe_id="card_direct")
    assert direct.id == "card_direct"
    assert len(direct.rules) == 4


def test_learn_recipe_from_readme_json_block(tmp_path: Path) -> None:
    md = tmp_path / "card.md"
    md.write_text(
        "# MLX Card\n```json\n"
        '{"quantization": {"bits": 4, "group_size": 64, "lm_head": {"bits": 8}}}\n'
        "```\n",
        encoding="utf-8",
    )
    recipe = learn_recipe_from_path(md)
    assert recipe.source_kind == "readme_spec"
    assert recipe.target_format == "mlx"
    assert recipe.base_quantization == "4-bit"
    assert recipe.group_size == 64
    assert any(r.pattern == "lm_head" and r.bits == 8 for r in recipe.rules)


# ---------------------------------------------------------------------------
# Persistence & security
# ---------------------------------------------------------------------------


def test_persistence_save_load_list_and_path_traversal_rejection(tmp_path: Path) -> None:
    assert default_recipe_store_dir().parts[-2:] == (".dataforge", "converter_recipes")

    store = tmp_path / "recipes"
    custom = CompressionRecipe(
        id="learned_custom_q4",
        name="Custom Q4",
        target_format="gguf",
        base_quantization="Q4_K_M",
        use_imatrix=True,
        source_kind="gguf",
        source_num_layers=12,
        rules=[LayerQuantRule(pattern=r"output\.weight", role="lm_head", quant_type="q8_0", bits=8)],
    )

    saved_path = save_recipe(custom, store_dir=store)
    assert saved_path == (store / "learned_custom_q4.json").resolve()
    assert saved_path.is_file()

    loaded = load_recipe("learned_custom_q4", store_dir=store)
    assert loaded == custom

    # Built-ins are always returned by load_recipe and list_recipes
    builtin = load_recipe("unsloth_dynamic_q4", store_dir=store)
    assert builtin.builtin is True

    all_recipes = list_recipes(store_dir=store)
    ids = [r.id for r in all_recipes]
    assert ids == sorted(ids)
    assert "learned_custom_q4" in ids
    assert "unsloth_dynamic_q4" in ids
    assert "mlx_mixed_high_quality" in ids

    with pytest.raises(KeyError):
        load_recipe("nonexistent_recipe_id", store_dir=store)

    # Path traversal must be rejected on both save and load
    for bad_id in ("../escape", "sub/dir", "a\\b", "..", ".hidden", "bad\x00id"):
        bad_recipe = CompressionRecipe(
            id=bad_id,
            name="Bad",
            target_format="gguf",
            base_quantization="Q4_K_M",
        )
        with pytest.raises(ValueError):
            save_recipe(bad_recipe, store_dir=store)
        with pytest.raises(ValueError):
            load_recipe(bad_id, store_dir=store)


def test_learn_recipe_error_cases(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        learn_recipe_from_path(tmp_path / "does_not_exist.gguf")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        learn_recipe_from_path(empty_dir)

    unknown_file = tmp_path / "weights.bin"
    unknown_file.write_bytes(b"1234")
    with pytest.raises(ValueError):
        learn_recipe_from_path(unknown_file)
