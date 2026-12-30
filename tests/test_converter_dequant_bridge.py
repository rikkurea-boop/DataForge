"""Unit tests for standalone DequantizeBridge & Auto Up-bit Double-Quantization Guard."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from dataforge_workbench.converter.dequant_bridge import (
    DequantBridgePlan,
    RequantRisk,
    build_dequant_bridge_plan,
    estimate_source_bits,
    recommend_safe_quant,
)
from dataforge_workbench.converter.models import ModelFormat, ModelInspection, TargetFormat

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src/dataforge_workbench/converter/dequant_bridge.py"


def _make_inspection(
    path: str,
    fmt: ModelFormat,
    *,
    dtype: str = "unknown",
    metadata: dict | None = None,
) -> ModelInspection:
    return ModelInspection(
        path=Path(path),
        format=fmt,
        size_bytes=4 * 1024**3,
        dtype=dtype,
        metadata=dict(metadata or {}),
    )


def test_estimate_source_bits_matrix() -> None:
    assert estimate_source_bits(_make_inspection("m/model-Q8_0.gguf", ModelFormat.GGUF)) == 8.0
    assert estimate_source_bits(_make_inspection("m/model-Q6_K.gguf", ModelFormat.GGUF)) == 6.5
    assert estimate_source_bits(_make_inspection("m/model-Q5_K_M.gguf", ModelFormat.GGUF)) == 5.7
    assert estimate_source_bits(_make_inspection("m/model-Q4_K_M.gguf", ModelFormat.GGUF)) == 4.5
    assert estimate_source_bits(_make_inspection("m/model-IQ3_XXS.gguf", ModelFormat.GGUF)) == 3.3
    assert estimate_source_bits(_make_inspection("m/model", ModelFormat.HF_SAFETENSORS, dtype="BF16")) == 16.0
    assert estimate_source_bits(_make_inspection("m/model", ModelFormat.HF_SAFETENSORS, dtype="F32")) == 32.0
    assert estimate_source_bits(_make_inspection("m/model", ModelFormat.GPU_FP8)) == 8.0
    assert estimate_source_bits(_make_inspection("m/model", ModelFormat.GPU_NF4)) == 4.0
    assert estimate_source_bits(
        _make_inspection(
            "m/model",
            ModelFormat.MLX,
            dtype="float16",
            metadata={"quantization": {"bits": 4, "group_size": 64}},
        )
    ) == 4.0
    # Model size marker like "8b" must NOT be mistaken for 8-bit quantization.
    assert estimate_source_bits(_make_inspection("m/llama-3-8b-instruct", ModelFormat.HF_SAFETENSORS)) is None


def test_gguf_q8_to_gguf_q4_is_direct_passthrough_low_risk() -> None:
    inspection = _make_inspection("models/llama-Q8_0.gguf", ModelFormat.GGUF)
    plan = build_dequant_bridge_plan(
        inspection,
        target_format=TargetFormat.GGUF,
        requested_quant="Q4_K_M",
        output_path="out/llama-Q4_K_M.gguf",
    )

    assert isinstance(plan, DequantBridgePlan)
    assert plan.source_bits == 8.0
    assert plan.risk == RequantRisk.LOW
    assert plan.needs_bridge is False
    assert plan.auto_upbit_applied is False
    assert plan.blocked is False
    assert plan.recommended_quant == "Q4_K_M"
    assert len(plan.steps) == 1
    assert plan.steps[0]["step"] == "direct_llama_quantize"
    assert plan.steps[0]["argv"][0] == "llama-quantize"


def test_fp8_hf_and_mlx_8bit_require_bridge_and_keep_requested_quant() -> None:
    fp8_inspection = _make_inspection(
        "models/qwen-fp8",
        ModelFormat.HF_SAFETENSORS,
        dtype="FP8",
        metadata={"quantization_config": {"quant_method": "fp8"}},
    )
    fp8_plan = build_dequant_bridge_plan(
        fp8_inspection,
        target_format=TargetFormat.MLX,
        requested_quant="4-bit",
        output_path="out/qwen-mlx-4bit",
    )
    assert fp8_plan.risk == RequantRisk.LOW
    assert fp8_plan.needs_bridge is True
    assert fp8_plan.auto_upbit_applied is False
    assert fp8_plan.blocked is False
    assert fp8_plan.recommended_quant == "4-bit"
    assert [s["step"] for s in fp8_plan.steps] == ["dequantize_to_bridge", "convert_from_bridge"]

    mlx8_inspection = _make_inspection(
        "models/gemma-mlx-8bit",
        ModelFormat.MLX,
        metadata={"quantization": {"bits": 8, "group_size": 64}},
    )
    mlx8_plan = build_dequant_bridge_plan(
        mlx8_inspection,
        target_format=TargetFormat.GGUF,
        requested_quant="Q4_K_M",
        output_path="out/gemma-Q4_K_M.gguf",
    )
    assert mlx8_plan.risk == RequantRisk.LOW
    assert mlx8_plan.needs_bridge is True
    assert mlx8_plan.blocked is False
    assert mlx8_plan.recommended_quant == "Q4_K_M"


def test_4bit_awq_and_gguf_q4_to_mlx_4bit_auto_upbit_upgrades_to_6bit() -> None:
    awq = _make_inspection(
        "models/qwen-awq",
        ModelFormat.HF_SAFETENSORS,
        dtype="float16",
        metadata={"quantization_config": {"quant_method": "awq", "bits": 4}},
    )
    awq_plan = build_dequant_bridge_plan(
        awq,
        target_format=TargetFormat.MLX,
        requested_quant="4-bit",
        output_path="out/qwen-mlx",
        auto_upbit=True,
    )
    assert awq_plan.source_bits == 4.0
    assert awq_plan.risk == RequantRisk.HIGH_DOUBLE_QUANT
    assert awq_plan.auto_upbit_applied is True
    assert awq_plan.recommended_quant == "6-bit"
    assert awq_plan.needs_bridge is True
    assert awq_plan.blocked is False

    gguf4 = _make_inspection("models/mistral-Q4_K_M.gguf", ModelFormat.GGUF)
    gguf4_plan = build_dequant_bridge_plan(
        gguf4,
        target_format=TargetFormat.MLX,
        requested_quant="4-bit",
        output_path="out/mistral-mlx",
        auto_upbit=True,
    )
    assert gguf4_plan.risk == RequantRisk.HIGH_DOUBLE_QUANT
    assert gguf4_plan.auto_upbit_applied is True
    assert gguf4_plan.recommended_quant == "6-bit"
    assert gguf4_plan.blocked is False


def test_4bit_awq_to_mlx_4bit_blocked_without_auto_upbit_or_allow_lossy() -> None:
    awq = _make_inspection(
        "models/qwen-awq",
        ModelFormat.HF_SAFETENSORS,
        metadata={"quantization_config": {"quant_method": "awq", "bits": 4}},
    )
    plan = build_dequant_bridge_plan(
        awq,
        target_format=TargetFormat.MLX,
        requested_quant="4-bit",
        output_path="out/qwen-mlx",
        auto_upbit=False,
        allow_lossy=False,
    )
    assert plan.risk == RequantRisk.HIGH_DOUBLE_QUANT
    assert plan.auto_upbit_applied is False
    assert plan.recommended_quant == "4-bit"
    assert plan.blocked is True
    assert "auto_upbit=True" in plan.reason
    assert "allow_lossy=True" in plan.reason


def test_4bit_awq_to_mlx_4bit_unblocked_with_allow_lossy_warning() -> None:
    awq = _make_inspection(
        "models/qwen-awq",
        ModelFormat.HF_SAFETENSORS,
        metadata={"quantization_config": {"quant_method": "awq", "bits": 4}},
    )
    plan = build_dequant_bridge_plan(
        awq,
        target_format=TargetFormat.MLX,
        requested_quant="4-bit",
        output_path="out/qwen-mlx",
        auto_upbit=False,
        allow_lossy=True,
    )
    assert plan.risk == RequantRisk.HIGH_DOUBLE_QUANT
    assert plan.auto_upbit_applied is False
    assert plan.recommended_quant == "4-bit"
    assert plan.blocked is False
    assert "warning" in plan.reason.lower()
    assert plan.to_dict()["risk"] == "HIGH_DOUBLE_QUANT"


def test_recommend_safe_quant_upbit_targets() -> None:
    rec_gguf, applied, risk, _ = recommend_safe_quant(4.0, "gguf", "Q4_K_M", auto_upbit=True)
    assert (rec_gguf, applied, risk) == ("Q6_K", True, RequantRisk.HIGH_DOUBLE_QUANT)

    rec_hf, applied_hf, risk_hf, _ = recommend_safe_quant(4.0, "hf_safetensors", "awq", auto_upbit=True)
    assert (rec_hf, applied_hf, risk_hf) == ("bf16", True, RequantRisk.HIGH_DOUBLE_QUANT)

    rec_coreml, applied_cm, risk_cm, _ = recommend_safe_quant(4.0, "coreml", "4-bit", auto_upbit=True)
    assert (rec_coreml, applied_cm, risk_cm) == ("fp16", True, RequantRisk.HIGH_DOUBLE_QUANT)

    rec_bf16, applied_bf16, risk_bf16, _ = recommend_safe_quant(16.0, "gguf", "Q4_K_M", auto_upbit=True)
    assert (rec_bf16, applied_bf16, risk_bf16) == ("Q4_K_M", False, RequantRisk.NONE)


def test_flag_injection_paths_and_tokens_rejected() -> None:
    clean = _make_inspection("models/llama-Q8_0.gguf", ModelFormat.GGUF)
    with pytest.raises(ValueError, match="flag-like"):
        build_dequant_bridge_plan(
            clean,
            target_format=TargetFormat.GGUF,
            requested_quant="Q4_K_M",
            output_path="--evil-output",
        )

    bad_src = _make_inspection("-bad-input.gguf", ModelFormat.GGUF)
    with pytest.raises(ValueError, match="flag-like"):
        build_dequant_bridge_plan(
            bad_src,
            target_format=TargetFormat.GGUF,
            requested_quant="Q4_K_M",
            output_path="out/ok.gguf",
        )

    with pytest.raises(ValueError, match="flag-like"):
        build_dequant_bridge_plan(
            clean,
            target_format=TargetFormat.GGUF,
            requested_quant="Q4_K_M",
            output_path="out/ok.gguf",
            intermediate_dir="--tmp",
        )

    with pytest.raises(ValueError, match="flag-like"):
        recommend_safe_quant(8.0, "gguf", "-Q4_K_M")


def test_dequant_bridge_uses_only_stdlib_and_local_models() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in stdlib, f"Non-stdlib import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                continue
            assert node.module is not None
            root = node.module.split(".")[0]
            assert root in stdlib, f"Non-stdlib import: {node.module}"
