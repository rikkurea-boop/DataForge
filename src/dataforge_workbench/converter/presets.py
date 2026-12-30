"""Built-in 1-click conversion presets (Phase 1 Popular + Phase 2 Advanced)."""

from __future__ import annotations

from .models import ConversionPreset, TargetFormat

CONVERSION_PRESETS: tuple[ConversionPreset, ...] = (
    # Phase 1 — Popular & Easiest First
    ConversionPreset(
        id="gguf_q4_k_m",
        label="GGUF Q4_K_M",
        target_format=TargetFormat.GGUF,
        tier="phase1_popular",
        quantization="Q4_K_M",
        options={"quant_type": "Q4_K_M"},
        supports_imatrix=True,
        default_lossy=True,
    ),
    ConversionPreset(
        id="gguf_dynamic_q4",
        label="GGUF Dynamic Mixed-Precision",
        target_format=TargetFormat.GGUF,
        tier="phase1_popular",
        quantization="Q4_K_M",
        options={"quant_type": "Q4_K_M", "recipe_id": "unsloth_dynamic_q4"},
        supports_imatrix=True,
        default_lossy=True,
    ),
    ConversionPreset(
        id="gguf_q5_k_m",
        label="GGUF Q5_K_M",
        target_format=TargetFormat.GGUF,
        tier="phase1_popular",
        quantization="Q5_K_M",
        options={"quant_type": "Q5_K_M"},
        supports_imatrix=True,
        default_lossy=True,
    ),
    ConversionPreset(
        id="gguf_q8_0",
        label="GGUF Q8_0",
        target_format=TargetFormat.GGUF,
        tier="phase1_popular",
        quantization="Q8_0",
        options={"quant_type": "Q8_0"},
        supports_imatrix=False,
        default_lossy=True,
    ),
    ConversionPreset(
        id="mlx_4bit",
        label="MLX 4-bit",
        target_format=TargetFormat.MLX,
        tier="phase1_popular",
        quantization="4-bit",
        options={"precision": "4-bit", "q_group_size": 64},
        supports_group_size=True,
        default_lossy=True,
    ),
    ConversionPreset(
        id="mlx_mixed_hq",
        label="MLX Mixed-Bit High Quality",
        target_format=TargetFormat.MLX,
        tier="phase1_popular",
        quantization="4-bit",
        options={"precision": "4-bit", "recipe_id": "mlx_mixed_high_quality", "q_group_size": 64},
        supports_group_size=True,
        default_lossy=True,
    ),
    ConversionPreset(
        id="mlx_6bit",
        label="MLX 6-bit Near-Lossless",
        target_format=TargetFormat.MLX,
        tier="phase1_popular",
        quantization="6-bit",
        options={"precision": "6-bit", "recipe_id": "mlx_q6_near_lossless", "q_group_size": 64},
        supports_group_size=True,
        default_lossy=True,
    ),
    ConversionPreset(
        id="mlx_8bit",
        label="MLX 8-bit",
        target_format=TargetFormat.MLX,
        tier="phase1_popular",
        quantization="8-bit",
        options={"precision": "8-bit", "q_group_size": 64},
        supports_group_size=True,
        default_lossy=True,
    ),
    ConversionPreset(
        id="lora_merge_bf16",
        label="Merge LoRA (BF16)",
        target_format=TargetFormat.HF_SAFETENSORS,
        tier="phase1_popular",
        quantization="bf16",
        options={"dtype": "bf16"},
        requires_lora=True,
        default_lossy=False,
    ),
    ConversionPreset(
        id="gpu_int8",
        label="INT8 (GPU/CPU)",
        target_format=TargetFormat.GPU_INT8,
        tier="phase1_popular",
        quantization="int8",
        options={"engine": "auto"},
        default_lossy=True,
    ),
    ConversionPreset(
        id="gpu_nf4_4bit",
        label="NF4 4-bit (GPU)",
        target_format=TargetFormat.GPU_NF4,
        tier="phase1_popular",
        quantization="nf4",
        options={"engine": "auto"},
        default_lossy=True,
    ),
    # Phase 2 — Advanced
    ConversionPreset(
        id="gguf_iq4_xs_imatrix",
        label="GGUF IQ4_XS + imatrix",
        target_format=TargetFormat.GGUF,
        tier="phase2_advanced",
        quantization="IQ4_XS",
        options={"quant_type": "IQ4_XS", "recipe_id": "sota_iq4_xs_imatrix"},
        supports_imatrix=True,
        default_lossy=True,
    ),
    ConversionPreset(
        id="gpu_fp8",
        label="FP8 (Ada/Hopper)",
        target_format=TargetFormat.GPU_FP8,
        tier="phase2_advanced",
        quantization="fp8",
        options={"engine": "torchao"},
        default_lossy=True,
    ),
    ConversionPreset(
        id="dense_to_moe_8x",
        label="Dense → MoE (8x Top-2)",
        target_format=TargetFormat.DENSE_TO_MOE,
        tier="phase2_advanced",
        quantization="moe_ffn_split",
        options={
            "mode": "ffn_split",
            "num_experts": 8,
            "top_k": 2,
            "num_shared_experts": 1,
            "split_strategy": "l2_norm",
        },
        supports_moe=True,
        default_lossy=True,
    ),
)

_PRESETS_BY_ID: dict[str, ConversionPreset] = {p.id: p for p in CONVERSION_PRESETS}


def list_presets(include_advanced: bool = True) -> list[ConversionPreset]:
    if include_advanced:
        return list(CONVERSION_PRESETS)
    return [p for p in CONVERSION_PRESETS if p.tier == "phase1_popular"]


def get_preset(preset_id: str) -> ConversionPreset:
    preset = _PRESETS_BY_ID.get(preset_id)
    if preset is None:
        valid = ", ".join(sorted(_PRESETS_BY_ID))
        raise KeyError(f"Unknown conversion preset '{preset_id}'. Valid presets: {valid}")
    return preset
