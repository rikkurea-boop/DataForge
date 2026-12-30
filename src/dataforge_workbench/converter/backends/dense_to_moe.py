"""Dense-to-MoE Upcycling Backend for DataForge Workbench.

Hỗ trợ 2 chế độ chuyển đổi (upcycling) từ Dense LLM sang Mixture-of-Experts (MoE):
1. ``ffn_split``: Cắt thực sự các tầng FFN (``gate_proj``, ``up_proj``, ``down_proj``)
   thành ``num_experts`` chuyên gia nhỏ hơn (kèm tùy chọn ``num_shared_experts``)
   bằng chiến lược nhóm neuron (``l2_norm``, ``co_activation``, hoặc ``uniform``),
   giúp giảm thực sự số lượng active parameters và tăng tốc inference.
2. ``mergekit_moe``: Sinh cấu hình YAML chuẩn cho ``mergekit-moe`` với
   ``gate_mode`` (``hidden`` | ``cheap_embed`` | ``random``) và thực thi
   ``mergekit-moe`` nếu đã cài đặt trong môi trường.

Tự động tính toán trước ``active_params_ratio``, cảnh báo nếu cấu hình làm tăng
active params, xuất kèm tệp ``healing_recipe.json`` cho DataForge Studio, và hỗ trợ
``dry_run=True`` không cần load trọng số thật.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tương thích với kiến trúc DataForge Workbench (fallback độc lập cho unit test)
# ---------------------------------------------------------------------------
try:
    from dataforge_workbench.converter.base import (
        ConversionRequest,
        ConversionResult,
        ConverterBackend,
        TargetFormat,
    )
except ImportError:  # pragma: no cover - fallback khi chạy standalone / unit test

    class TargetFormat(str, Enum):
        """Định dạng đích hỗ trợ bởi DataForge Converter."""

        GGUF = "gguf"
        AWQ = "awq"
        GPTQ = "gptq"
        FP8 = "fp8"
        DENSE_TO_MOE = "dense_to_moe"

    @dataclass
    class ConversionRequest:
        """Yêu cầu chuyển đổi model chuẩn."""

        source_model: str | Path
        output_dir: str | Path
        target_format: TargetFormat = TargetFormat.DENSE_TO_MOE
        options: dict[str, Any] = field(default_factory=dict)
        dry_run: bool = False

    @dataclass
    class ConversionResult:
        """Kết quả chuyển đổi model chuẩn."""

        success: bool
        target_format: TargetFormat
        output_path: Path | None = None
        metrics: dict[str, Any] = field(default_factory=dict)
        artifacts: dict[str, str] = field(default_factory=dict)
        warnings: list[str] = field(default_factory=list)
        plan: dict[str, Any] = field(default_factory=dict)
        error: str | None = None

    class ConverterBackend:
        """Lớp cơ sở cho các backend chuyển đổi trong DataForge."""

        supported_format: TargetFormat

        def can_handle(self, target_format: TargetFormat) -> bool:
            return target_format == self.supported_format

        def convert(self, request: ConversionRequest) -> ConversionResult:
            raise NotImplementedError


# ---------------------------------------------------------------------------
# Cấu hình & Kiểu dữ liệu cho Dense-to-MoE
# ---------------------------------------------------------------------------
UpcycleMode = Literal["ffn_split", "mergekit_moe"]
SplitStrategy = Literal["l2_norm", "co_activation", "uniform"]
GateMode = Literal["hidden", "cheap_embed", "random"]


@dataclass(frozen=True)
class ModelArchitectureSpec:
    """Thông số kiến trúc Dense model dùng để ước lượng tham số và lập kế hoạch."""

    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    vocab_size: int = 128256
    tie_word_embeddings: bool = False
    model_type: str = "llama"
    hidden_act: str = "silu"

    @classmethod
    def from_config_dict(cls, cfg: dict[str, Any]) -> ModelArchitectureSpec:
        num_heads = int(cfg.get("num_attention_heads", 32))
        return cls(
            hidden_size=int(cfg.get("hidden_size", 4096)),
            intermediate_size=int(cfg.get("intermediate_size", 14336)),
            num_hidden_layers=int(cfg.get("num_hidden_layers", 32)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(cfg.get("num_key_value_heads", num_heads)),
            vocab_size=int(cfg.get("vocab_size", 128256)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            model_type=str(cfg.get("model_type", "llama")),
            hidden_act=str(cfg.get("hidden_act", "silu")),
        )


@dataclass
class DenseToMoEConfig:
    """Cấu hình chi tiết cho quá trình upcycling Dense -> MoE."""

    mode: UpcycleMode = "ffn_split"
    num_experts: int = 8
    top_k: int = 2
    num_shared_experts: int = 1
    split_strategy: SplitStrategy = "l2_norm"
    expert_intermediate_size: int | None = None
    shared_expert_intermediate_size: int | None = None
    router_init_std: float = 0.02
    # Tham số riêng cho chế độ mergekit_moe
    gate_mode: GateMode = "hidden"
    dtype: str = "bfloat16"
    expert_models: list[dict[str, Any]] = field(default_factory=list)
    positive_prompts_default: list[str] = field(
        default_factory=lambda: [
            "Explain step-by-step reasoning and problem solving.",
            "Write clean, efficient, and well-structured code.",
        ]
    )
    # Tham số healing recipe
    healing_aux_loss_coef: float = 0.02
    healing_z_loss_coef: float = 0.001
    healing_lora_rank: int = 16
    healing_lora_alpha: int = 32
    healing_router_lr: float = 2e-4
    healing_lora_lr: float = 5e-5
    healing_steps: int = 1500
    # Tùy chọn chạy thử / ghi đè thông số kiến trúc khi dry_run
    arch_override: dict[str, Any] | None = None

    def validate(self) -> None:
        if self.mode not in ("ffn_split", "mergekit_moe"):
            raise ValueError(f"Chế độ upcycling không hợp lệ: {self.mode!r}")
        if self.num_experts < 2:
            raise ValueError("num_experts phải >= 2.")
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(
                f"top_k ({self.top_k}) phải nằm trong đoạn [1, {self.num_experts}]."
            )
        if self.num_shared_experts < 0:
            raise ValueError("num_shared_experts phải >= 0.")
        if self.split_strategy not in ("l2_norm", "co_activation", "uniform"):
            raise ValueError(f"split_strategy không hợp lệ: {self.split_strategy!r}")
        if self.gate_mode not in ("hidden", "cheap_embed", "random"):
            raise ValueError(f"gate_mode không hợp lệ: {self.gate_mode!r}")

    @classmethod
    def from_options(cls, options: dict[str, Any]) -> DenseToMoEConfig:
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in options.items() if k in valid_fields}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg


@dataclass(frozen=True)
class ActiveParamsReport:
    """Báo cáo phân tích tham số Dense vs MoE."""

    dense_total_params: int
    moe_total_params: int
    moe_active_params: int
    active_params_ratio: float
    total_params_ratio: float
    estimated_ffn_flops_ratio: float
    expert_intermediate_size: int
    shared_expert_intermediate_size: int
    reduces_active_params: bool
    warning_message: str | None = None


# ---------------------------------------------------------------------------
# Backend chính: DenseToMoEBackend
# ---------------------------------------------------------------------------
class DenseToMoEBackend(ConverterBackend):
    """ConverterBackend xử lý TargetFormat.DENSE_TO_MOE."""

    supported_format: TargetFormat = TargetFormat.DENSE_TO_MOE

    def can_handle(self, target_format: TargetFormat) -> bool:
        return target_format == self.supported_format

    def convert(self, request: ConversionRequest) -> ConversionResult:
        """Thực thi upcycling Dense -> MoE hoặc lập kế hoạch khi ``dry_run=True``."""
        if not self.can_handle(request.target_format):
            return ConversionResult(
                success=False,
                target_format=request.target_format,
                error=(
                    f"DenseToMoEBackend chỉ hỗ trợ {TargetFormat.DENSE_TO_MOE.value}, "
                    f"nhận được {request.target_format.value}."
                ),
            )

        try:
            cfg = DenseToMoEConfig.from_options(request.options)
        except Exception as exc:
            return ConversionResult(
                success=False,
                target_format=request.target_format,
                error=f"Lỗi cấu hình DenseToMoE: {exc}",
            )

        source_path = Path(request.source_model)
        output_dir = Path(request.output_dir)

        arch = self._load_architecture_spec(source_path, cfg.arch_override)
        params_report = self.estimate_active_params(arch, cfg)

        warnings: list[str] = []
        if params_report.warning_message:
            warnings.append(params_report.warning_message)
            logger.warning(params_report.warning_message)

        healing_recipe = self.build_healing_recipe(
            source_model=str(source_path),
            output_dir=str(output_dir),
            arch=arch,
            cfg=cfg,
            params_report=params_report,
        )

        mergekit_yaml: str | None = None
        if cfg.mode == "mergekit_moe":
            mergekit_yaml = self.build_mergekit_yaml(
                source_model=str(source_path),
                cfg=cfg,
            )

        plan: dict[str, Any] = {
            "mode": cfg.mode,
            "source_model": str(source_path),
            "output_dir": str(output_dir),
            "architecture": asdict(arch),
            "moe_config": {
                "num_experts": cfg.num_experts,
                "top_k": cfg.top_k,
                "num_shared_experts": cfg.num_shared_experts if cfg.mode == "ffn_split" else 0,
                "split_strategy": cfg.split_strategy if cfg.mode == "ffn_split" else None,
                "gate_mode": cfg.gate_mode if cfg.mode == "mergekit_moe" else None,
                "expert_intermediate_size": params_report.expert_intermediate_size,
                "shared_expert_intermediate_size": params_report.shared_expert_intermediate_size,
            },
            "active_params_report": asdict(params_report),
            "healing_recipe": healing_recipe,
        }
        if mergekit_yaml is not None:
            plan["mergekit_yaml"] = mergekit_yaml

        metrics: dict[str, Any] = {
            "active_params_ratio": round(params_report.active_params_ratio, 6),
            "total_params_ratio": round(params_report.total_params_ratio, 6),
            "estimated_ffn_flops_ratio": round(params_report.estimated_ffn_flops_ratio, 6),
            "dense_total_params": params_report.dense_total_params,
            "moe_total_params": params_report.moe_total_params,
            "moe_active_params": params_report.moe_active_params,
            "reduces_active_params": params_report.reduces_active_params,
            "dry_run": request.dry_run,
        }

        if request.dry_run:
            return ConversionResult(
                success=True,
                target_format=request.target_format,
                output_path=output_dir,
                metrics=metrics,
                artifacts={},
                warnings=warnings,
                plan=plan,
            )

        # Thực thi thật: tạo thư mục đích và xuất healing_recipe.json
        output_dir.mkdir(parents=True, exist_ok=True)
        recipe_path = output_dir / "healing_recipe.json"
        recipe_path.write_text(
            json.dumps(healing_recipe, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        artifacts: dict[str, str] = {"healing_recipe": str(recipe_path)}

        try:
            if cfg.mode == "ffn_split":
                split_artifacts = self._execute_ffn_split(
                    source_path=source_path,
                    output_dir=output_dir,
                    arch=arch,
                    cfg=cfg,
                    params_report=params_report,
                )
                artifacts.update(split_artifacts)
            else:
                assert mergekit_yaml is not None
                mk_artifacts, mk_warnings = self._execute_mergekit_moe(
                    output_dir=output_dir,
                    mergekit_yaml=mergekit_yaml,
                )
                artifacts.update(mk_artifacts)
                warnings.extend(mk_warnings)
        except Exception as exc:
            logger.exception("Dense-to-MoE conversion failed.")
            return ConversionResult(
                success=False,
                target_format=request.target_format,
                output_path=output_dir,
                metrics=metrics,
                artifacts=artifacts,
                warnings=warnings,
                plan=plan,
                error=str(exc),
            )

        return ConversionResult(
            success=True,
            target_format=request.target_format,
            output_path=output_dir,
            metrics=metrics,
            artifacts=artifacts,
            warnings=warnings,
            plan=plan,
        )

    # -----------------------------------------------------------------------
    # 1. Phân tích kiến trúc & Tính toán active_params_ratio
    # -----------------------------------------------------------------------
    @staticmethod
    def _load_architecture_spec(
        source_path: Path,
        arch_override: dict[str, Any] | None = None,
    ) -> ModelArchitectureSpec:
        if arch_override:
            return ModelArchitectureSpec.from_config_dict(arch_override)

        config_file = source_path / "config.json"
        if config_file.is_file():
            data = json.loads(config_file.read_text(encoding="utf-8"))
            return ModelArchitectureSpec.from_config_dict(data)

        return ModelArchitectureSpec()

    @staticmethod
    def resolve_expert_sizes(
        intermediate_size: int,
        cfg: DenseToMoEConfig,
    ) -> tuple[int, int]:
        """Xác định ``(expert_intermediate_size, shared_expert_intermediate_size)``.

        Với ``ffn_split``, tổng số neuron ``intermediate_size`` được chia cho
        ``num_experts + num_shared_experts`` nếu người dùng không chỉ định thủ công.
        Với ``mergekit_moe``, mỗi expert giữ nguyên toàn bộ ``intermediate_size``.
        """
        if cfg.mode == "mergekit_moe":
            return intermediate_size, 0

        total_slots = cfg.num_experts + cfg.num_shared_experts
        default_unit = max(1, intermediate_size // total_slots)

        expert_size = (
            cfg.expert_intermediate_size
            if cfg.expert_intermediate_size is not None
            else default_unit
        )
        if cfg.num_shared_experts > 0:
            shared_size = (
                cfg.shared_expert_intermediate_size
                if cfg.shared_expert_intermediate_size is not None
                else default_unit * cfg.num_shared_experts
            )
        else:
            shared_size = 0

        return expert_size, shared_size

    @classmethod
    def estimate_active_params(
        cls,
        arch: ModelArchitectureSpec,
        cfg: DenseToMoEConfig,
    ) -> ActiveParamsReport:
        """Tính toán trước số lượng tham số tổng, tham số active và tỷ lệ ``active_params_ratio``."""
        h = arch.hidden_size
        inter = arch.intermediate_size
        layers = arch.num_hidden_layers
        head_dim = h // max(1, arch.num_attention_heads)
        kv_dim = arch.num_key_value_heads * head_dim

        # Embedding + LM Head
        embed_params = arch.vocab_size * h
        lm_head_params = 0 if arch.tie_word_embeddings else arch.vocab_size * h

        # Attention per layer (Q, K, V, O) + 2 RMSNorms
        attn_params_per_layer = (h * h) + (h * kv_dim) + (h * kv_dim) + (h * h)
        norm_params_per_layer = 2 * h

        # SwiGLU FFN: gate_proj, up_proj, down_proj -> 3 * h * intermediate_size
        dense_ffn_per_layer = 3 * h * inter
        dense_total = (
            embed_params
            + lm_head_params
            + layers * (attn_params_per_layer + dense_ffn_per_layer + norm_params_per_layer)
            + h  # final norm
        )

        expert_size, shared_size = cls.resolve_expert_sizes(inter, cfg)
        router_params_per_layer = h * cfg.num_experts

        # Tổng tham số MoE
        moe_ffn_total_per_layer = (
            3 * h * (cfg.num_experts * expert_size + shared_size)
            + router_params_per_layer
        )
        moe_total = (
            embed_params
            + lm_head_params
            + layers * (attn_params_per_layer + moe_ffn_total_per_layer + norm_params_per_layer)
            + h
        )

        # Tham số active trên mỗi token
        active_ffn_neurons = (cfg.top_k * expert_size) + shared_size
        moe_ffn_active_per_layer = 3 * h * active_ffn_neurons + router_params_per_layer
        moe_active = (
            embed_params
            + lm_head_params
            + layers * (attn_params_per_layer + moe_ffn_active_per_layer + norm_params_per_layer)
            + h
        )

        active_ratio = moe_active / dense_total
        total_ratio = moe_total / dense_total
        ffn_flops_ratio = active_ffn_neurons / max(1, inter)
        reduces_active = active_ratio < 1.0

        warning_msg: str | None = None
        if not reduces_active:
            pct_increase = (active_ratio - 1.0) * 100.0
            if cfg.mode == "mergekit_moe":
                warning_msg = (
                    f"[CẢNH BÁO HIỆU NĂNG] Chế độ mergekit_moe với top_k={cfg.top_k} "
                    f"nhân bản toàn bộ FFN nên làm TĂNG active params thêm +{pct_increase:.2f}% "
                    f"(active_params_ratio={active_ratio:.4f} >= 1.0), KHÔNG tăng tốc inference. "
                    f"Hãy chuyển sang mode='ffn_split' hoặc giảm top_k=1 nếu mục tiêu là tăng tốc."
                )
            else:
                warning_msg = (
                    f"[CẢNH BÁO HIỆU NĂNG] Cấu hình ffn_split hiện tại "
                    f"(top_k={cfg.top_k}, expert_size={expert_size}, shared_size={shared_size}) "
                    f"làm TĂNG active params thêm +{pct_increase:.2f}% "
                    f"(active_params_ratio={active_ratio:.4f} >= 1.0) thay vì giảm tốc. "
                    f"Hãy giảm top_k, giảm expert_intermediate_size hoặc giảm num_shared_experts."
                )

        return ActiveParamsReport(
            dense_total_params=dense_total,
            moe_total_params=moe_total,
            moe_active_params=moe_active,
            active_params_ratio=active_ratio,
            total_params_ratio=total_ratio,
            estimated_ffn_flops_ratio=ffn_flops_ratio,
            expert_intermediate_size=expert_size,
            shared_expert_intermediate_size=shared_size,
            reduces_active_params=reduces_active,
            warning_message=warning_msg,
        )

    # -----------------------------------------------------------------------
    # 2. Chế độ 1: FFN Split thực sự (Neuron Grouping + Weight Slicing)
    # -----------------------------------------------------------------------
    def _execute_ffn_split(
        self,
        source_path: Path,
        output_dir: Path,
        arch: ModelArchitectureSpec,
        cfg: DenseToMoEConfig,
        params_report: ActiveParamsReport,
    ) -> dict[str, str]:
        """Load trọng số Dense, cắt FFN thành MoE experts và lưu ra ``output_dir``."""
        torch = importlib.import_module("torch")
        from safetensors.torch import load_file, save_file

        if not source_path.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục model nguồn: {source_path}")

        safetensor_files = sorted(source_path.glob("*.safetensors"))
        if not safetensor_files:
            raise FileNotFoundError(
                f"Không tìm thấy tệp .safetensors nào trong {source_path}"
            )

        # Load toàn bộ state_dict từ các shard safetensors
        state_dict: dict[str, torch.Tensor] = {}
        for sf_path in safetensor_files:
            state_dict.update(load_file(str(sf_path), device="cpu"))

        new_state_dict: dict[str, torch.Tensor] = {}
        processed_keys: set[str] = set()

        expert_size = params_report.expert_intermediate_size
        shared_size = params_report.shared_expert_intermediate_size

        for layer_idx in range(arch.num_hidden_layers):
            prefix = f"model.layers.{layer_idx}.mlp"
            gate_key = f"{prefix}.gate_proj.weight"
            up_key = f"{prefix}.up_proj.weight"
            down_key = f"{prefix}.down_proj.weight"

            if gate_key not in state_dict or up_key not in state_dict or down_key not in state_dict:
                continue

            processed_keys.update({gate_key, up_key, down_key})
            gate_w = state_dict[gate_key]  # [I, H]
            up_w = state_dict[up_key]      # [I, H]
            down_w = state_dict[down_key]  # [H, I]

            shared_idx, expert_indices = self._partition_neurons(
                gate_w=gate_w,
                up_w=up_w,
                down_w=down_w,
                num_experts=cfg.num_experts,
                expert_size=expert_size,
                shared_size=shared_size,
                strategy=cfg.split_strategy,
            )

            # 1) Shared expert (nếu có)
            if shared_idx is not None and len(shared_idx) > 0:
                idx_t = torch.tensor(shared_idx, dtype=torch.long)
                new_state_dict[f"{prefix}.shared_expert.gate_proj.weight"] = gate_w[idx_t].contiguous()
                new_state_dict[f"{prefix}.shared_expert.up_proj.weight"] = up_w[idx_t].contiguous()
                new_state_dict[f"{prefix}.shared_expert.down_proj.weight"] = down_w[:, idx_t].contiguous()
                # Shared expert gate (khởi tạo nhẹ quanh 0 -> sigmoid ~ 0.5)
                new_state_dict[f"{prefix}.shared_expert_gate.weight"] = torch.zeros(
                    (1, gate_w.shape[1]), dtype=gate_w.dtype
                )

            # 2) Routed experts & khởi tạo Router dựa trên vector đặc trưng của từng expert
            router_rows: list[torch.Tensor] = []
            for e_idx, neuron_ids in enumerate(expert_indices):
                idx_t = torch.tensor(neuron_ids, dtype=torch.long)
                e_gate = gate_w[idx_t].contiguous()
                e_up = up_w[idx_t].contiguous()
                e_down = down_w[:, idx_t].contiguous()

                new_state_dict[f"{prefix}.experts.{e_idx}.gate_proj.weight"] = e_gate
                new_state_dict[f"{prefix}.experts.{e_idx}.up_proj.weight"] = e_up
                new_state_dict[f"{prefix}.experts.{e_idx}.down_proj.weight"] = e_down

                # Khởi tạo hàng router theo hướng trung bình chuẩn hóa của gate_proj expert
                mean_dir = e_gate.float().mean(dim=0)
                norm = mean_dir.norm(p=2).clamp_min(1e-6)
                router_rows.append((mean_dir / norm) * cfg.router_init_std)

            router_w = torch.stack(router_rows, dim=0).to(dtype=gate_w.dtype).contiguous()
            new_state_dict[f"{prefix}.gate.weight"] = router_w

        # Copy toàn bộ các tensor không thuộc FFN (embeddings, attention, norms, lm_head)
        for key, tensor in state_dict.items():
            if key not in processed_keys:
                new_state_dict[key] = tensor

        # Lưu trọng số MoE
        weights_path = output_dir / "model.safetensors"
        save_file(new_state_dict, str(weights_path))

        # Cập nhật và lưu config.json theo chuẩn Qwen2MoE / Mixtral-compatible
        src_config_path = source_path / "config.json"
        if src_config_path.is_file():
            moe_cfg = json.loads(src_config_path.read_text(encoding="utf-8"))
        else:
            moe_cfg = asdict(arch)

        moe_cfg.update(
            {
                "architectures": ["Qwen2MoeForCausalLM"],
                "model_type": "qwen2_moe",
                "num_experts": cfg.num_experts,
                "num_local_experts": cfg.num_experts,
                "num_experts_per_tok": cfg.top_k,
                "moe_intermediate_size": expert_size,
                "shared_expert_intermediate_size": shared_size,
                "router_aux_loss_coef": cfg.healing_aux_loss_coef,
                "norm_topk_prob": True,
                "dataforge_upcycling": {
                    "mode": "ffn_split",
                    "split_strategy": cfg.split_strategy,
                    "active_params_ratio": round(params_report.active_params_ratio, 6),
                },
            }
        )
        out_config_path = output_dir / "config.json"
        out_config_path.write_text(
            json.dumps(moe_cfg, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # Copy tokenizer files nếu tồn tại
        for tok_name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.model",
            "generation_config.json",
        ):
            src_tok = source_path / tok_name
            if src_tok.is_file():
                shutil.copy2(src_tok, output_dir / tok_name)

        return {
            "weights": str(weights_path),
            "config": str(out_config_path),
        }

    @staticmethod
    def _partition_neurons(
        gate_w: Any,
        up_w: Any,
        down_w: Any,
        num_experts: int,
        expert_size: int,
        shared_size: int,
        strategy: SplitStrategy,
    ) -> tuple[list[int] | None, list[list[int]]]:
        """Phân chia chỉ số neuron FFN cho shared expert và các routed experts.

        - ``l2_norm``: Tính L2-norm tổng hợp của từng neuron trên (gate, up, down).
          Các neuron có L2-norm cao nhất được đưa vào ``shared_expert`` (vì mang
          thông tin nền tảng chung), phần còn lại chia đều kiểu snake/round-robin
          vào ``num_experts`` để cân bằng năng lực giữa các expert.
        - ``co_activation``: Nhóm các neuron có hướng vector ``gate_proj`` tương đồng
          (cosine similarity / greedy clustering theo centroid) vào cùng một expert
          để tăng tính chuyên biệt hóa; neuron có norm lớn nhất vào ``shared_expert``.
        - ``uniform``: Cắt tuần tự đều theo chiều ``intermediate_size``.
        """
        torch = importlib.import_module("torch")

        total_neurons = int(gate_w.shape[0])
        needed = shared_size + num_experts * expert_size
        if needed > total_neurons:
            raise ValueError(
                f"Tổng số neuron yêu cầu ({needed}) vượt quá intermediate_size ({total_neurons})."
            )

        if strategy == "uniform":
            cursor = 0
            shared_idx: list[int] | None = None
            if shared_size > 0:
                shared_idx = list(range(cursor, cursor + shared_size))
                cursor += shared_size
            experts = [
                list(range(cursor + e * expert_size, cursor + (e + 1) * expert_size))
                for e in range(num_experts)
            ]
            return shared_idx, experts

        # Tính L2-norm tổng hợp cho mỗi neuron: ||gate_i||_2 + ||up_i||_2 + ||down_i||_2
        with torch.no_grad():
            g_norm = gate_w.float().norm(p=2, dim=1)
            u_norm = up_w.float().norm(p=2, dim=1)
            d_norm = down_w.float().norm(p=2, dim=0)
            importance = g_norm + u_norm + d_norm
            sorted_all = torch.argsort(importance, descending=True).tolist()

        shared_idx = sorted_all[:shared_size] if shared_size > 0 else None
        remaining = sorted_all[shared_size : shared_size + num_experts * expert_size]

        if strategy == "l2_norm":
            # Phân phối kiểu round-robin (snake) để các expert có phân bố norm cân bằng
            experts = [[] for _ in range(num_experts)]
            for rank, neuron_id in enumerate(remaining):
                block = rank // num_experts
                slot = rank % num_experts
                if block % 2 == 1:
                    slot = (num_experts - 1) - slot
                experts[slot].append(neuron_id)
            return shared_idx, experts

        # strategy == "co_activation": gom nhóm theo cosine similarity của vector gate_proj
        with torch.no_grad():
            rem_t = torch.tensor(remaining, dtype=torch.long)
            vecs = gate_w[rem_t].float()
            vecs = vecs / vecs.norm(p=2, dim=1, keepdim=True).clamp_min(1e-6)

            # Chọn num_experts seed phân tán đều trong danh sách remaining
            step = max(1, len(remaining) // num_experts)
            seed_positions = [min(i * step, len(remaining) - 1) for i in range(num_experts)]
            centroids = vecs[seed_positions]  # [E, H]

            # Ma trận cosine similarity [N_rem, E]
            sim_matrix = torch.matmul(vecs, centroids.T)

            experts = [[] for _ in range(num_experts)]
            # Gán từng neuron vào expert có độ tương đồng cao nhất còn chỗ trống
            best_scores, _ = sim_matrix.max(dim=1)
            assign_order = torch.argsort(best_scores, descending=True).tolist()
            for pos in assign_order:
                prefs = torch.argsort(sim_matrix[pos], descending=True).tolist()
                for e_idx in prefs:
                    if len(experts[e_idx]) < expert_size:
                        experts[e_idx].append(remaining[pos])
                        break

        return shared_idx, experts

    # -----------------------------------------------------------------------
    # 3. Chế độ 2: MergeKit-MoE (Sinh YAML + Gọi CLI nếu có)
    # -----------------------------------------------------------------------
    @staticmethod
    def build_mergekit_yaml(source_model: str, cfg: DenseToMoEConfig) -> str:
        """Sinh nội dung YAML chuẩn cho ``mergekit-moe``."""
        lines: list[str] = [
            f"base_model: {source_model}",
            f"gate_mode: {cfg.gate_mode}",
            f"dtype: {cfg.dtype}",
            f"experts_per_token: {cfg.top_k}",
            "experts:",
        ]

        if cfg.expert_models:
            experts_spec = cfg.expert_models
        else:
            experts_spec = [
                {
                    "source_model": source_model,
                    "positive_prompts": cfg.positive_prompts_default,
                }
                for _ in range(cfg.num_experts)
            ]

        for idx, exp in enumerate(experts_spec):
            exp_model = exp.get("source_model", source_model)
            lines.append(f"  - source_model: {exp_model}")
            pos_prompts = exp.get("positive_prompts")
            if pos_prompts:
                lines.append("    positive_prompts:")
                for prompt in pos_prompts:
                    escaped = str(prompt).replace('"', '\\"')
                    lines.append(f'      - "{escaped}"')
            neg_prompts = exp.get("negative_prompts")
            if neg_prompts:
                lines.append("    negative_prompts:")
                for prompt in neg_prompts:
                    escaped = str(prompt).replace('"', '\\"')
                    lines.append(f'      - "{escaped}"')
            elif cfg.gate_mode == "random" and not pos_prompts:
                lines.append(f"    # Expert #{idx} sử dụng random gate initialization")

        return "\n".join(lines) + "\n"

    @staticmethod
    def _execute_mergekit_moe(
        output_dir: Path,
        mergekit_yaml: str,
    ) -> tuple[dict[str, str], list[str]]:
        """Ghi file ``mergekit_moe_config.yaml`` và gọi ``mergekit-moe`` nếu đã cài."""
        yaml_path = output_dir / "mergekit_moe_config.yaml"
        yaml_path.write_text(mergekit_yaml, encoding="utf-8")

        artifacts = {"mergekit_yaml": str(yaml_path)}
        warnings: list[str] = []

        mergekit_bin = shutil.which("mergekit-moe")
        if mergekit_bin is None:
            msg = (
                "Không tìm thấy lệnh 'mergekit-moe' trong PATH. "
                f"Đã xuất sẵn file cấu hình tại {yaml_path}. "
                "Cài đặt bằng `pip install mergekit` rồi chạy: "
                f"`mergekit-moe {yaml_path} {output_dir}`."
            )
            warnings.append(msg)
            logger.warning(msg)
            return artifacts, warnings

        cmd = [mergekit_bin, str(yaml_path), str(output_dir), "--copy-tokenizer"]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"mergekit-moe thất bại (exit code {proc.returncode}): {proc.stderr.strip()}"
            )

        artifacts["mergekit_output_dir"] = str(output_dir)
        return artifacts, warnings

    # -----------------------------------------------------------------------
    # 4. Xuất Healing Recipe JSON cho DataForge Studio
    # -----------------------------------------------------------------------
    @staticmethod
    def build_healing_recipe(
        source_model: str,
        output_dir: str,
        arch: ModelArchitectureSpec,
        cfg: DenseToMoEConfig,
        params_report: ActiveParamsReport,
    ) -> dict[str, Any]:
        """Tạo ``healing_recipe.json`` gợi ý LoRA + Router healing fine-tune."""
        warmup_steps = max(50, int(math.ceil(cfg.healing_steps * 0.08)))
        return {
            "schema_version": "dataforge.studio.recipe.v1",
            "recipe_type": "moe_upcycling_healing",
            "model": {
                "base_dense_model": source_model,
                "upcycled_moe_path": output_dir,
                "upcycle_mode": cfg.mode,
                "num_experts": cfg.num_experts,
                "top_k": cfg.top_k,
                "num_shared_experts": cfg.num_shared_experts if cfg.mode == "ffn_split" else 0,
                "active_params_ratio": round(params_report.active_params_ratio, 6),
            },
            "training": {
                "method": "lora_plus_router_unfreeze",
                "max_steps": cfg.healing_steps,
                "warmup_steps": warmup_steps,
                "lr_scheduler_type": "cosine",
                "precision": "bf16",
                "gradient_checkpointing": True,
                "optimizer": "adamw_torch_fused",
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
            },
            "lora": {
                "r": cfg.healing_lora_rank,
                "lora_alpha": cfg.healing_lora_alpha,
                "lora_dropout": 0.05,
                "learning_rate": cfg.healing_lora_lr,
                "target_modules": [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
                "modules_to_save": [
                    "gate",
                    "shared_expert_gate",
                ],
            },
            "router_healing": {
                "unfreeze_router": True,
                "router_learning_rate": cfg.healing_router_lr,
                "auxiliary_load_balancing_loss": {
                    "enabled": True,
                    "coef": cfg.healing_aux_loss_coef,
                    "description": (
                        "Switch/Mixtral load-balancing loss ngăn ngừa hiện tượng "
                        "expert collapse sau khi cắt FFN."
                    ),
                },
                "router_z_loss": {
                    "enabled": True,
                    "coef": cfg.healing_z_loss_coef,
                    "description": (
                        "Z-loss ổn định biên độ logit của router, tránh tràn số "
                        "ở chế độ bf16/fp16."
                    ),
                },
            },
            "recommended_data": {
                "mix": [
                    {"domain": "general_instruction", "weight": 0.5},
                    {"domain": "code_and_reasoning", "weight": 0.3},
                    {"domain": "long_context_replay", "weight": 0.2},
                ],
                "recommended_tokens": max(20_000_000, arch.num_hidden_layers * 1_000_000),
            },
        }