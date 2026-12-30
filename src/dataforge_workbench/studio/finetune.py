"""Unsloth LoRA fine-tune script and 1-click Colab notebook generator.

Strictly uses Apache-2.0 unsloth core + standard HF/PyTorch dependencies on remote
Colab runtimes. Never embeds or invokes AGPL unsloth-studio packages.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dataforge_workbench.security.paths import (
    external_relative_path,
    open_artifact_file,
)
from dataforge_workbench.security.supply_chain import validate_hf_revision
from dataforge_workbench.state.repository import canonical_json

from .finetune_export import (
    _GGUF_QUANT_METHODS,
    _render_seq2seq_adapter_compare_script,
    default_local_run_hint,
    render_adapter_compare_script,
    render_model_export_script,
    safe_export_slug,
    write_adapter_compare_notebook,
    write_model_export_notebook,
)
from .finetune_mlx import (
    _validate_mlx_text_overrides,
    mlx_objective_support,
    render_mlx_adapter_compare_script,
    render_mlx_export_script,
    render_mlx_training_script,
)
from .finetune_templates import (
    _LOCAL_CAUSAL_PACKAGES,
    _LOCAL_SEQ2SEQ_PACKAGES,
    _SEQ2SEQ_MODEL_MARKERS,
    _SEQ2SEQ_PACKAGES,
    _UNSLOTH_PACKAGES,
    _packages_with_text_quantization,
    _render_colab_runtime_prelude,
    _render_dataset_integrity_helper,
    _render_extract_adapter_helper,
    _render_layer_and_dtype_helpers,
    _render_lisa_callback_helper,
    _render_preference_loader,
    _render_seq2seq_helpers,
    _render_text_pro_helpers,
    _render_train_telemetry_callback,
    _render_training_resume_helper,
    build_ipynb_notebook,
    is_seq2seq_translation_model,
)
from .models import (
    DEFAULT_COLAB_FALLBACK_ORDER,
    StudioError,
    atomic_write_text,
    normalize_colab_fallback_order,
    require_text,
    validate_checkpoint_path,
)
from .training_config import (
    ProTrainingConfig,
    _canonical_setting,
    parse_pro_training_config,
    validate_pro_config_for_target,
)

__all__ = [
    "_GGUF_QUANT_METHODS",
    "_LOCAL_CAUSAL_PACKAGES",
    "_LOCAL_SEQ2SEQ_PACKAGES",
    "_SEQ2SEQ_MODEL_MARKERS",
    "_SEQ2SEQ_PACKAGES",
    "_UNSLOTH_PACKAGES",
    "FinetuneJobConfig",
    "_render_colab_runtime_prelude",
    "_render_extract_adapter_helper",
    "_render_layer_and_dtype_helpers",
    "_render_lisa_callback_helper",
    "_render_seq2seq_adapter_compare_script",
    "_render_seq2seq_helpers",
    "_render_seq2seq_training_script",
    "_render_train_telemetry_callback",
    "build_ipynb_notebook",
    "default_local_run_hint",
    "is_seq2seq_translation_model",
    "normalize_text_training_settings",
    "render_adapter_compare_script",
    "render_mlx_adapter_compare_script",
    "render_mlx_export_script",
    "render_mlx_training_script",
    "render_model_export_script",
    "render_unsloth_training_script",
    "safe_export_slug",
    "write_adapter_compare_notebook",
    "write_model_export_notebook",
    "write_unsloth_notebook",
]


@dataclass(frozen=True)
class FinetuneJobConfig:
    """Bounded configuration for an Unsloth LoRA or Seq2Seq translation job (Colab or local)."""

    base_model: str
    sft_jsonl_path: str
    output_name: str
    epochs: int = 1
    lora_r: int = 16
    lora_alpha: int = 16
    learning_rate: float = 2e-4
    max_seq_length: int = 2048
    batch_size: int = 2
    runtime_spec: str = "gpu_t4"
    vaccine_vector_path: str | None = None
    src_lang: str = "jpn_Jpan"
    tgt_lang: str = "vie_Latn"
    lisa_layers: int = 0
    model_revision: str = ""
    training_objective: Literal["sft", "dpo", "orpo"] = "sft"
    beta: float = 0.1
    preference_source: Literal["pairs", "dataset"] = "pairs"
    pair_trait_filter: str | None = None
    resume_from_checkpoint: str | None = None
    colab_gpu_fallback_order: tuple[str, ...] = DEFAULT_COLAB_FALLBACK_ORDER
    pro_config: ProTrainingConfig | Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        require_text(self.base_model, "base_model", max_chars=256)
        require_text(self.sft_jsonl_path, "sft_jsonl_path", max_chars=2048)
        require_text(self.output_name, "output_name", max_chars=128)
        try:
            if external_relative_path(self.output_name).parts != (self.output_name,):
                raise ValueError("Expected a single filename component")
        except ValueError:
            raise StudioError("DF618", "output_name must be a safe single filename") from None
        require_text(self.src_lang, "src_lang", max_chars=64)
        require_text(self.tgt_lang, "tgt_lang", max_chars=64)
        if self.model_revision.strip():
            validate_hf_revision(self.model_revision, required=True)
        for field in (
            "epochs", "lora_r", "lora_alpha", "learning_rate", "max_seq_length",
            "batch_size", "lisa_layers", "beta",
        ):
            value = getattr(self, field)
            if isinstance(value, float) and not math.isfinite(value):
                raise StudioError("DF618", f"{field} must be finite")
        if self.epochs < 1 or self.epochs > 20:
            raise StudioError("DF618", "epochs must be between 1 and 20")
        if self.lora_r not in {4, 8, 16, 32, 64, 128}:
            raise StudioError("DF618", "lora_r must be one of 4, 8, 16, 32, 64, 128")
        if not 1e-6 <= self.learning_rate <= 1e-2:
            raise StudioError("DF618", "learning_rate out of safe range (1e-6..1e-2)")
        if isinstance(self.lisa_layers, bool) or self.lisa_layers < 0 or self.lisa_layers > 64:
            raise StudioError("DF618", "lisa_layers must be between 0 and 64")
        if self.training_objective not in ("sft", "dpo", "orpo"):
            raise StudioError("DF618", "training_objective must be sft, dpo, or orpo")
        if isinstance(self.beta, bool) or not isinstance(self.beta, (int, float)) or not 0.01 <= self.beta <= 5.0:
            raise StudioError("DF618", "beta must be a finite number between 0.01 and 5.0")
        if self.preference_source not in ("pairs", "dataset"):
            raise StudioError("DF618", "preference_source must be pairs or dataset")
        trait = self.pair_trait_filter
        if isinstance(trait, str):
            trait = trait.strip() or None
        if trait is not None:
            trait = require_text(trait, "pair_trait_filter", max_chars=128)
        object.__setattr__(self, "pair_trait_filter", trait)
        if self.resume_from_checkpoint is not None:
            validate_checkpoint_path(self.resume_from_checkpoint)
        if not isinstance(self.colab_gpu_fallback_order, tuple):
            raise StudioError("DF618", "colab_gpu_fallback_order must be a tuple")
        object.__setattr__(
            self, "colab_gpu_fallback_order",
            normalize_colab_fallback_order(self.colab_gpu_fallback_order),
        )
        if self.pro_config is not None:
            object.__setattr__(self, "pro_config", parse_pro_training_config(self.pro_config))


def _training_objective_payload(config: FinetuneJobConfig) -> dict[str, object]:
    return {
        "training_objective": config.training_objective,
        "beta": float(config.beta),
        "preference_source": config.preference_source,
        "pair_trait_filter": config.pair_trait_filter,
        "resume_from_checkpoint": config.resume_from_checkpoint,
        "colab_gpu_fallback_order": list(config.colab_gpu_fallback_order),
    }


def normalize_text_training_settings(
    config: FinetuneJobConfig,
    *,
    execution_mode: str = "colab_api",
    target_family: Literal["text_causal", "text_seq2seq", "text_mlx"] | None = None,
    dataset_path: str | None = None,
    unsloth_active: bool | None = None,
    dataset_source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a runner's JSON payload, including a content digest for Pro jobs.

    dataset_path is the name seen by the runner. dataset_source_path identifies
    the original file when the job config already contains the staged name.
    """
    if target_family is None:
        if execution_mode == "local_mlx":
            target_family = "text_mlx"
        elif is_seq2seq_translation_model(config.base_model):
            target_family = "text_seq2seq"
        else:
            target_family = "text_causal"
    is_seq2seq = target_family == "text_seq2seq"
    is_mlx = target_family == "text_mlx"
    payload: dict[str, Any] = {
        "base_model": config.base_model,
        "dataset_path": dataset_path if dataset_path is not None else Path(config.sft_jsonl_path).name,
        "output_name": config.output_name,
        "epochs": int(config.epochs) if is_mlx else config.epochs,
        "lora_r": int(config.lora_r) if is_mlx else config.lora_r,
        "lora_alpha": int(config.lora_alpha) if is_mlx else config.lora_alpha,
        "learning_rate": float(config.learning_rate) if is_mlx else config.learning_rate,
        "max_seq_length": min(512, config.max_seq_length) if is_seq2seq else config.max_seq_length,
        "batch_size": max(4, config.batch_size) if is_seq2seq else config.batch_size,
    }
    if is_seq2seq:
        payload.update(src_lang=config.src_lang, tgt_lang=config.tgt_lang)
    else:
        payload.update(
            vaccine_vector_path=Path(config.vaccine_vector_path).name if config.vaccine_vector_path else None,
            lisa_layers=int(config.lisa_layers),
        )
    if is_mlx:
        payload.update(max_seq_length=int(config.max_seq_length), batch_size=int(config.batch_size))
    payload.update(model_revision=config.model_revision.strip(), trust_remote_code=False)
    if not is_mlx:
        payload.update(use_safetensors=True, **_training_objective_payload(config))

    pro = parse_pro_training_config(config.pro_config)
    if not pro.to_canonical_dict():
        if execution_mode == "local" and dataset_source_path is not None:
            with open_artifact_file(Path(dataset_source_path)) as dataset:
                payload["dataset_sha256"] = hashlib.file_digest(dataset, "sha256").hexdigest()
        return payload
    if unsloth_active is None:
        # The generated causal runner checks CUDA and Unsloth before loading.
        unsloth_active = execution_mode != "local_mlx"
    overrides, _ = validate_pro_config_for_target(
        pro,
        target_family=target_family,
        execution_mode=execution_mode,
        objective=config.training_objective,
        unsloth_active=unsloth_active,
    )
    if is_mlx:
        _validate_mlx_text_overrides(overrides, config.base_model)
        payload["use_safetensors"] = True
    if pro.early_stopping_patience is not None:
        overrides["load_best_model_at_end"] = True
    payload.update(overrides)
    training_settings = {
        key: value for key, value in payload.items()
        if key not in {
            "dataset_path",
            "output_name",
            "colab_gpu_fallback_order",
            "preference_source",
            "pair_trait_filter",
            "resume_from_checkpoint",
            "fallback_resume_checkpoint",
            "strict_resume",
            "max_wall_clock_seconds",
            "checkpoint_archive_path",
            "resume_checkpoint_archive",
            "output_dir",
            "execution_mode",
            "runtime_spec",
            "pin_single_gpu",
        }
    }
    training_settings.setdefault("target_modules", "auto")
    source_path = config.sft_jsonl_path if dataset_source_path is None else dataset_source_path
    try:
        with open_artifact_file(Path(source_path)) as dataset:
            dataset_sha256 = hashlib.file_digest(dataset, "sha256").hexdigest()
    except (OSError, TypeError, ValueError) as exc:
        raise StudioError("DF618", "Dataset must be readable and supplied as a regular file") from exc
    # Preserve the canonical digest format while reusing the hash recorded in CONFIG.
    try:
        digest_input = canonical_json({
            "dataset_sha256": dataset_sha256,
            "settings": _canonical_setting({
                "target_family": target_family, **training_settings, **pro.to_canonical_dict(),
            }),
        }).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise StudioError("DF618", "Effective settings must be serializable as finite JSON") from exc
    payload["dataset_sha256"] = dataset_sha256
    payload["effective_settings_digest"] = f"sha256:{hashlib.sha256(digest_input).hexdigest()}"
    return payload


def _render_seq2seq_training_script(
    config: FinetuneJobConfig,
    *,
    dataset_path: str,
    execution_mode: str = "colab_api",
    unsloth_active: bool | None = None,
    dataset_source_path: str | Path | None = None,
) -> str:
    if config.training_objective != "sft":
        raise StudioError("DF618", "DPO and ORPO are unavailable for Seq2Seq translation models")
    is_local = execution_mode == "local"
    payload = normalize_text_training_settings(
        config, target_family="text_seq2seq", execution_mode=execution_mode, dataset_path=dataset_path,
        unsloth_active=unsloth_active, dataset_source_path=dataset_source_path,
    )
    prelude = _render_colab_runtime_prelude(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        required_packages=_packages_with_text_quantization(
            _LOCAL_SEQ2SEQ_PACKAGES if is_local else _SEQ2SEQ_PACKAGES, payload,
        ),
        auto_install=(execution_mode not in {"local", "local_mlx", "ssh_remote"}),
    )
    layer_helpers = _render_layer_and_dtype_helpers()
    seq2seq_helpers = _render_seq2seq_helpers()
    telemetry_helper = _render_train_telemetry_callback()
    resume_helper = _render_training_resume_helper()
    pro_helpers = _render_text_pro_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Seq2Seq Translation LoRA)."""
from __future__ import annotations

{prelude}


{layer_helpers}


{seq2seq_helpers}


{telemetry_helper}


{resume_helper}


{pro_helpers}


{_render_dataset_integrity_helper()}


def load_translation_pairs(path: str) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            raw_src = str(row.get("source") or row.get("ja") or row.get("input") or row.get("instruction") or "")
            raw_tgt = str(row.get("target") or row.get("vi") or row.get("output") or "")
            if (not raw_src or not raw_tgt) and isinstance(row.get("messages"), list):
                msgs = row["messages"]
                if not raw_src and len(msgs) >= 1 and isinstance(msgs[0], dict):
                    raw_src = str(msgs[0].get("content") or "")
                if not raw_tgt and len(msgs) >= 2 and isinstance(msgs[-1], dict):
                    raw_tgt = str(msgs[-1].get("content") or "")
            src_text = extract_source_text(raw_src)
            tgt_text = raw_tgt.strip()
            if src_text and tgt_text:
                pairs.append({{"source": src_text, "target": tgt_text}})
    return pairs


def main() -> None:
    _verify_training_dataset()
    resolved_ckpt = resolve_resume_checkpoint()
    ensure_dependencies()
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    device = _select_device(torch)
    _check_training_runtime(device)
    if "seed" in CONFIG:
        from transformers import set_seed

        set_seed(CONFIG["seed"])
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), device=device, architecture="seq2seq")
    tokenizer = load_seq2seq_tokenizer(CONFIG["base_model"], CONFIG["src_lang"], CONFIG["tgt_lang"])
    quantization = CONFIG.get("quantization_mode")
    quantized = quantization in ("4bit", "8bit")
    load_options = _bnb_model_kwargs(torch, device, quantization) if quantized else {{}}
    model = AutoModelForSeq2SeqLM.from_pretrained(
        CONFIG["base_model"], **_hf_load_kwargs(use_safetensors=True, extra=load_options)
    )
    _check_loaded_quantization(model)
    if quantized:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=CONFIG.get("gradient_checkpointing") == "standard",
        )
    else:
        model = model.to(device)
    forced_bos_id = resolve_forced_bos_id(tokenizer, CONFIG["tgt_lang"])
    if forced_bos_id is not None and hasattr(model, "config"):
        model.config.forced_bos_token_id = forced_bos_id

    available_linear = [
        name.rsplit(".", 1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    ]
    attention = ["q_proj", "k_proj", "v_proj", "out_proj"]
    mlp = ["fc1", "fc2"]
    default_targets = [m for m in attention + mlp if m in available_linear] or sorted(
        set(available_linear) - {{"lm_head", "shared"}}
    )
    attention = [m for m in (*attention, "q", "k", "v", "o") if m in available_linear]
    mlp = [m for m in (*mlp, "wi", "wi_0", "wi_1", "wo") if m in available_linear]

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=int(CONFIG["lora_r"]),
        lora_alpha=int(CONFIG["lora_alpha"]),
        lora_dropout=CONFIG.get("lora_dropout", 0.05),
        bias="none",
        target_modules=_lora_targets(default_targets, attention, mlp),
    )
    model = get_peft_model(model, lora_cfg)

    pairs = load_translation_pairs(CONFIG["dataset_path"])
    if not pairs:
        raise RuntimeError("No valid source/target translation pairs found for Seq2Seq training")
    raw_ds = Dataset.from_list(pairs)
    max_len = int(CONFIG["max_seq_length"])

    def tokenize_batch(batch):
        has_flores_tags = resolve_flores_lang_tag_ids(tokenizer, CONFIG["src_lang"], CONFIG["tgt_lang"]) is not None
        if has_flores_tags:
            src_ids = [
                encode_tagged_seq2seq_source(tokenizer, s, CONFIG["src_lang"], CONFIG["tgt_lang"], max_len)
                for s in batch["source"]
            ]
            tgt_ids = [
                [
                    *tokenizer.encode(t, add_special_tokens=False, truncation=True, max_length=max(1, max_len - 1)),
                    tokenizer.eos_token_id,
                ]
                for t in batch["target"]
            ]
            return {{"input_ids": src_ids, "labels": tgt_ids}}
        try:
            model_inputs = tokenizer(
                batch["source"],
                text_target=batch["target"],
                max_length=max_len,
                truncation=True,
            )
        except TypeError:
            model_inputs = tokenizer(batch["source"], max_length=max_len, truncation=True)
            with tokenizer.as_target_tokenizer():
                labels = tokenizer(batch["target"], max_length=max_len, truncation=True)
            model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tok_ds = raw_ds.map(tokenize_batch, batched=True, remove_columns=["source", "target"])
    train_ds, eval_ds = _split_training_dataset(tok_ds)
    out_dir = Path("dataforge_outputs") / CONFIG["output_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    args_sig = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    train_kwargs = {{
        "output_dir": str(out_dir / "checkpoints"),
        "per_device_train_batch_size": int(CONFIG["batch_size"]),
        "gradient_accumulation_steps": 2,
        "num_train_epochs": int(CONFIG["epochs"]),
        "learning_rate": float(CONFIG["learning_rate"]),
        "fp16": bool(device == "cuda" and not torch.cuda.is_bf16_supported()),
        "bf16": bool(device == "cuda" and torch.cuda.is_bf16_supported()),
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "remove_unused_columns": False,
    }}
    if "dataloader_pin_memory" in args_sig:
        train_kwargs["dataloader_pin_memory"] = device == "cuda"
    if device == "cuda":
        _backends = getattr(torch, "backends", None)
        _cuda_matmul = getattr(getattr(_backends, "cuda", None), "matmul", None)
        if _cuda_matmul is not None:
            _cuda_matmul.allow_tf32 = True
        _cudnn = getattr(_backends, "cudnn", None)
        if _cudnn is not None:
            _cudnn.allow_tf32 = True
            _cudnn.benchmark = True
        if "optim" in args_sig and not quantized:
            train_kwargs["optim"] = "adamw_torch_fused"
        if "dataloader_num_workers" in args_sig:
            train_kwargs["dataloader_num_workers"] = 2
        if "group_by_length" in args_sig:
            train_kwargs["group_by_length"] = True
    if "use_cpu" in args_sig and device == "cpu":
        train_kwargs["use_cpu"] = True
    if "predict_with_generate" in args_sig:
        train_kwargs["predict_with_generate"] = False
    _apply_pro_trainer_args(train_kwargs, args_sig, eval_ds)
    training_args = Seq2SeqTrainingArguments(**train_kwargs)

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, label_pad_token_id=-100)
    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
    trainer_kwargs = {{
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "data_collator": collator,
    }}
    if eval_ds is not None:
        trainer_kwargs["eval_dataset"] = eval_ds
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer
    callbacks = [_build_telemetry_callback(save_final_checkpoint=bool(resolved_ckpt)), *_step_eval_callbacks(training_args)]
    if "callbacks" in trainer_sig:
        trainer_kwargs["callbacks"] = callbacks

    trainer = Seq2SeqTrainer(**trainer_kwargs)
    if "callbacks" not in trainer_sig and hasattr(trainer, "add_callback"):
        for callback in callbacks:
            trainer.add_callback(callback)
    emit("training_started", epochs=CONFIG["epochs"], lora_r=CONFIG["lora_r"], pair_count=len(pairs), architecture="seq2seq")
    train_result = trainer.train(resume_from_checkpoint=resolved_ckpt) if resolved_ckpt else trainer.train()
    if resolved_ckpt:
        emit("checkpoint_resumed", path=resolved_ckpt)
    emit("training_finished", metrics=getattr(train_result, "metrics", {{}}))

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    adapter_zip = Path(
        shutil.make_archive(
            str(out_dir / f"{{CONFIG['output_name']}}_adapter"),
            "zip",
            str(adapter_dir),
        )
    )
    loss_val = getattr(train_result, "training_loss", None)
    if loss_val is None:
        loss_val = getattr(train_result, "metrics", {{}}).get("train_loss")
    emit(
        "training_completed",
        output_name=CONFIG["output_name"],
        base_model=CONFIG["base_model"],
        architecture="seq2seq",
        epochs=CONFIG["epochs"],
        lora_r=CONFIG["lora_r"],
        train_loss=float(loss_val) if loss_val is not None else None,
        adapter_dir=str(adapter_dir),
        adapter_zip_path=str(adapter_zip),
        adapter_zip_bytes=int(adapter_zip.stat().st_size),
    )


if __name__ == "__main__":
    main()
'''


def render_unsloth_training_script(
    config: FinetuneJobConfig,
    *,
    remote_dataset_path: str | None = None,
    execution_mode: str = "colab_api",
    unsloth_active: bool | None = None,
    dataset_source_path: str | Path | None = None,
) -> str:
    """Render an ast-valid Python training script (Unsloth/PEFT CausalLM or Seq2Seq translation)."""
    dataset_path = remote_dataset_path or Path(config.sft_jsonl_path).name
    is_seq2seq = is_seq2seq_translation_model(config.base_model)
    if is_seq2seq and config.training_objective in {"dpo", "orpo"}:
        raise StudioError(
            "DF618",
            "DPO and ORPO training are only supported for causal language models, not Seq2Seq translation models",
        )
    if execution_mode == "local_mlx":
        capability = mlx_objective_support(config.training_objective)
        if not capability["supported"]:
            raise StudioError("DF618", capability["reason"])
        if (config.resume_from_checkpoint or "").strip():
            raise StudioError("DF618", "Checkpoint resume requires the PyTorch training runtime")
        return render_mlx_training_script(
            config,
            remote_dataset_path=remote_dataset_path,
            unsloth_active=unsloth_active,
            dataset_source_path=dataset_source_path,
        )
    if is_seq2seq:
        return _render_seq2seq_training_script(
            config,
            dataset_path=dataset_path,
            execution_mode=execution_mode,
            unsloth_active=unsloth_active,
            dataset_source_path=dataset_source_path,
        )
    is_local = execution_mode == "local"
    payload = normalize_text_training_settings(
        config, target_family="text_causal", execution_mode=execution_mode, dataset_path=dataset_path,
        unsloth_active=unsloth_active, dataset_source_path=dataset_source_path,
    )
    prelude = _render_colab_runtime_prelude(
        json.dumps(payload, indent=2, allow_nan=False),
        required_packages=_packages_with_text_quantization(
            _LOCAL_CAUSAL_PACKAGES if is_local else _UNSLOTH_PACKAGES, payload,
        ),
        auto_install=(execution_mode not in {"local", "local_mlx", "ssh_remote"}),
    )
    layer_helpers = _render_layer_and_dtype_helpers()
    telemetry_helper = _render_train_telemetry_callback()
    lisa_helper = _render_lisa_callback_helper()
    preference_loader = _render_preference_loader()
    resume_helper = _render_training_resume_helper()
    pro_helpers = _render_text_pro_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Apache-2.0 unsloth core)."""
from __future__ import annotations

{prelude}


{layer_helpers}


{telemetry_helper}


{lisa_helper}


{preference_loader}


{resume_helper}


{pro_helpers}


{_render_dataset_integrity_helper()}


def load_sft_records(path: str) -> list[dict[str, object]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    _verify_training_dataset()
    resolved_ckpt = resolve_resume_checkpoint()
    objective = CONFIG["training_objective"]
    ensure_dependencies()
    import torch

    device = _select_device(torch)
    _check_training_runtime(device)
    has_unsloth = (
        device == "cuda"
        and getattr(torch.cuda, "get_device_capability", lambda: (7, 5))() >= (7, 5)
        and importlib.util.find_spec("unsloth") is not None
    )
    checkpointing = CONFIG.get("gradient_checkpointing")
    if checkpointing == "unsloth" and not has_unsloth:
        raise RuntimeError("DF618: Unsloth checkpointing requires NVIDIA CUDA and Unsloth")
    if has_unsloth:
        from unsloth import FastLanguageModel

        if objective == "dpo":
            from unsloth import PatchDPOTrainer

            PatchDPOTrainer()

    import trl
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    if "seed" in CONFIG:
        from transformers import set_seed

        set_seed(CONFIG["seed"])

    used_4bit = False
    quantization = CONFIG.get("quantization_mode")
    attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
    mlp = ["gate_proj", "up_proj", "down_proj"]
    emit("loading_model", base_model=CONFIG["base_model"], cuda=torch.cuda.is_available(), device=device)

    if has_unsloth:
        load_options = {{}}
        if quantization is not None:
            load_options["load_in_8bit"] = quantization == "8bit"
        use_checkpointing = "unsloth" if checkpointing in (None, "unsloth") else checkpointing == "standard"
        if checkpointing is not None:
            load_options["use_gradient_checkpointing"] = use_checkpointing
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=CONFIG["base_model"],
            max_seq_length=CONFIG["max_seq_length"],
            dtype=None,
            load_in_4bit=quantization in (None, "4bit"),
            **_hf_load_kwargs(use_safetensors=True, extra=load_options),
        )
        _check_loaded_quantization(model)
        peft_options = {{"random_state": CONFIG["seed"]}} if "seed" in CONFIG else {{}}
        model = FastLanguageModel.get_peft_model(
            model,
            r=CONFIG["lora_r"],
            target_modules=_lora_targets(attention + mlp, attention, mlp),
            lora_alpha=CONFIG["lora_alpha"],
            lora_dropout=CONFIG.get("lora_dropout", 0),
            bias="none",
            use_gradient_checkpointing=use_checkpointing,
            **peft_options,
        )
        used_4bit = quantization in (None, "4bit")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        lower_name = CONFIG["base_model"].lower()
        if device != "cuda" and ("bnb-4bit" in lower_name or "unsloth-bnb" in lower_name):
            raise RuntimeError(
                "BitsAndBytes 4-bit checkpoints require NVIDIA CUDA. On Apple MPS or CPU, select a standard Hugging Face CausalLM ID (e.g., Qwen/Qwen3-0.6B or Qwen/Qwen2.5-3B-Instruct)."
            )
        tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"], **_hf_load_kwargs())
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        load_kwargs = _hf_load_kwargs(use_safetensors=True, extra={{"torch_dtype": _select_torch_dtype(torch, device)}})
        if quantization is None and device == "cuda" and importlib.util.find_spec("bitsandbytes") is not None:
            quantization = "4bit"
        if quantization in ("4bit", "8bit"):
            from peft import prepare_model_for_kbit_training

            load_kwargs.update(_bnb_model_kwargs(torch, device, quantization))
            used_4bit = quantization == "4bit"
            model = AutoModelForCausalLM.from_pretrained(CONFIG["base_model"], **load_kwargs)
            _check_loaded_quantization(model)
            if checkpointing is None:
                model = prepare_model_for_kbit_training(model)
            else:
                model = prepare_model_for_kbit_training(
                    model, use_gradient_checkpointing=checkpointing == "standard",
                )
        else:
            model = AutoModelForCausalLM.from_pretrained(CONFIG["base_model"], **load_kwargs)
            _check_loaded_quantization(model)
            model = model.to(device)
        if checkpointing != "off":
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            if hasattr(model, "config") and hasattr(model.config, "use_cache"):
                model.config.use_cache = False
        available_linear = [
            name.rsplit(".", 1)[-1]
            for name, mod in model.named_modules()
            if isinstance(mod, torch.nn.Linear)
        ]
        default_targets = [m for m in attention + mlp if m in available_linear] or sorted(
            set(available_linear) - {{"lm_head"}}
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(CONFIG["lora_r"]),
            lora_alpha=int(CONFIG["lora_alpha"]),
            lora_dropout=CONFIG.get("lora_dropout", 0),
            bias="none",
            target_modules=_lora_targets(default_targets, attention, mlp),
        )
        model = get_peft_model(model, lora_cfg)

    from transformers import TrainingArguments

    vaccine_handle = None
    vaccine_path = CONFIG.get("vaccine_vector_path")
    if vaccine_path and Path(vaccine_path).is_file():
        vec_meta = json.loads(Path(vaccine_path).read_text(encoding="utf-8"))
        direction = torch.tensor(vec_meta["vector"], dtype=torch.float32)
        direction = direction / (direction.norm() + 1e-8)
        layer_idx = int(vec_meta["target_layers"][0])
        layers = _resolve_layers(model)
        if 0 <= layer_idx < len(layers):
            def _vaccine_hook(_module, _inp, output):
                hidden = output[0] if isinstance(output, tuple) else output
                d = direction.to(device=hidden.device, dtype=hidden.dtype)
                proj = (hidden @ d).unsqueeze(-1) * d
                cleaned = hidden - 0.15 * proj
                return (cleaned, *output[1:]) if isinstance(output, tuple) else cleaned

            vaccine_handle = layers[layer_idx].register_forward_hook(_vaccine_hook)
            emit("vaccine_attached", layer_index=layer_idx, trait=vec_meta.get("trait"))

    if objective == "sft":
        rows = load_sft_records(CONFIG["dataset_path"])
        texts = []
        for row in rows:
            if "messages" in row and getattr(tokenizer, "chat_template", None):
                rendered = _safe_apply_chat_template(
                    tokenizer,
                    row["messages"],
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                texts.append(rendered)
            elif "messages" in row:
                texts.append(
                    "\\n".join(
                        f"{{m.get('role', 'user')}}: {{m.get('content', '')}}"
                        for m in row["messages"]
                        if isinstance(m, dict)
                    )
                )
            else:
                texts.append(f"### Instruction:\\n{{row.get('instruction', '')}}\\n\\n### Response:\\n{{row.get('output', '')}}")
        dataset = Dataset.from_dict({{"text": texts}})
    else:
        records = load_preference_records(CONFIG["dataset_path"])
        if not records:
            raise RuntimeError("No valid prompt/chosen/rejected preference records found")
        dataset = Dataset.from_list([_format_preference_record(tokenizer, row) for row in records])
    emit("dataset_ready", record_count=len(dataset))
    dataset, eval_dataset = _split_training_dataset(dataset)

    out_dir = Path("dataforge_outputs") / CONFIG["output_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    cuda_bf16 = bool(device == "cuda" and torch.cuda.is_bf16_supported())
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    batch_sz = max(1, int(CONFIG["batch_size"]))
    grad_accum = 1 if len(dataset) <= (batch_sz * 4) else (2 if len(dataset) <= (batch_sz * 16) else 4)
    grad_accum = CONFIG.get("gradient_accumulation_steps", grad_accum)
    eff_batch = batch_sz * grad_accum
    steps_per_epoch = max(1, (len(dataset) + eff_batch - 1) // eff_batch)
    total_steps = max(1, steps_per_epoch * max(1, int(CONFIG["epochs"])))
    warmup_steps = 0 if total_steps < 5 else min(5, total_steps // 5)
    common_args = {{
        "per_device_train_batch_size": batch_sz,
        "gradient_accumulation_steps": grad_accum,
        "warmup_steps": warmup_steps,
        "num_train_epochs": CONFIG["epochs"],
        "learning_rate": CONFIG["learning_rate"],
        "fp16": bool(device == "cuda" and not cuda_bf16),
        "bf16": cuda_bf16,
        "optim": "paged_adamw_8bit" if used_4bit else ("adamw_torch_fused" if device == "cuda" else "adamw_torch"),
        "logging_steps": 1,
        "output_dir": str(out_dir / "checkpoints"),
        "report_to": "none",
    }}
    if device != "cuda":
        common_args["dataloader_pin_memory"] = False
    else:
        _backends = getattr(torch, "backends", None)
        _cuda_matmul = getattr(getattr(_backends, "cuda", None), "matmul", None)
        if _cuda_matmul is not None:
            _cuda_matmul.allow_tf32 = True
        _cudnn = getattr(_backends, "cudnn", None)
        if _cudnn is not None:
            _cudnn.allow_tf32 = True
            _cudnn.benchmark = True
        common_args["dataloader_pin_memory"] = True
        common_args["dataloader_num_workers"] = 2
        if objective == "sft":
            common_args["group_by_length"] = True
    if objective == "dpo":
        trainer_class, config_class = trl.DPOTrainer, trl.DPOConfig
    elif objective == "orpo":
        try:
            trainer_class, config_class = trl.ORPOTrainer, trl.ORPOConfig
        except AttributeError:
            from trl.experimental.orpo import ORPOConfig, ORPOTrainer

            trainer_class, config_class = ORPOTrainer, ORPOConfig
    else:
        trainer_class = trl.SFTTrainer
        config_class = getattr(trl, "SFTConfig", TrainingArguments)

    trainer_sig = inspect.signature(trainer_class.__init__).parameters
    if objective == "sft" and "args" not in trainer_sig:
        config_class = TrainingArguments
    cfg_sig = inspect.signature(config_class.__init__).parameters
    if device == "cpu" and ("use_cpu" in cfg_sig or "use_cpu" in ta_sig):
        common_args["use_cpu"] = True
    if objective != "sft" or config_class is not TrainingArguments:
        if objective == "sft" and "dataset_text_field" in cfg_sig:
            common_args["dataset_text_field"] = "text"
        if "max_seq_length" in cfg_sig:
            common_args["max_seq_length"] = CONFIG["max_seq_length"]
        elif "max_length" in cfg_sig:
            common_args["max_length"] = CONFIG["max_seq_length"]
    if objective != "sft":
        max_seq = CONFIG["max_seq_length"]
        if "max_prompt_length" in cfg_sig:
            common_args["max_prompt_length"] = min(max_seq - 1, 512, max(64, max_seq // 2))
        common_args.update(beta=CONFIG["beta"], save_strategy="steps", save_steps=50, save_total_limit=2)
    elif CONFIG.get("max_wall_clock_seconds"):
        common_args.setdefault("save_strategy", "steps")
        common_args.setdefault("save_steps", max(10, min(200, total_steps // 4 or 10)))
        common_args.setdefault("save_total_limit", 1)
    _apply_pro_trainer_args(common_args, cfg_sig, eval_dataset)
    if objective == "sft" and "packing" in CONFIG and "packing" in cfg_sig:
        common_args["packing"] = CONFIG["packing"]
    training_args = config_class(**common_args)

    trainer_kwargs = {{"model": model, "train_dataset": dataset, "args": training_args}}
    if eval_dataset is not None:
        trainer_kwargs["eval_dataset"] = eval_dataset
    if objective == "sft" and "packing" in CONFIG and "packing" not in cfg_sig:
        if "packing" in trainer_sig:
            trainer_kwargs["packing"] = CONFIG["packing"]
        elif CONFIG["packing"]:
            raise RuntimeError("DF618: The installed TRL version does not expose SFT packing")
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer
    if objective == "sft" and "dataset_text_field" in trainer_sig:
        trainer_kwargs["dataset_text_field"] = "text"
    if objective == "sft" and "max_seq_length" in trainer_sig:
        trainer_kwargs["max_seq_length"] = CONFIG["max_seq_length"]
    callbacks = [_build_telemetry_callback(save_final_checkpoint=objective != "sft" or bool(resolved_ckpt)), *_step_eval_callbacks(training_args)]
    lisa_k = int(CONFIG.get("lisa_layers") or 0)
    if lisa_k > 0:
        callbacks.append(_build_lisa_callback(model, lisa_k))
    if "callbacks" in trainer_sig:
        trainer_kwargs["callbacks"] = callbacks

    trainer = trainer_class(**trainer_kwargs)
    if "callbacks" not in trainer_sig and hasattr(trainer, "add_callback"):
        for cb in callbacks:
            trainer.add_callback(cb)
    emit("training_started", epochs=CONFIG["epochs"], lora_r=CONFIG["lora_r"])
    stats = trainer.train(resume_from_checkpoint=resolved_ckpt) if resolved_ckpt else trainer.train()
    if resolved_ckpt:
        emit("checkpoint_resumed", path=resolved_ckpt)
    if vaccine_handle is not None:
        vaccine_handle.remove()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    adapter_zip = Path(
        shutil.make_archive(
            str(out_dir / f"{{CONFIG['output_name']}}_adapter"),
            "zip",
            str(adapter_dir),
        )
    )
    loss_history = [
        {{"step": int(entry["step"]), "loss": round(float(entry["loss"]), 4)}}
        for entry in getattr(trainer.state, "log_history", [])
        if isinstance(entry, dict) and "loss" in entry and "step" in entry
    ]
    summary_path = out_dir / "training_summary.json"
    summary = {{
        "output_name": CONFIG["output_name"],
        "base_model": CONFIG["base_model"],
        "train_rows": len(dataset),
        "epochs": CONFIG["epochs"],
        "lora_r": CONFIG["lora_r"],
        "train_loss": round(float(getattr(stats, "training_loss", 0.0)), 4),
        "loss_history": loss_history,
        "adapter_dir": str(adapter_dir),
        "adapter_zip_path": str(adapter_zip),
        "adapter_zip_bytes": int(adapter_zip.stat().st_size),
        "summary_path": str(summary_path),
    }}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    emit("training_completed", **summary)


if __name__ == "__main__":
    main()
'''


def _notebook_upload_cell(filename: str) -> str:
    return (
        "from pathlib import Path\n"
        f"if not Path({filename!r}).is_file():\n"
        "    from google.colab import files\n"
        "    files.upload()\n"
        f"    if not Path({filename!r}).is_file():\n"
        f"        raise FileNotFoundError({f'Upload {filename} to continue.'!r})\n"
    )


def write_unsloth_notebook(
    config: FinetuneJobConfig,
    destination: str | Path,
    *,
    execution_mode: str = "notebook_fallback",
    unsloth_active: bool | None = None,
    dataset_source_path: str | Path | None = None,
) -> Path:
    """Write a self-contained 1-click Google Colab .ipynb for Unsloth LoRA fine-tuning."""
    dest = Path(destination)
    dataset_name = Path(config.sft_jsonl_path).name
    script_text = render_unsloth_training_script(
        config, remote_dataset_path=dataset_name, execution_mode=execution_mode,
        unsloth_active=unsloth_active, dataset_source_path=dataset_source_path,
    )
    is_seq2seq = is_seq2seq_translation_model(config.base_model)
    is_preference = config.training_objective != "sft"
    objective = config.training_objective.upper()
    dataset_label = "Preference dataset" if is_preference else "SFT dataset"
    metadata = [
        f"# Data-Forge Studio {objective} LoRA Fine-tune (`{config.output_name}`)",
        "",
        f"- **Base model** `{config.base_model}`",
        f"- **{dataset_label} file** `{dataset_name}`",
    ]
    if is_preference:
        metadata.append(f"- **`beta`** `{config.beta}`")
        metadata.append("- **JSONL fields** `prompt`, `chosen`, `rejected`")
    if config.resume_from_checkpoint and config.resume_from_checkpoint.strip():
        metadata.append(f"- **`resume_from_checkpoint`** `{config.resume_from_checkpoint}`")
    pip_pkgs = " ".join(_packages_with_text_quantization(
        _SEQ2SEQ_PACKAGES if is_seq2seq else (*_UNSLOTH_PACKAGES, "safetensors"),
        parse_pro_training_config(config.pro_config).to_canonical_dict(),
    ))
    runtime_note = (
        "HuggingFace `transformers` + `peft` Seq2Seq LoRA runtime."
        if is_seq2seq
        else "Apache-2.0 `unsloth` core runtime only."
    )
    metadata.append(f"- **Runtime** {runtime_note}")
    adapter_dir = f"dataforge_outputs/{config.output_name}/adapter"
    upload_cell = _notebook_upload_cell(dataset_name)
    if config.vaccine_vector_path:
        upload_cell += "\n" + _notebook_upload_cell(Path(config.vaccine_vector_path).name)
    cells = [
        ("markdown", "\n".join(metadata)),
        (
            "code",
            (
                "!nvidia-smi\n"
                f"%pip install -q {pip_pkgs}\n"
            ),
        ),
        (
            "code",
            upload_cell,
        ),
        (
            "code",
            (
                "import subprocess\n"
                "import sys\n"
                "from pathlib import Path\n\n"
                "script_path = Path('training_script.py')\n"
                f"script_path.write_text({script_text!r}, encoding='utf-8')\n"
                "subprocess.run([sys.executable, str(script_path)], check=True)\n"
            ),
        ),
        (
            "code",
            (
                "import shutil\n"
                f"archive = shutil.make_archive({config.output_name!r}, 'zip', {adapter_dir!r})\n"
                "print('Ready adapter archive:', archive)\n"
                "try:\n"
                "    from google.colab import files\n"
                "    files.download(archive)\n"
                "except Exception as exc:\n"
                "    print('Download skipped:', exc)\n"
            ),
        ),
    ]
    notebook_prefix = f"DataForge_{objective}" if is_preference else "DataForge_Unsloth"
    notebook = build_ipynb_notebook(f"{notebook_prefix}_{config.output_name}.ipynb", cells)
    atomic_write_text(dest, json.dumps(notebook, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return dest
