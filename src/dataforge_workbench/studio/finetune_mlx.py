"""Apple Silicon MLX LoRA fine-tune, compare, and quantization script generators.

All generated scripts use ``AUTO_INSTALL = False`` (never invoke ``pip`` at runtime)
and run inside the user's configured Python environment with ``mlx`` and ``mlx_lm``.
This sidecar module itself uses strictly Python stdlib plus DataForge Studio helpers.
"""

from __future__ import annotations

import json
import os
import re
import stat
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dataforge_workbench.security.paths import is_link_metadata, pin_artifact_directory
from dataforge_workbench.security.supply_chain import validate_hf_revision

from .finetune_templates import (
    _render_colab_runtime_prelude,
    _render_dataset_integrity_helper,
    _render_extract_adapter_helper,
    is_seq2seq_translation_model,
)
from .models import (
    ExportFormat,
    StudioError,
    _workspace_dir,
    normalize_prompt_batch,
    require_text,
)

if TYPE_CHECKING:
    from .finetune import FinetuneJobConfig

_MLX_PACKAGES: tuple[str, ...] = ("mlx", "mlx_lm")
_MLX_PREFERENCE_UNSUPPORTED = (
    "Apple Silicon local_mlx backend currently supports SFT LoRA only; "
    "switch to local (PyTorch/TRL) or Google Colab for DPO/ORPO training."
)
_MLX_QUANT_BITS: dict[str, int] = {
    "mlx_4bit": 4,
    "mlx_8bit": 8,
}
_QUANTIZED_MODEL_TAG = re.compile(r"[-_](?:[234568]bit|mxfp4|nvfp4)(?=$|[-_.@])", re.IGNORECASE)
_MLX_QUANTIZATION_ERROR = "quantization_mode='none' cannot be used with an already-quantized MLX checkpoint"


def _validate_mlx_text_overrides(overrides: Mapping[str, Any], base_model: str) -> None:
    if overrides.get("quantization_mode") == "none" and _QUANTIZED_MODEL_TAG.search(Path(base_model).name):
        raise StudioError("DF618", _MLX_QUANTIZATION_ERROR)
    for name in ("early_stopping_patience", "load_best_model_at_end", "max_grad_norm"):
        if overrides.get(name):
            raise StudioError("DF618", f"{name} is unavailable on text_mlx")
    if overrides.get("weight_decay") and overrides.get("optim") not in ("sgd", "adafactor"):
        raise StudioError("DF618", "weight_decay on text_mlx requires the sgd or adafactor optimizer")
    if overrides.get("lr_scheduler_type") in ("cosine_with_restarts", "polynomial"):
        raise StudioError("DF618", "The selected lr_scheduler_type is unavailable on text_mlx")
    if overrides.get("target_modules") == "all_linear":
        raise StudioError("DF618", "all_linear is unavailable on text_mlx; use attention_mlp or MLX module keys")


__all__ = [
    "mlx_objective_support",
    "prepare_mlx_preference_dataset",
    "render_mlx_adapter_compare_script",
    "render_mlx_export_script",
    "render_mlx_training_script",
]


def mlx_objective_support(training_objective: str) -> dict[str, Any]:
    """Report which objectives DataForge can run with the local MLX trainer."""
    objective = training_objective.strip().lower()
    if objective not in {"sft", "dpo", "orpo"}:
        raise StudioError("DF618", "training_objective must be sft, dpo, or orpo")
    return {
        "backend": "local_mlx",
        "training_objective": objective,
        "supported": objective == "sft",
        "reason": None if objective == "sft" else _MLX_PREFERENCE_UNSUPPORTED,
        "fallback_modes": [] if objective == "sft" else ["local", "colab_api"],
    }


def prepare_mlx_preference_dataset(
    rows: Sequence[Mapping[str, Any]], output_dir: Path,
) -> dict[str, Any]:
    """Write normalized prompt/chosen/rejected JSONL for the valid preference pairs."""
    lines: list[str] = []
    for row in rows:
        fields = {
            "prompt": row.get("prompt"),
            "chosen": row.get("chosen", row.get("positive_response", row.get("positive"))),
            "rejected": row.get("rejected", row.get("negative_response", row.get("negative"))),
        }
        clean = {key: value.strip() for key, value in fields.items() if isinstance(value, str)}
        if len(clean) == len(fields) and all(clean.values()) and clean["chosen"] != clean["rejected"]:
            lines.append(json.dumps(clean, ensure_ascii=False) + "\n")
    if not lines:
        raise StudioError("DF618", "No valid preference rows with distinct chosen and rejected responses")

    if any(ord(char) < 32 or ord(char) == 127 for char in str(output_dir)):
        raise StudioError("DF618", "Invalid output directory for MLX preference JSONL")
    try:
        output_dir = _workspace_dir(output_dir)
        path = output_dir / "preference.jsonl"
        payload = "".join(lines).encode("utf-8")
        missing_dirs = []
        directory = output_dir
        while not directory.exists():
            if directory == directory.parent:
                raise ValueError("Preference output has no existing root directory")
            missing_dirs.append(directory)
            directory = directory.parent
        for directory in reversed(missing_dirs):
            with pin_artifact_directory(directory.parent) as parent_fd:
                target = directory.name if parent_fd is not None else directory
                try:
                    if parent_fd is None:
                        os.mkdir(target)
                    else:
                        os.mkdir(target, dir_fd=parent_fd)
                except FileExistsError:
                    pass
        with pin_artifact_directory(output_dir) as dir_fd:
            dir_kwargs = {"dir_fd": dir_fd} if dir_fd is not None else {}
            replace_kwargs = {"src_dir_fd": dir_fd, "dst_dir_fd": dir_fd} if dir_fd is not None else {}
            dest = path.name if dir_fd is not None else path
            try:
                metadata = os.stat(dest, follow_symlinks=False, **dir_kwargs)
            except FileNotFoundError:
                pass
            else:
                if is_link_metadata(metadata) or not stat.S_ISREG(metadata.st_mode):
                    raise ValueError("Preference output must be a regular file")
            temp_name = f".preference-{uuid.uuid4().hex}.tmp"
            temp = temp_name if dir_fd is not None else output_dir / temp_name
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(temp, flags, 0o600, **dir_kwargs)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                os.replace(temp, dest, **replace_kwargs)
            finally:
                try:
                    os.unlink(temp, **dir_kwargs)
                except FileNotFoundError:
                    pass
    except (OSError, ValueError):
        raise StudioError("DF618", "Could not safely write MLX preference JSONL") from None
    return {
        "path": str(path),
        "valid_count": len(lines),
        "dropped_count": len(rows) - len(lines),
    }


def _safe_slug(raw_name: str, *, fallback: str = "dataforge_model") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", (raw_name or "").strip()).strip(".-")
    return cleaned[:80] or fallback


def _mlx_run_hint(export_format: str, slug: str) -> str:
    if export_format in _MLX_QUANT_BITS:
        return f'mlx_lm.generate --model ./{slug} --prompt "Hello"'
    return f"mlx_lm.convert --hf-path ./{slug} -q --q-bits 4"


def _render_mlx_common_helpers() -> str:
    """Shared MLX script helpers emitted inside generated Apple Silicon scripts."""
    return '''def _guard_non_bnb_checkpoint(base_model: str) -> None:
    lowered = base_model.lower()
    if "bnb-4bit" in lowered or "-bnb-" in lowered:
        raise RuntimeError(
            "4-bit BitsAndBytes checkpoints require NVIDIA CUDA. On Apple Silicon MLX, select a standard Hugging Face CausalLM ID or mlx-community model."
        )


def _resolve_model_ref(base_model: str, model_revision: str) -> str:
    rev = str(model_revision or "").strip()
    if not rev:
        return base_model
    from huggingface_hub import snapshot_download

    return str(snapshot_download(repo_id=base_model, revision=rev))


def _mlx_lm_cmd(subcmd: str, *args: str) -> list[str]:
    if importlib.util.find_spec("mlx_lm.__main__") is not None:
        return [sys.executable, "-m", "mlx_lm", subcmd, *args]
    return [sys.executable, "-m", f"mlx_lm.{subcmd}", *args]


def _sample_mac_hw() -> dict[str, object]:
    hw: dict[str, object] = {"gpu_name": "Apple Silicon MLX"}
    try:
        free_b = shutil.disk_usage(".").free
        hw["disk_free_gb"] = round(float(free_b) / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        import mlx.core as mx

        get_active = getattr(mx, "get_active_memory", None) or getattr(getattr(mx, "metal", None), "get_active_memory", None)
        get_peak = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
        if callable(get_peak):
            hw["vram_used_gb"] = round(float(get_peak()) / (1024 ** 3), 2)
        elif callable(get_active):
            hw["vram_used_gb"] = round(float(get_active()) / (1024 ** 3), 2)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
        if out:
            hw["ram_total_gb"] = round(int(out) / (1024 ** 3), 1)
    except Exception:
        pass
    try:
        import resource

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        rss_gb = rss / (1024 ** 3) if rss > 10_000_000 else rss / (1024 ** 2)
        hw["ram_used_gb"] = round(rss_gb, 2)
    except Exception:
        pass
    return hw'''


def render_mlx_training_script(
    config: FinetuneJobConfig,
    *,
    remote_dataset_path: str | None = None,
    unsloth_active: bool | None = None,
    dataset_source_path: str | Path | None = None,
) -> str:
    """Render an ast-valid Apple Silicon MLX LoRA fine-tuning script emitting DATAFORGE_EVENT telemetry."""
    if config.training_objective in {"dpo", "orpo"}:
        raise StudioError("DF618", _MLX_PREFERENCE_UNSUPPORTED)
    if is_seq2seq_translation_model(config.base_model):
        raise StudioError(
            "DF618",
            "Apple Silicon MLX supports CausalLM architectures. Use execution_mode='local' or 'colab_api' for Seq2Seq models (NLLB/mBART).",
        )
    from .finetune import normalize_text_training_settings

    payload = normalize_text_training_settings(
        config, target_family="text_mlx", execution_mode="local_mlx", dataset_path=remote_dataset_path or None,
        unsloth_active=unsloth_active, dataset_source_path=dataset_source_path,
    )
    prelude = _render_colab_runtime_prelude(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        required_packages=_MLX_PACKAGES,
        auto_install=False,
    )
    helpers = _render_mlx_common_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Studio (Apple Silicon MLX LoRA)."""
from __future__ import annotations

import hashlib
import math
import random
import re
import time

{prelude}


{helpers}


{_render_dataset_integrity_helper()}


def _check_mlx_training_runtime() -> None:
    import mlx_lm

    version = getattr(mlx_lm, "__version__", None)
    release = re.fullmatch(
        r"([0-9]+)\\.([0-9]+)\\.([0-9]+)(?:\\.post[0-9]+)?(?:\\+[a-zA-Z0-9.]+)?",
        version,
    ) if isinstance(version, str) else None
    if release is None or tuple(map(int, release.groups())) < (0, 32, 0):
        raise RuntimeError(
            f"DF618: MLX training requires mlx-lm>=0.32.0 for trust_remote_code=False (found {{version or 'unknown'}})"
        )


_ITER_RE = re.compile(
    r"Iter\\s+(?P<step>\\d+)\\s*:\\s*Train\\s+loss\\s+(?P<loss>[0-9eE.+\\-]+)"
    r"(?:.*?Learning\\s+Rate\\s+(?P<lr>[0-9eE.+\\-]+))?"
    r"(?:.*?It/sec\\s+(?P<its>[0-9eE.+\\-]+))?"
    r"(?:.*?Peak\\s+mem\\s+(?P<mem>[0-9eE.+\\-]+)\\s*GB)?",
    re.IGNORECASE,
)
_ANSI_CSI_RE = re.compile(r"\\x1b\\[[0-?]*[ -/]*[@-~]")
_TABULAR_ITER_RE = re.compile(
    r"^\\s*[|│]?\\s*(?P<step>\\d+)(?:\\s*[|│]\\s*|\\s+)"
    r"(?P<loss>[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?)(?=\\s|[|│]|$)"
)


def _check_mlx_checkpoint_quantization(config_path: Path, *, is_sidecar: bool = False) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    error_message = "DF618: {_MLX_QUANTIZATION_ERROR}"
    if is_sidecar:
        if isinstance(config, dict) and config:
            raise RuntimeError(error_message)
        return

    configs = [config]
    while configs:
        value = configs.pop()
        if isinstance(value, dict):
            if any(value.get(key) is not None for key in ("quantization", "quantization_config")):
                raise RuntimeError(error_message)
            configs.extend(value.values())
        elif isinstance(value, list):
            configs.extend(value)


def _resolve_and_check_model_ref(base_model: str, model_revision: str) -> str:
    checkpoint = Path(base_model)
    is_local = checkpoint.exists()
    if CONFIG.get("quantization_mode") != "none":
        return base_model if is_local else _resolve_model_ref(base_model, model_revision)

    sidecar_filename = "hf_quant_config.json"
    if not is_local:
        from huggingface_hub import hf_hub_download, snapshot_download
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        revision = str(model_revision or "").strip()
        revision_kw = {{"revision": revision}} if revision else {{}}
        config_path = Path(hf_hub_download(repo_id=base_model, filename="config.json", **revision_kw))
        _check_mlx_checkpoint_quantization(config_path)
        # Keep the cache commit in the path even when config.json is a symlink to a blob.
        if not revision and config_path.parent.parent.name == "snapshots":
            revision = config_path.parent.name
            revision_kw = {{"revision": revision}}
        try:
            sidecar_path = Path(hf_hub_download(repo_id=base_model, filename=sidecar_filename, **revision_kw))
        except LocalEntryNotFoundError:
            # A cache miss leaves the remote file's existence unknown.
            raise
        except EntryNotFoundError:
            pass
        else:
            _check_mlx_checkpoint_quantization(sidecar_path, is_sidecar=True)

        base_model = str(snapshot_download(repo_id=base_model, **revision_kw))
        checkpoint = Path(base_model)
        if not (checkpoint / "config.json").is_file():
            raise RuntimeError("DF618: MLX Hub snapshot is missing config.json")

    for filename in ("config.json", sidecar_filename):
        config_path = checkpoint / filename
        if config_path.is_file():
            _check_mlx_checkpoint_quantization(config_path, is_sidecar=filename == sidecar_filename)
    return base_model


def load_sft_records(path: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _prepare_mlx_dataset(rows: list[dict[str, object]], data_dir: Path) -> tuple[int, int]:
    if not rows:
        raise RuntimeError("No SFT rows available for MLX training.")
    formatted: list[str] = []
    for row in rows:
        msgs = row.get("messages")
        if isinstance(msgs, list) and msgs:
            formatted.append(json.dumps({{"messages": msgs}}, ensure_ascii=False))
        else:
            formatted.append(json.dumps({{"text": str(row.get("text") or "")}}, ensure_ascii=False))
    data_dir.mkdir(parents=True, exist_ok=True)
    ratio = CONFIG.get("eval_split_ratio")
    if ratio == 0:
        train_lines, valid_lines = formatted, []
    elif ratio is not None:
        unique_groups: dict[str, list[str]] = {{}}
        for item in formatted:
            unique_groups.setdefault(item, []).append(item)
        group_keys = list(unique_groups)
        if len(group_keys) < 2:
            raise RuntimeError("DF618: A validation split requires at least two distinct training records")
        random.Random(CONFIG.get("seed", 0)).shuffle(group_keys)
        val_group_count = max(1, min(math.ceil(len(group_keys) * ratio), len(group_keys) - 1))
        train_lines = [item for k in group_keys[:-val_group_count] for item in unique_groups[k]]
        valid_lines = [item for k in group_keys[-val_group_count:] for item in unique_groups[k]]
    elif len(formatted) == 1:
        train_lines = formatted
        valid_lines = []
    else:
        unique_groups = {{}}
        for item in formatted:
            unique_groups.setdefault(item, []).append(item)
        group_keys = list(unique_groups)
        if len(group_keys) < 2:
            train_lines = formatted
            valid_lines = []
        else:
            val_group_count = max(1, min(len(group_keys) // 10 or 1, len(group_keys) - 1))
            train_lines = [item for k in group_keys[:-val_group_count] for item in unique_groups[k]]
            valid_lines = [item for k in group_keys[-val_group_count:] for item in unique_groups[k]]
    (data_dir / "train.jsonl").write_text("\\n".join(train_lines) + "\\n", encoding="utf-8")
    valid_path = data_dir / "valid.jsonl"
    if valid_lines:
        valid_path.write_text("\\n".join(valid_lines) + "\\n", encoding="utf-8")
    else:
        valid_path.unlink(missing_ok=True)
    return len(train_lines), len(valid_lines)


def _apply_mlx_pro_settings(lora_cfg, total_iters, accumulation_steps):
    for name, mlx_name in (
        ("seed", "seed"),
        ("gradient_accumulation_steps", "grad_accumulation_steps"),
        ("eval_steps", "steps_per_eval"),
        ("optim", "optimizer"),
    ):
        if name in CONFIG:
            lora_cfg[mlx_name] = CONFIG[name]
    if "gradient_checkpointing" in CONFIG:
        lora_cfg["grad_checkpoint"] = CONFIG["gradient_checkpointing"] == "standard"
    if CONFIG.get("eval_split_ratio", 0) > 0:
        lora_cfg["val_batches"] = -1
    if CONFIG.get("weight_decay"):
        lora_cfg["optimizer_config"] = {{CONFIG["optim"]: {{"weight_decay": CONFIG["weight_decay"]}}}}
    modules = CONFIG.get("target_modules", "auto")
    if modules != "auto":
        attention = [f"self_attn.{{name}}_proj" for name in ("q", "k", "v", "o")]
        mlp = [f"mlp.{{name}}_proj" for name in ("gate", "up", "down")]
        lora_cfg["lora_parameters"]["keys"] = {{
            "attention_only": attention, "attention_mlp": attention + mlp,
        }}[modules] if isinstance(modules, str) else modules
    scheduler = CONFIG.get("lr_scheduler_type")
    warmup_ratio = CONFIG.get("warmup_ratio", 0)
    if scheduler is not None or warmup_ratio:
        learning_rate = lora_cfg["learning_rate"]
        update_count = total_iters // accumulation_steps
        warmup = math.ceil(update_count * warmup_ratio) if scheduler != "constant" else 0
        decay_steps = max(1, update_count - warmup)
        if scheduler == "cosine":
            name, arguments = "cosine_decay", [learning_rate, decay_steps]
        elif scheduler == "linear":
            name, arguments = "linear_schedule", [learning_rate, 0.0, decay_steps]
        else:
            name, arguments = "linear_schedule", [learning_rate, learning_rate, 1]
        lora_cfg["lr_schedule"] = {{"name": name, "arguments": arguments, "warmup": warmup}}


def main() -> None:
    _verify_training_dataset()
    ensure_dependencies()
    _check_mlx_training_runtime()
    _guard_non_bnb_checkpoint(CONFIG["base_model"])

    if CONFIG.get("vaccine_vector_path"):
        emit(
            "vaccine_warning",
            message="Steering Vaccine LoRA hook is PyTorch-only and was skipped on Apple Silicon MLX; train proceeds cleanly on Unified Memory.",
        )

    emit("loading_model", base_model=CONFIG["base_model"], device="mlx", backend="local_mlx")
    model_ref = _resolve_and_check_model_ref(CONFIG["base_model"], str(CONFIG.get("model_revision") or ""))

    out_dir = Path("dataforge_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "mlx_data"
    adapter_dir = out_dir / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    rows = load_sft_records(CONFIG["dataset_path"])
    train_count, valid_count = _prepare_mlx_dataset(rows, data_dir)

    planned_batch_size = max(1, int(CONFIG.get("batch_size") or 1))
    batch_size = planned_batch_size
    if "effective_settings_digest" in CONFIG:
        batch_size = min(batch_size, train_count, valid_count or train_count)
    max_seq_len = int(CONFIG.get("max_seq_length") or 2048)
    epochs = max(1, int(CONFIG.get("epochs") or 1))
    steps_per_epoch = max(1, math.ceil(train_count / batch_size))
    accumulation_steps = CONFIG.get("gradient_accumulation_steps", 1)
    total_iters = math.ceil(epochs * steps_per_epoch / accumulation_steps) * accumulation_steps
    lisa_layers = int(CONFIG.get("lisa_layers") or 0)
    num_layers = lisa_layers if lisa_layers > 0 else 8
    lora_r = int(CONFIG["lora_r"])
    lora_alpha = float(CONFIG.get("lora_alpha") or lora_r)
    runtime_digest_payload = json.dumps(
        {{
            "dataset_sha256": CONFIG.get("dataset_sha256", ""),
            "settings": {{
                "batch_size": batch_size,
                "max_seq_length": max_seq_len,
                "epochs": epochs,
                "lora_r": lora_r,
                "lora_alpha": int(lora_alpha) if float(lora_alpha).is_integer() else lora_alpha,
                "learning_rate": float(CONFIG["learning_rate"]),
            }},
        }},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    runtime_effective_settings_digest = f"sha256:{{hashlib.sha256(runtime_digest_payload).hexdigest()}}"
    if batch_size != planned_batch_size:
        emit(
            "runtime_settings_reconciled",
            planned_batch_size=planned_batch_size,
            effective_batch_size=batch_size,
            runtime_effective_settings_digest=runtime_effective_settings_digest,
        )

    # JSON is valid YAML 1.2, so mlx_lm accepts lora_config.json without needing extra deps.
    lora_cfg_path = out_dir / "lora_config.json"
    lora_cfg = {{
        "model": model_ref,
        "trust_remote_code": False,
        "train": True,
        "data": str(data_dir),
        "fine_tune_type": "lora",
        "num_layers": num_layers,
        "batch_size": batch_size,
        "iters": total_iters,
        "learning_rate": float(CONFIG["learning_rate"]),
        "max_seq_length": max_seq_len,
        "steps_per_report": 1,
        "steps_per_eval": max(10, total_iters),
        "val_batches": 1,
        "save_every": total_iters,
        "adapter_path": str(adapter_dir),
        "lora_parameters": {{
            "rank": lora_r,
            "dropout": CONFIG.get("lora_dropout", 0.0),
            "scale": round(lora_alpha / max(1, lora_r), 4),
        }},
    }}
    if "effective_settings_digest" in CONFIG:
        _apply_mlx_pro_settings(lora_cfg, total_iters, accumulation_steps)
    lora_cfg_path.write_text(json.dumps(lora_cfg, indent=2, allow_nan=False), encoding="utf-8")

    hw_begin = _sample_mac_hw()
    emit("train_begin", total_steps=total_iters, **hw_begin)
    emit("training_started", epochs=epochs, lora_r=lora_r, backend="local_mlx")

    cmd = _mlx_lm_cmd("lora", "-c", str(lora_cfg_path))
    started_at = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    loss_history: list[dict[str, object]] = []
    tail_lines: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\\n")
        if line:
            tail_lines.append(line)
            if len(tail_lines) > 40:
                del tail_lines[:-40]
            print(line, flush=True)
        metrics_line = _ANSI_CSI_RE.sub("", line)
        match = _ITER_RE.search(metrics_line) or _TABULAR_ITER_RE.match(metrics_line)
        if not match:
            continue
        step_val = int(match.group("step"))
        loss_val = round(float(match.group("loss")), 4)
        fields = match.groupdict()
        lr_raw = fields.get("lr")
        its_raw = fields.get("its")
        mem_raw = fields.get("mem")
        loss_history.append({{"step": step_val, "loss": loss_val}})
        elapsed = max(1e-3, time.monotonic() - started_at)
        steps_per_sec = round(float(its_raw), 3) if its_raw else round(step_val / elapsed, 3)
        eta_s = round(max(0, total_iters - step_val) / max(1e-3, steps_per_sec), 1)
        ev_fields: dict[str, object] = {{
            "step": step_val,
            "total_steps": total_iters,
            "epoch": round(min(float(epochs), step_val / max(1, steps_per_epoch)), 3),
            "loss": loss_val,
            "steps_per_sec": steps_per_sec,
            "eta_s": eta_s,
            "gpu_name": "Apple Silicon MLX",
        }}
        if lr_raw:
            ev_fields["learning_rate"] = float(lr_raw)
        if mem_raw:
            ev_fields["vram_used_gb"] = round(float(mem_raw), 2)
        ev_fields.update(_sample_mac_hw())
        if mem_raw:
            ev_fields["vram_used_gb"] = round(float(mem_raw), 2)
        emit("train_step", **ev_fields)

    returncode = proc.wait()
    if returncode != 0:
        detail = " | ".join(tail_lines[-6:])
        raise RuntimeError(f"mlx_lm lora exited with code {{returncode}}: {{detail}}")

    meta_path = adapter_dir / "dataforge_adapter_meta.json"
    meta_path.write_text(
        json.dumps(
            {{
                "backend": "local_mlx",
                "adapter_format": "mlx_lora",
                "base_model": CONFIG["base_model"],
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "effective_batch_size": batch_size,
                "runtime_effective_settings_digest": runtime_effective_settings_digest,
            }},
            indent=2,
        ),
        encoding="utf-8",
    )
    adapter_zip = Path(
        shutil.make_archive(
            str(out_dir / f"{{CONFIG['output_name']}}_adapter"),
            "zip",
            str(adapter_dir),
        )
    )
    final_loss = loss_history[-1]["loss"] if loss_history else 0.0
    summary_path = out_dir / "training_summary.json"
    summary = {{
        "output_name": CONFIG["output_name"],
        "base_model": CONFIG["base_model"],
        "backend": "local_mlx",
        "train_rows": train_count,
        "epochs": epochs,
        "lora_r": lora_r,
        "train_loss": final_loss,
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


def render_mlx_adapter_compare_script(
    *,
    base_model: str,
    adapter_zip_path: str,
    prompt: str,
    prompts: Sequence[str] | None = None,
    max_new_tokens: int = 192,
    model_revision: str = "",
) -> str:
    """Render Apple Silicon MLX Base vs LoRA adapter A/B comparison script."""
    require_text(base_model, "base_model", max_chars=256)
    require_text(adapter_zip_path, "adapter_zip_path", max_chars=2048)
    if is_seq2seq_translation_model(base_model):
        raise StudioError(
            "DF618",
            "Apple Silicon MLX adapter compare supports CausalLM architectures only.",
        )
    if model_revision.strip():
        validate_hf_revision(model_revision, required=True)
    eval_prompts = normalize_prompt_batch(prompt, prompts)
    try:
        tokens = int(max_new_tokens)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StudioError("DF618", "max_new_tokens must be between 16 and 1024") from exc
    if tokens < 16 or tokens > 1024:
        raise StudioError("DF618", "max_new_tokens must be between 16 and 1024")
    adapter_zip_name = Path(adapter_zip_path).name

    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "adapter_zip_name": adapter_zip_name,
            "prompt": eval_prompts[0],
            "prompts": eval_prompts,
            "max_new_tokens": tokens,
            "model_revision": model_revision.strip(),
            "trust_remote_code": False,
        },
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_MLX_PACKAGES,
        auto_install=False,
    )
    helpers = _render_mlx_common_helpers()
    extract_helper = _render_extract_adapter_helper()
    return f'''"""Auto-generated by Data-Forge v2 Eval Lab (Apple Silicon MLX Base vs LoRA Adapter)."""
from __future__ import annotations

import gc

{prelude}


{helpers}


{extract_helper}


def _format_mlx_prompt(tokenizer, raw_prompt: str) -> str:
    messages = [{{"role": "user", "content": raw_prompt}}]
    if getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if isinstance(rendered, str) and rendered.strip():
                return rendered
        except Exception:
            pass
    return f"Prompt:\\n{{raw_prompt}}\\nResponse:"


def _generate_mlx(mlx_lm_mod, model, tokenizer, formatted_prompt: str, max_tokens: int) -> str:
    try:
        out = mlx_lm_mod.generate(
            model,
            tokenizer,
            prompt=formatted_prompt,
            max_tokens=int(max_tokens),
            verbose=False,
        )
    except TypeError:
        out = mlx_lm_mod.generate(
            model,
            tokenizer,
            prompt=formatted_prompt,
            max_tokens=int(max_tokens),
        )
    return str(out or "").strip()


def main() -> None:
    ensure_dependencies()
    _guard_non_bnb_checkpoint(CONFIG["base_model"])
    import mlx.core as mx
    import mlx_lm

    adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("eval_adapter"))
    eval_prompts = list(CONFIG.get("prompts") or [CONFIG["prompt"]])
    emit(
        "loading_model",
        base_model=CONFIG["base_model"],
        device="mlx",
        prompt_count=len(eval_prompts),
    )
    model_ref = _resolve_model_ref(CONFIG["base_model"], str(CONFIG.get("model_revision") or ""))

    base_model, base_tok = mlx_lm.load(
        model_ref,
        tokenizer_config={{"trust_remote_code": False}},
    )
    formatted_base = [_format_mlx_prompt(base_tok, item) for item in eval_prompts]
    base_outputs = [
        _generate_mlx(mlx_lm, base_model, base_tok, prompt_str, CONFIG["max_new_tokens"])
        for prompt_str in formatted_base
    ]

    del base_model
    gc.collect()
    clear_cache = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if callable(clear_cache):
        clear_cache()

    ft_model, ft_tok = mlx_lm.load(
        model_ref,
        adapter_path=str(adapter_dir),
        tokenizer_config={{"trust_remote_code": False}},
    )
    formatted_ft = [_format_mlx_prompt(ft_tok, item) for item in eval_prompts]
    ft_outputs = [
        _generate_mlx(mlx_lm, ft_model, ft_tok, prompt_str, CONFIG["max_new_tokens"])
        for prompt_str in formatted_ft
    ]

    batch_results = [
        {{
            "index": idx,
            "prompt": p_item,
            "base_output": b_out,
            "finetuned_output": f_out,
            "changed": b_out.strip() != f_out.strip(),
        }}
        for idx, (p_item, b_out, f_out) in enumerate(zip(eval_prompts, base_outputs, ft_outputs))
    ]
    result = {{
        "prompt": eval_prompts[0],
        "base_output": base_outputs[0],
        "finetuned_output": ft_outputs[0],
        "prompt_count": len(batch_results),
        "changed_count": sum(1 for item in batch_results if item["changed"]),
        "batch_results": batch_results,
    }}
    Path("adapter_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    emit("adapter_comparison_completed", **result)


if __name__ == "__main__":
    main()
'''


def render_mlx_export_script(
    *,
    base_model: str,
    export_format: ExportFormat = "mlx_4bit",
    adapter_zip_name: str | None = None,
    output_name: str = "dataforge_model",
    model_revision: str = "",
) -> str:
    """Render Apple Silicon MLX adapter-fuse and 4-bit/8-bit quantization export script."""
    require_text(base_model, "base_model", max_chars=256)
    if is_seq2seq_translation_model(base_model):
        raise StudioError(
            "DF618",
            "Apple Silicon MLX export supports CausalLM architectures only.",
        )
    if model_revision.strip():
        validate_hf_revision(model_revision, required=True)
    if export_format not in {"mlx_4bit", "mlx_8bit", "hf_merged"}:
        raise StudioError(
            "DF618",
            "Apple Silicon MLX export supports mlx_4bit, mlx_8bit, or hf_merged.",
        )
    adapter_file = Path(adapter_zip_name).name if adapter_zip_name and adapter_zip_name.strip() else None
    slug = _safe_slug(output_name)
    q_bits = _MLX_QUANT_BITS.get(export_format)
    hint = _mlx_run_hint(export_format, slug)

    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "export_format": export_format,
            "q_bits": q_bits,
            "adapter_zip_name": adapter_file,
            "slug": slug,
            "local_run_hint": hint,
            "model_revision": model_revision.strip(),
            "trust_remote_code": False,
        },
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=_MLX_PACKAGES,
        auto_install=False,
    )
    helpers = _render_mlx_common_helpers()
    extract_helper = _render_extract_adapter_helper()
    return f'''"""Auto-generated by Data-Forge v2 Apple Silicon MLX Exporter & Quantizer."""
from __future__ import annotations

{prelude}


{helpers}


{extract_helper}


def main() -> None:
    ensure_dependencies()
    _guard_non_bnb_checkpoint(CONFIG["base_model"])

    slug = CONFIG["slug"]
    exports_dir = Path("dataforge_exports")
    exports_dir.mkdir(parents=True, exist_ok=True)
    emit(
        "export_started",
        base_model=CONFIG["base_model"],
        export_format=CONFIG["export_format"],
        output_name=slug,
        device="mlx",
    )

    model_ref = _resolve_model_ref(CONFIG["base_model"], str(CONFIG.get("model_revision") or ""))
    source_ref = model_ref
    fused_dir = exports_dir / f"{{slug}}_merged_hf"
    if fused_dir.exists():
        shutil.rmtree(fused_dir)

    if CONFIG.get("adapter_zip_name"):
        adapter_dir = extract_adapter_safe(CONFIG["adapter_zip_name"], Path("eval_adapter"))
        fuse_args = [
            "--model",
            model_ref,
            "--adapter-path",
            str(adapter_dir),
            "--save-path",
            str(fused_dir),
        ]
        if CONFIG["export_format"] == "hf_merged":
            fuse_args.append("--de-quantize")
        res_fuse = subprocess.run(
            _mlx_lm_cmd("fuse", *fuse_args),
            capture_output=True,
            text=True,
            check=False,
        )
        if res_fuse.returncode != 0:
            detail = (res_fuse.stderr or res_fuse.stdout or "").strip()[-400:]
            raise RuntimeError(f"mlx_lm fuse failed (code {{res_fuse.returncode}}): {{detail}}")
        emit("adapter_fused", export_format=CONFIG["export_format"], path=str(fused_dir))
        source_ref = str(fused_dir)

    q_bits = CONFIG.get("q_bits")
    if q_bits:
        final_dir = exports_dir / f"{{slug}}_mlx_{{q_bits}}bit"
        if final_dir.exists():
            shutil.rmtree(final_dir)
        convert_args = [
            "--hf-path",
            source_ref,
            "--mlx-path",
            str(final_dir),
            "-q",
            "--q-bits",
            str(int(q_bits)),
            "--q-group-size",
            "64",
        ]
        res_conv = subprocess.run(
            _mlx_lm_cmd("convert", *convert_args),
            capture_output=True,
            text=True,
            check=False,
        )
        if res_conv.returncode != 0:
            detail = (res_conv.stderr or res_conv.stdout or "").strip()[-400:]
            raise RuntimeError(f"mlx_lm convert failed (code {{res_conv.returncode}}): {{detail}}")
        emit(
            "model_quantized",
            export_format=CONFIG["export_format"],
            q_bits=int(q_bits),
            path=str(final_dir),
        )
    else:
        final_dir = fused_dir
        if not final_dir.exists():
            res_copy = subprocess.run(
                _mlx_lm_cmd("convert", "--hf-path", source_ref, "--mlx-path", str(final_dir)),
                capture_output=True,
                text=True,
                check=False,
            )
            if res_copy.returncode != 0:
                detail = (res_copy.stderr or res_copy.stdout or "").strip()[-400:]
                raise RuntimeError(f"mlx_lm convert failed (code {{res_copy.returncode}}): {{detail}}")

    dir_bytes = sum(item.stat().st_size for item in final_dir.rglob("*") if item.is_file())
    emit(
        "model_exported",
        export_format=CONFIG["export_format"],
        artifact_path=str(final_dir),
        size_bytes=int(dir_bytes),
        is_directory=True,
        local_run_hint=CONFIG["local_run_hint"],
    )


if __name__ == "__main__":
    main()
'''
