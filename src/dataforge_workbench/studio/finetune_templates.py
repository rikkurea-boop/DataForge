"""Shared script/notebook templates and dependency helpers for Data-Forge Studio."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_SEQ2SEQ_MODEL_MARKERS: tuple[str, ...] = (
    "nllb",
    "m2m100",
    "mbart",
    "opus-mt",
    "helsinki-nlp/",
    "mt5",
)
_UNSLOTH_PACKAGES: tuple[str, ...] = (
    "unsloth",
    "trl",
    "peft",
    "datasets",
    "accelerate",
    "bitsandbytes",
)
_SEQ2SEQ_PACKAGES: tuple[str, ...] = (
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "sentencepiece",
    "safetensors",
)
_LOCAL_CAUSAL_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "safetensors",
)
_LOCAL_SEQ2SEQ_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "safetensors",
)
_BNB_OPTIMIZERS = ("adamw_8bit", "paged_adamw_8bit")


def _packages_with_text_quantization(
    packages: tuple[str, ...], config: Mapping[str, Any],
) -> tuple[str, ...]:
    needs_bnb = config.get("quantization_mode") in ("4bit", "8bit") or config.get("optim") in _BNB_OPTIMIZERS
    if needs_bnb and "bitsandbytes" not in packages:
        return (*packages, "bitsandbytes")
    return packages


def _render_text_pro_helpers() -> str:
    return f'''def _check_training_runtime(device):
    optim = CONFIG.get("optim")
    quantized = CONFIG.get("quantization_mode") in ("4bit", "8bit")
    uses_bnb = quantized or optim in {_BNB_OPTIMIZERS!r}
    if device != "cuda" and (uses_bnb or optim == "adamw_torch_fused"):
        setting = "quantization_mode" if quantized else "optim"
        raise RuntimeError(f"DF618: {{setting}} requires an NVIDIA CUDA training device")
    if uses_bnb and importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError("DF618: The configured optimizer or quantization mode requires bitsandbytes")


def _bnb_model_kwargs(torch, device, mode):
    from transformers import BitsAndBytesConfig

    if mode == "4bit":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=_select_torch_dtype(torch, device),
            bnb_4bit_use_double_quant=True,
        )
    else:
        quantization = BitsAndBytesConfig(load_in_8bit=True)
    return {{"quantization_config": quantization, "device_map": "auto"}}


def _check_loaded_quantization(model):
    mode = CONFIG.get("quantization_mode")
    if mode == "none" and getattr(model, "is_quantized", False):
        raise RuntimeError("DF618: quantization_mode='none' requires an unquantized checkpoint")
    if mode in ("4bit", "8bit") and not getattr(model, f"is_loaded_in_{{mode}}", False):
        raise RuntimeError(f"DF618: Model did not load with the requested {{mode}} quantization")


def _lora_targets(default, attention, mlp):
    choice = CONFIG.get("target_modules", "auto")
    if choice == "auto":
        return default
    if choice == "all_linear":
        return "all-linear"
    if choice == "attention_only":
        return attention
    if choice == "attention_mlp":
        return attention + mlp
    return choice


def _split_training_dataset(dataset):
    ratio = CONFIG.get("eval_split_ratio", 0)
    if not ratio:
        return dataset, None
    if len(dataset) < 2:
        raise RuntimeError("DF618: A validation split requires at least two training records")
    splits = dataset.train_test_split(test_size=ratio, seed=CONFIG.get("seed", 42))
    return splits["train"], splits["test"]


def _apply_pro_trainer_args(kwargs, signature, eval_dataset):
    for name in (
        "gradient_accumulation_steps", "lr_scheduler_type", "weight_decay",
        "max_grad_norm", "seed", "optim", "neftune_noise_alpha", "eval_steps",
    ):
        if name in CONFIG:
            kwargs[name] = CONFIG[name]
    if "warmup_ratio" in CONFIG:
        kwargs.pop("warmup_steps", None)
        # Current Transformers accepts a fractional warmup_steps. Older versions use warmup_ratio.
        field = "warmup_ratio" if "warmup_ratio" in signature else "warmup_steps"
        kwargs[field] = CONFIG["warmup_ratio"]
    if "gradient_checkpointing" in CONFIG:
        kwargs["gradient_checkpointing"] = CONFIG["gradient_checkpointing"] == "standard"
    if "load_best_model_at_end" in CONFIG:
        kwargs["load_best_model_at_end"] = CONFIG["load_best_model_at_end"]
    if eval_dataset is not None:
        field = "evaluation_strategy" if "evaluation_strategy" in signature and "eval_strategy" not in signature else "eval_strategy"
        kwargs[field] = "steps" if "eval_steps" in CONFIG else "epoch"
        if CONFIG.get("load_best_model_at_end"):
            kwargs.update(save_strategy="steps", save_steps=CONFIG["eval_steps"], metric_for_best_model="eval_loss")


def _step_eval_callbacks(training_args):
    patience = CONFIG.get("early_stopping_patience")
    require_best = CONFIG.get("load_best_model_at_end") or patience is not None
    strategy = getattr(training_args, "eval_strategy", getattr(training_args, "evaluation_strategy", None))
    if strategy != "steps":
        return []
    from math import isfinite
    from transformers import TrainerCallback

    class _FinalStepEvalCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if require_best and state.max_steps <= 0:
                raise RuntimeError("DF618: Best-model selection requires at least one training step")
            self.last_eval_step = next(
                (entry["step"] for entry in reversed(state.log_history) if "eval_loss" in entry), None,
            )

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= state.max_steps and self.last_eval_step != state.global_step:
                control.should_evaluate = True
                if require_best:
                    control.should_save = True

        def on_evaluate(self, args, state, control, metrics, **kwargs):
            loss = metrics.get("eval_loss")
            if require_best and (loss is None or not isfinite(loss)):
                raise RuntimeError("DF618: Best-model selection requires a finite eval_loss")
            self.last_eval_step = state.global_step

        def on_train_end(self, args, state, control, **kwargs):
            if not require_best:
                return
            if self.last_eval_step is None:
                raise RuntimeError("DF618: Training ended before producing eval_loss")
            if not state.best_model_checkpoint or not Path(state.best_model_checkpoint).is_dir():
                raise RuntimeError("DF618: Best-model selection did not produce a checkpoint")

    callbacks = [_FinalStepEvalCallback()]
    if patience is not None:
        from transformers import EarlyStoppingCallback

        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))
    return callbacks'''


def _render_dataset_integrity_helper() -> str:
    return '''def _verify_training_dataset() -> None:
    expected = CONFIG.get("dataset_sha256")
    if expected is None:
        return
    import hashlib

    digest = hashlib.sha256()
    try:
        with open(CONFIG["dataset_path"], "rb") as dataset:
            while chunk := dataset.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise RuntimeError("DF618: Could not read the staged training dataset") from exc
    if digest.hexdigest() != expected:
        raise RuntimeError("DF618: Staged dataset SHA-256 mismatch")'''


def is_seq2seq_translation_model(base_model: str) -> bool:
    """Return True when `base_model` identifies a Seq2Seq translation architecture."""
    lowered = base_model.strip().lower()
    return any(marker in lowered for marker in _SEQ2SEQ_MODEL_MARKERS)


def build_ipynb_notebook(title: str, cells: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Build a valid nbformat 4.5 Jupyter notebook dict from (cell_type, source) tuples."""
    formatted_cells: list[dict[str, Any]] = []
    for index, (cell_type, source) in enumerate(cells, start=1):
        lines = source.splitlines(keepends=True)
        cell_id = f"cell-{index}"
        if cell_type == "markdown":
            formatted_cells.append({"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": lines})
        else:
            formatted_cells.append(
                {
                    "cell_type": "code",
                    "id": cell_id,
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": lines,
                }
            )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": title, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": formatted_cells,
    }


def _render_colab_runtime_prelude(
    cfg_json: str,
    *,
    required_packages: Sequence[str] = _UNSLOTH_PACKAGES,
    auto_install: bool = True,
) -> str:
    """Shared CONFIG/emit/ensure_dependencies prelude for Colab or local execution scripts."""
    pkgs_literal = tuple(required_packages)
    return f'''import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

CONFIG = json.loads({cfg_json!r})
AUTO_INSTALL = {bool(auto_install)!r}


def emit(stage: str, **fields: object) -> None:
    print("DATAFORGE_EVENT:" + json.dumps({{"stage": stage, **fields}}, ensure_ascii=False), flush=True)


def _prune_incompatible_torchao() -> None:
    try:
        torchao_ver = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError:
        return
    parts: list[int] = []
    for raw_part in torchao_ver.strip().split(".")[:3]:
        digits = ""
        for ch in raw_part:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    if not parts:
        return
    while len(parts) < 3:
        parts.append(0)
    if tuple(parts[:3]) < (0, 16, 0):
        # Colab images may preinstall torchao 0.10.x, which causes peft/transformers import checks to abort.
        emit("removing_incompatible_torchao", version=torchao_ver)
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
            check=False,
        )
        importlib.invalidate_caches()


def ensure_dependencies() -> None:
    required = {pkgs_literal!r}
    if AUTO_INSTALL:
        _prune_incompatible_torchao()
    missing = [mod for mod in required if importlib.util.find_spec(mod) is None]
    if missing:
        if not AUTO_INSTALL:
            emit("missing_dependencies", packages=missing)
            raise RuntimeError(
                "Missing required local Python ML packages: "
                + ", ".join(missing)
                + ". Install them in your configured local Python environment first."
            )
        emit("installing_dependencies", packages=missing)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-input",
                "--progress-bar",
                "off",
                *missing,
            ],
            check=True,
        )
        importlib.invalidate_caches()
        emit("dependencies_ready", packages=list(required))'''


def _render_seq2seq_helpers() -> str:
    return '''def extract_source_text(raw: str) -> str:
    text = raw.strip()
    if text.endswith("\\n\\nResponse:"):
        text = text[: -len("\\n\\nResponse:")].strip()
    elif text.endswith("\\nResponse:"):
        text = text[: -len("\\nResponse:")].strip()
    if text.startswith("Instruction:\\n"):
        text = text[len("Instruction:\\n") :].strip()
    if "\\n" in text:
        head, tail = text.split("\\n", 1)
        head_l = head.strip().lower()
        if (head_l.startswith("dịch") or head_l.startswith("translate")) and head.strip().endswith((":", "：")):
            if tail.strip():
                text = tail.strip()
    return text


def resolve_forced_bos_id(tokenizer, tgt_lang: str) -> int | None:
    lang_map = getattr(tokenizer, "lang_code_to_id", None)
    if isinstance(lang_map, dict) and tgt_lang in lang_map:
        return int(lang_map[tgt_lang])
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        cand = tokenizer.convert_tokens_to_ids(tgt_lang)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if cand is not None and cand != unk_id and int(cand) >= 0:
            return int(cand)
    return None


def load_seq2seq_tokenizer(base_model_or_dir: str, src_lang: str, tgt_lang: str):
    from transformers import AutoTokenizer

    load_kw = _hf_load_kwargs()
    try:
        return AutoTokenizer.from_pretrained(base_model_or_dir, src_lang=src_lang, tgt_lang=tgt_lang, **load_kw)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(base_model_or_dir, **load_kw)
        if hasattr(tok, "src_lang"):
            tok.src_lang = src_lang
        if hasattr(tok, "tgt_lang"):
            tok.tgt_lang = tgt_lang
        return tok'''


def _render_extract_adapter_helper() -> str:
    return '''def extract_adapter_safe(zip_name: str, dest_dir: Path) -> Path:
    import re
    import stat
    import unicodedata
    from pathlib import PurePosixPath, PureWindowsPath

    unsafe_weights = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".dill"}
    with zipfile.ZipFile(zip_name, "r") as zf:
        members = zf.infolist()
        if len(members) > 10000:
            raise RuntimeError("Adapter archive member limit exceeded")
        names = set()
        files = set()
        total = 0
        for member in members:
            name = member.filename.replace(chr(92), "/")
            parts = name.rstrip("/").split("/")
            win = PureWindowsPath(name)
            mode = member.external_attr >> 16
            key = unicodedata.normalize("NFC", name.rstrip("/")).casefold()
            if (win.drive or win.root or any(c in ':<>"|?*' for c in name)
                or any(ord(c) < 32 or ord(c) == 127 for c in name)
                or any(p in {"", ".", ".."} or p.endswith((" ", "."))
                       or re.match(r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:[.]|$)", p, re.I) for p in parts)
                or key in names or member.flag_bits & 1
                or (stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)))
                or PurePosixPath(name).suffix.lower() in unsafe_weights):
                raise RuntimeError("Unsafe adapter archive member")
            names.add(key)
            total += member.file_size
            limit = 128 * 1024 ** 3 if name.lower().endswith(".safetensors") else 128 * 1024 ** 2
            if not 0 <= member.file_size <= limit or total > 128 * 1024 ** 3:
                raise RuntimeError("Adapter archive expanded byte limit exceeded")
            if not member.is_dir():
                files.add(name)
        adapter_roots = [PurePosixPath(n).parent for n in files
                         if PurePosixPath(n).name == "adapter_config.json"
                         and any((PurePosixPath(n).parent / cand).as_posix() in files
                                 for cand in ("adapter_model.safetensors", "adapters.safetensors"))]
        if len(adapter_roots) != 1:
            raise RuntimeError("Adapter requires one local safetensors checkpoint and config")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_name, "r") as zf:
        expanded = 0
        for member in members:
            if member.is_dir():
                continue
            target = (dest_root / member.filename.replace(chr(92), "/")).resolve()
            if not target.is_relative_to(dest_root):
                raise RuntimeError(f"Unsafe zip member path: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            copied = 0
            with zf.open(member, "r") as src_f, target.open("xb") as dst_f:
                while True:
                    chunk = src_f.read(1024 * 1024)
                    if not chunk:
                        break
                    copied += len(chunk)
                    expanded += len(chunk)
                    if copied > member.file_size or expanded > 128 * 1024 ** 3:
                        raise RuntimeError("Adapter archive actual expanded byte limit exceeded")
                    dst_f.write(chunk)
            if copied != member.file_size:
                raise RuntimeError("Adapter archive size mismatch")
    return dest_dir.joinpath(*adapter_roots[0].parts)'''


def _render_train_telemetry_callback() -> str:
    return '''def _build_telemetry_callback(*, save_final_checkpoint=False):
    import os
    import shutil
    import time
    from pathlib import Path

    from transformers import TrainerCallback

    def _sample_hw() -> dict[str, object]:
        hw: dict[str, object] = {}
        try:
            du = shutil.disk_usage("/")
            hw["disk_free_gb"] = round(du.free / (1024**3), 1)
            hw["disk_total_gb"] = round(du.total / (1024**3), 1)
        except Exception:
            pass
        try:
            if os.path.isfile("/proc/meminfo"):
                total_kb = avail_kb = 0
                with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            total_kb = int(line.split()[1])
                        elif line.startswith("MemAvailable:"):
                            avail_kb = int(line.split()[1])
                if total_kb > 0:
                    hw["ram_total_gb"] = round(total_kb / (1024**2), 2)
                    if avail_kb > 0:
                        hw["ram_used_gb"] = round(max(0, total_kb - avail_kb) / (1024**2), 2)
        except Exception:
            pass
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                free_b, total_b = _torch.cuda.mem_get_info()
                hw["vram_total_gb"] = round(total_b / (1024**3), 2)
                hw["vram_used_gb"] = round(max(0, total_b - free_b) / (1024**3), 2)
                hw["gpu_name"] = str(_torch.cuda.get_device_name(0))
            elif hasattr(_torch, "mps") and _torch.mps.is_available():
                if hasattr(_torch.mps, "current_allocated_memory"):
                    hw["vram_used_gb"] = round(_torch.mps.current_allocated_memory() / (1024**3), 2)
                hw["gpu_name"] = "Apple MPS"
        except Exception:
            pass
        return hw

    class _DataForgeTelemetryCallback(TrainerCallback):
        def __init__(self):
            super().__init__()
            self._started_at = None

        def on_train_begin(self, args, state, control, **kwargs):
            self._started_at = time.monotonic()
            total_steps = int(getattr(state, "max_steps", 0) or 0)
            fields: dict[str, object] = {}
            if total_steps > 0:
                fields["total_steps"] = total_steps
            fields.update(_sample_hw())
            emit("train_begin", **fields)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if save_final_checkpoint and state.global_step == state.max_steps:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            if args.should_save:
                checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if checkpoint.is_dir():
                    emit("checkpoint", step=state.global_step, path=str(checkpoint.resolve()))
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if isinstance(logs, dict):
                loss_raw = logs.get("loss")
                if isinstance(loss_raw, (int, float)):
                    step = int(getattr(state, "global_step", 0) or 0)
                    total_steps = int(getattr(state, "max_steps", 0) or 0)
                    fields: dict[str, object] = {
                        "step": step,
                        "epoch": round(float(getattr(state, "epoch", 0.0) or 0.0), 3),
                        "loss": round(float(loss_raw), 4),
                    }
                    if total_steps > 0:
                        fields["total_steps"] = total_steps
                    lr_raw = logs.get("learning_rate")
                    if isinstance(lr_raw, (int, float)):
                        fields["learning_rate"] = round(float(lr_raw), 8)
                    gn_raw = logs.get("grad_norm")
                    if isinstance(gn_raw, (int, float)):
                        fields["grad_norm"] = round(float(gn_raw), 4)
                    if self._started_at is not None and step > 0:
                        elapsed_s = max(0.001, time.monotonic() - self._started_at)
                        sps = step / elapsed_s
                        fields["elapsed_s"] = round(elapsed_s, 1)
                        fields["steps_per_sec"] = round(sps, 2)
                        if total_steps > step and sps > 0:
                            fields["eta_s"] = round((total_steps - step) / sps, 1)
                    fields.update(_sample_hw())
                    emit("train_step", **fields)
            return control

    return _DataForgeTelemetryCallback()'''


def _render_training_resume_helper() -> str:
    return r'''def resolve_resume_checkpoint() -> str | None:
    import stat
    import sys
    from pathlib import PurePosixPath, PureWindowsPath

    raw_path = CONFIG.get("resume_from_checkpoint")
    strict_resume = bool(CONFIG.get("strict_resume"))
    best_effort = (not strict_resume) and (raw_path is None or (isinstance(raw_path, str) and not raw_path.strip(" ")))
    if raw_path is None or (isinstance(raw_path, str) and not raw_path.strip(" ")):
        raw_path = CONFIG.get("fallback_resume_checkpoint")
    if raw_path is None:
        return None
    if not isinstance(raw_path, str):
        raise ValueError("resume_from_checkpoint must be a string")
    windows = PureWindowsPath(raw_path.lstrip())
    if (
        len(raw_path) > 1024
        or any(ord(char) < 32 or ord(char) == 127 for char in raw_path)
        or raw_path.lstrip().startswith(("~", "\\\\", "//"))
        or (windows.drive and not windows.root)
        or ".." in PurePosixPath(raw_path.replace("\\", "/")).parts
        or ".." in windows.parts
        or any(part.casefold() == ".secrets" for part in windows.parts)
    ):
        raise ValueError("resume_from_checkpoint must be a safe bounded path without traversal")
    if not raw_path.strip():
        return None
    checkpoint = Path(raw_path).absolute()
    if sys.platform == "darwin" and len(checkpoint.parts) > 1 and checkpoint.parts[1] in {"tmp", "var", "etc"}:
        checkpoint = Path("/private").joinpath(*checkpoint.parts[1:])
    for part in (*reversed(checkpoint.parents), checkpoint):
        if part.name.casefold() == ".secrets":
            raise ValueError("resume_from_checkpoint must not access .secrets")
        try:
            metadata = part.lstat()
        except FileNotFoundError:
            if best_effort:
                return None
            raise ValueError("resume_from_checkpoint must point to an existing checkpoint directory") from None
        except OSError:
            raise ValueError("resume_from_checkpoint could not be checked") from None
        if not stat.S_ISDIR(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & 0x400:
            raise ValueError("resume_from_checkpoint must be a directory with no symlink or reparse points")
    manifest_file = checkpoint / "checkpoint_manifest.json"
    if manifest_file.exists():
        if manifest_file.is_symlink():
            raise ValueError("checkpoint_manifest.json must not be a symlink")
        try:
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable checkpoint_manifest.json: {exc}") from exc
        if not isinstance(manifest_data, dict):
            raise ValueError("checkpoint_manifest.json must be a JSON object")
        for cfg_key, manifest_key in (
            ("base_model", "base_model"),
            ("dataset_sha256", "dataset_digest"),
            ("effective_settings_digest", "effective_settings_digest"),
        ):
            expected_val = str(CONFIG.get(cfg_key) or "").strip()
            actual_val = str(manifest_data.get(manifest_key) or "").strip()
            if expected_val and actual_val and expected_val != actual_val:
                raise ValueError(
                    f"Checkpoint {manifest_key} mismatch: expected {expected_val!r}, got {actual_val!r}"
                )
    return str(checkpoint)'''


def _render_preference_loader() -> str:
    return '''def _preference_messages(value, default_role: str) -> list[dict[str, str]]:
    if isinstance(value, str):
        return [{"role": default_role, "content": value.strip()}] if value.strip() else []
    if not isinstance(value, list):
        return []
    messages = []
    for message in value:
        if not isinstance(message, dict):
            return []
        role = message.get("role", default_role)
        content = message.get("content")
        if not isinstance(role, str) or not role.strip() or not isinstance(content, str) or not content.strip():
            return []
        messages.append({"role": role.strip(), "content": content.strip()})
    return messages


def _reject_json_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def load_preference_records(path: str) -> list[dict[str, list[dict[str, str]]]]:
    records = []
    max_line_bytes = 1024 * 1024
    with open(path, "rb") as handle:
        lines = iter(lambda: handle.readline(max_line_bytes + 1), b"")
        for row_number, line in enumerate(lines, start=1):
            if len(line) > max_line_bytes:
                raise ValueError(f"Preference JSONL line {row_number} exceeds the byte limit")
            if not line.strip():
                continue
            try:
                row = json.loads(
                    line.decode("utf-8"), parse_constant=_reject_json_constant,
                    object_pairs_hook=_unique_json_object,
                )
            except ValueError as exc:
                raise ValueError(f"Invalid preference JSONL at line {row_number}") from exc
            if not isinstance(row, dict):
                continue
            prompt = _preference_messages(row.get("prompt"), "user")
            chosen = _preference_messages(row.get("chosen"), "assistant") or _preference_messages(
                row.get("positive_response"), "assistant"
            )
            rejected = _preference_messages(row.get("rejected"), "assistant") or _preference_messages(
                row.get("negative_response"), "assistant"
            )
            if prompt and chosen and rejected and chosen != rejected:
                records.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return records


def _format_preference_record(tokenizer, record):
    if getattr(tokenizer, "chat_template", None):
        messages = record["prompt"]
        chosen = _safe_apply_chat_template(tokenizer, messages + record["chosen"])
        rejected = _safe_apply_chat_template(tokenizer, messages + record["rejected"])
        for add_generation_prompt in (True, False):
            prompt = _safe_apply_chat_template(tokenizer, messages, add_generation_prompt=add_generation_prompt)
            if prompt and chosen.startswith(prompt) and rejected.startswith(prompt):
                chosen_suffix = chosen[len(prompt):].rstrip()
                rejected_suffix = rejected[len(prompt):].rstrip()
                if chosen_suffix and rejected_suffix and chosen_suffix != rejected_suffix:
                    return {"prompt": prompt, "chosen": chosen_suffix, "rejected": rejected_suffix}

    def format_messages(messages):
        return "\\n".join(f"{msg['role']}: {msg['content']}" for msg in messages)

    return {
        "prompt": format_messages(record["prompt"]) + "\\n",
        "chosen": format_messages(record["chosen"]),
        "rejected": format_messages(record["rejected"]),
    }'''


def _render_layer_and_dtype_helpers() -> str:
    return '''def _resolve_layers(model):
    candidates = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.extend([getattr(base_model, "model", None), base_model])
    for root in (
        *candidates,
        getattr(model, "model", None),
        getattr(model, "transformer", None),
        getattr(model, "gpt_neox", None),
    ):
        if root is None:
            continue
        for attr in ("layers", "h"):
            cand = getattr(root, attr, None)
            if cand is not None and len(cand) > 0:
                return cand
    raise ValueError("Unsupported CausalLM architecture: no transformer layers found")


def _select_device(torch_mod) -> str:
    pref = str(os.environ.get("DATAFORGE_LOCAL_DEVICE") or "auto").strip().lower()
    cuda_ok = bool(torch_mod.cuda.is_available())
    mps_mod = getattr(getattr(torch_mod, "backends", None), "mps", None)
    mps_ok = bool(mps_mod is not None and callable(getattr(mps_mod, "is_available", None)) and mps_mod.is_available())
    if pref == "cuda" and cuda_ok:
        return "cuda"
    if pref == "mps" and mps_ok:
        return "mps"
    if pref == "cpu":
        return "cpu"
    if cuda_ok:
        return "cuda"
    if mps_ok:
        return "mps"
    return "cpu"


def _select_torch_dtype(torch_mod, device: str | None = None):
    dev = device or _select_device(torch_mod)
    if dev == "cuda":
        if torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16
        return torch_mod.float16
    if dev == "mps":
        return torch_mod.float16
    return torch_mod.float32


def _hf_load_kwargs(*, use_safetensors: bool = False, extra: dict | None = None) -> dict:
    kwargs: dict[str, object] = {"trust_remote_code": False}
    rev = str(CONFIG.get("model_revision") or "").strip()
    if rev:
        kwargs["revision"] = rev
    if use_safetensors:
        kwargs["use_safetensors"] = True
    if extra:
        kwargs.update(extra)
    return kwargs


def _safe_apply_chat_template(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    import re as _re

    tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tmpl, str) and tmpl.strip():
        if _re.search(
            r"__(?:class|mro|subclasses|globals|builtins|import|init|dict|code)__|\\|\\s*attr\\s*\\(|\\b(?:os\\.popen|os\\.system|subprocess\\.\\w+|eval\\s*\\(|exec\\s*\\(|__import__\\s*\\()",
            tmpl,
        ):
            raise RuntimeError("Blocked unsafe chat_template expression (SSTI guard)")
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

            def _raise_exception(msg: str) -> None:
                raise ValueError(msg)

            env.globals["raise_exception"] = _raise_exception
            compiled = env.from_string(tmpl)
            return compiled.render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                bos_token=getattr(tokenizer, "bos_token", "") or "",
                eos_token=getattr(tokenizer, "eos_token", "") or "",
            )
        except ImportError:
            pass
        except Exception:
            pass
    if hasattr(tokenizer, "apply_chat_template") and tmpl:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
    return "\\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}"
        for m in messages
        if isinstance(m, dict)
    )'''


def _render_lisa_callback_helper() -> str:
    return '''def _build_lisa_callback(model, active_layers: int):
    import random
    import re
    from transformers import TrainerCallback

    layer_re = re.compile(r"\\.(?:layers|h|blocks)\\.(\\d+)\\.")
    buckets: dict[int, list[object]] = {}
    for name, param in model.named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        match = layer_re.search(name)
        if match is not None:
            buckets.setdefault(int(match.group(1)), []).append(param)
    sorted_ids = sorted(buckets)
    keep = max(1, min(int(active_layers), len(sorted_ids))) if sorted_ids else 0

    def _activate(step_val: int) -> None:
        if keep <= 0 or keep >= len(sorted_ids):
            return
        rng = random.Random(42 + int(step_val))
        chosen = set(rng.sample(sorted_ids, keep))
        for lid, params in buckets.items():
            req = lid in chosen
            for p in params:
                p.requires_grad = req
                if not req:
                    p.grad = None
        emit("lisa_active_layers", step=int(step_val), layers=sorted(chosen), total_layers=len(sorted_ids))

    class _LisaLayerCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            _activate(0)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            step = int(getattr(state, "global_step", 0) or 0)
            if step > 0 and step % 20 == 0:
                _activate(step)
            return control

    return _LisaLayerCallback()'''
