# src/dataforge_workbench/converter/backends/lora_merge.py
"""LoRA adapter merge backend (LORA_ADAPTER + base_model -> HF_SAFETENSORS).

Strict stdlib-only top-level imports so DataForge's sidecar import tests
(`test_dataforge_imports_only_stdlib`) pass without PyTorch/Transformers/PEFT
installed. Heavy ML libraries are lazily imported only inside execution paths.
"""

from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..base import (
    ConversionCancelledError,
    ConversionError,
    ConverterBackend,
    ConvertRequest,
    ConvertResult,
    ModelFormat,
    ToolchainStatus,
)

ProgressCallback = Callable[[float, str], None]

_TOKENIZER_EXACT_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "sentencepiece.bpe.model",
    "spiece.model",
    "tiktoken.model",
    "chat_template.jinja",
    "chat_template.json",
)

_GENERATION_CONFIG_FILE = "generation_config.json"
_ADAPTER_CONFIG_FILE = "adapter_config.json"

_SUPPORTED_DTYPES: dict[str, str] = {
    "fp16": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "auto": "auto",
}


@dataclass(frozen=True, slots=True)
class _AdapterMetadata:
    adapter_dir: Path
    base_model_ref: str
    peft_type: str
    r: int | None
    lora_alpha: float | int | None
    target_modules: list[str] = field(default_factory=list)


def _pkg_version(dist_name: str) -> str | None:
    """Return installed distribution version without importing the package."""
    if importlib.util.find_spec(dist_name) is None:
        return None
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def _emit_progress(
    progress_cb: ProgressCallback | None,
    fraction: float,
    message: str,
) -> None:
    if progress_cb is None:
        return
    clamped = max(0.0, min(1.0, float(fraction)))
    progress_cb(clamped, message)


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelledError(f"LoRA merge cancelled during: {stage}")


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"Failed to read JSON file '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ConversionError(f"Expected JSON object in '{path}', got {type(data).__name__}.")
    return data


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    tmp_path.replace(path)


def _dir_size_bytes(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    total = 0
    for item in directory.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def _collect_auxiliary_files(source_dir: Path) -> list[Path]:
    """Collect tokenizer*, chat_template*, and generation_config.json files."""
    if not source_dir.is_dir():
        return []
    found: dict[str, Path] = {}
    for name in _TOKENIZER_EXACT_FILES:
        candidate = source_dir / name
        if candidate.is_file():
            found[name] = candidate
    for candidate in source_dir.glob("tokenizer*"):
        if candidate.is_file():
            found[candidate.name] = candidate
    for candidate in source_dir.glob("*chat_template*"):
        if candidate.is_file():
            found[candidate.name] = candidate
    gen_cfg = source_dir / _GENERATION_CONFIG_FILE
    if gen_cfg.is_file():
        found[gen_cfg.name] = gen_cfg
    return [found[k] for k in sorted(found)]


class LoraMergeBackend(ConverterBackend):
    """Merge a PEFT LoRA adapter into a base model and export HF SafeTensors."""

    name: str = "lora_merge"
    supported_pairs: tuple[tuple[ModelFormat, ModelFormat], ...] = (
        (ModelFormat.LORA_ADAPTER, ModelFormat.HF_SAFETENSORS),
    )

    def supports(self, source_format: ModelFormat, target_format: ModelFormat) -> bool:
        return (source_format, target_format) in self.supported_pairs

    def check_toolchain(self) -> ToolchainStatus:
        """Check required ML packages purely via stdlib metadata (no heavy imports)."""
        required = ("torch", "transformers", "peft", "safetensors")
        optional = ("accelerate",)

        versions: dict[str, str] = {}
        missing: list[str] = []

        for pkg in required:
            ver = _pkg_version(pkg)
            if ver is None:
                missing.append(pkg)
            else:
                versions[pkg] = ver

        for pkg in optional:
            ver = _pkg_version(pkg)
            if ver is not None:
                versions[pkg] = ver

        available = len(missing) == 0
        if available:
            summary = "LoRA merge toolchain ready: " + ", ".join(
                f"{k}=={v}" for k, v in versions.items()
            )
        else:
            install_cmd = "pip install " + " ".join(missing)
            summary = (
                f"Missing required packages for LoRA merge: {', '.join(missing)}. "
                f"Install with: `{install_cmd}`"
            )

        return ToolchainStatus(
            backend=self.name,
            available=available,
            missing_packages=missing,
            versions=versions,
            message=summary,
        )

    def _inspect_adapter(
        self,
        adapter_path: Path,
        explicit_base_model: str | Path | None,
    ) -> _AdapterMetadata:
        if not adapter_path.exists():
            raise ConversionError(f"Adapter path does not exist: '{adapter_path}'")
        if not adapter_path.is_dir():
            raise ConversionError(
                f"Expected LoRA adapter directory, got file: '{adapter_path}'"
            )

        cfg_path = adapter_path / _ADAPTER_CONFIG_FILE
        if not cfg_path.is_file():
            raise ConversionError(
                f"Missing '{_ADAPTER_CONFIG_FILE}' in adapter directory '{adapter_path}'."
            )

        cfg = _read_json_file(cfg_path)
        peft_type = str(cfg.get("peft_type", "LORA")).upper()
        if peft_type not in {"LORA", "ADALORA", "LOHA", "LOKR", "OFT", "BOFT", "VERA"}:
            raise ConversionError(
                f"Unsupported PEFT adapter type '{peft_type}' for merge_and_unload."
            )

        base_ref_raw = explicit_base_model or cfg.get("base_model_name_or_path")
        if not base_ref_raw:
            raise ConversionError(
                "No base_model_path provided and 'base_model_name_or_path' is missing "
                f"from '{cfg_path}'."
            )
        base_model_ref = str(base_ref_raw).strip()

        # If base_model_ref looks like a local filesystem path, validate it exists.
        base_path_candidate = Path(base_model_ref)
        if (
            base_path_candidate.is_absolute()
            or base_model_ref.startswith(".")
            or base_path_candidate.exists()
        ):
            if not base_path_candidate.is_dir():
                raise ConversionError(
                    f"Local base_model_path does not exist or is not a directory: '{base_model_ref}'"
                )
            if not (base_path_candidate / "config.json").is_file():
                raise ConversionError(
                    f"Base model directory '{base_model_ref}' is missing 'config.json'."
                )

        target_modules_raw = cfg.get("target_modules")
        if isinstance(target_modules_raw, list):
            target_modules = [str(m) for m in target_modules_raw]
        elif isinstance(target_modules_raw, str):
            target_modules = [target_modules_raw]
        else:
            target_modules = []

        return _AdapterMetadata(
            adapter_dir=adapter_path,
            base_model_ref=base_model_ref,
            peft_type=peft_type,
            r=cfg.get("r"),
            lora_alpha=cfg.get("lora_alpha"),
            target_modules=target_modules,
        )

    def _normalize_dtype_name(self, raw_dtype: str | None) -> str:
        key = (raw_dtype or "auto").strip().lower()
        if key not in _SUPPORTED_DTYPES:
            raise ConversionError(
                f"Unsupported dtype '{raw_dtype}'. Expected one of: fp16, bf16, auto."
            )
        return _SUPPORTED_DTYPES[key]

    def _resolve_torch_dtype(
        self,
        torch_mod: Any,
        dtype_name: str,
        base_model_ref: str,
    ) -> Any:
        if dtype_name == "float16":
            return torch_mod.float16
        if dtype_name == "bfloat16":
            return torch_mod.bfloat16

        # Auto-detect from local base model config.json when available.
        base_cfg_path = Path(base_model_ref) / "config.json"
        if base_cfg_path.is_file():
            try:
                base_cfg = _read_json_file(base_cfg_path)
                cfg_dtype = str(base_cfg.get("torch_dtype", "")).lower()
                if cfg_dtype in {"bfloat16", "bf16"}:
                    return torch_mod.bfloat16
                if cfg_dtype in {"float16", "fp16"}:
                    return torch_mod.float16
            except ConversionError:
                pass

        if torch_mod.cuda.is_available() and torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16
        if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            return torch_mod.float16
        return torch_mod.bfloat16

    def _preserve_auxiliary_artifacts(
        self,
        adapter_dir: Path,
        base_model_ref: str,
        output_dir: Path,
        trust_remote_code: bool,
        transformers_mod: Any,
    ) -> list[str]:
        """Preserve tokenizer*, chat_template, and generation_config.json.

        Precedence: adapter_dir overrides base_model_ref, while missing keys
        (such as chat_template inside tokenizer_config.json) are backfilled
        from base_model_ref so nothing is silently dropped.
        """
        preserved: list[str] = []
        base_dir = Path(base_model_ref) if Path(base_model_ref).is_dir() else None

        # 1. Load & save tokenizer via AutoTokenizer (prefers adapter if it carries tokenizer files).
        adapter_has_tokenizer = any(
            (adapter_dir / name).is_file()
            for name in ("tokenizer_config.json", "tokenizer.json", "tokenizer.model")
        )
        tokenizer_source = str(adapter_dir) if adapter_has_tokenizer else base_model_ref
        try:
            tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
                tokenizer_source,
                trust_remote_code=trust_remote_code,
            )
            tokenizer.save_pretrained(str(output_dir))
        except Exception:
            # Fallback to verbatim file copy below if tokenizer class cannot be instantiated.
            tokenizer = None

        # 2. Copy any extra tokenizer*, chat_template*, generation_config.json files verbatim
        #    (base first, then adapter overrides) so custom jinja templates or SPM files survive.
        sources = [d for d in (base_dir, adapter_dir) if d is not None]
        for src_dir in sources:
            for src_file in _collect_auxiliary_files(src_dir):
                dst_file = output_dir / src_file.name
                # Never overwrite tokenizer_config.json blindly; merge chat_template below.
                if src_file.name == "tokenizer_config.json" and dst_file.is_file():
                    continue
                shutil.copy2(src_file, dst_file)

        # 3. Guarantee chat_template preservation in tokenizer_config.json.
        out_tok_cfg_path = output_dir / "tokenizer_config.json"
        if out_tok_cfg_path.is_file():
            out_tok_cfg = _read_json_file(out_tok_cfg_path)
            if not out_tok_cfg.get("chat_template"):
                for src_dir in (adapter_dir, base_dir):
                    if src_dir is None:
                        continue
                    src_tok_cfg_path = src_dir / "tokenizer_config.json"
                    if src_tok_cfg_path.is_file():
                        src_tok_cfg = _read_json_file(src_tok_cfg_path)
                        if src_tok_cfg.get("chat_template"):
                            out_tok_cfg["chat_template"] = src_tok_cfg["chat_template"]
                            _write_json_file(out_tok_cfg_path, out_tok_cfg)
                            break

        # 4. Guarantee generation_config.json exists if available from adapter or base model.
        out_gen_cfg_path = output_dir / _GENERATION_CONFIG_FILE
        if not out_gen_cfg_path.is_file():
            for src_ref in (str(adapter_dir), base_model_ref):
                try:
                    gen_cfg = transformers_mod.GenerationConfig.from_pretrained(
                        src_ref,
                        trust_remote_code=trust_remote_code,
                    )
                    gen_cfg.save_pretrained(str(output_dir))
                    break
                except Exception:
                    continue

        for artifact in _collect_auxiliary_files(output_dir):
            preserved.append(artifact.name)
        return preserved

    def convert(
        self,
        request: ConvertRequest,
        *,
        dry_run: bool | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> ConvertResult:
        t0 = time.monotonic()

        if not self.supports(request.source_format, request.target_format):
            raise ConversionError(
                f"{self.name} does not support {request.source_format} -> {request.target_format}."
            )

        effective_dry_run = (
            bool(dry_run)
            if dry_run is not None
            else bool(getattr(request, "dry_run", False))
        )
        effective_cancel = cancel_event or getattr(request, "cancel_event", None)
        effective_progress = progress_cb or getattr(request, "progress_cb", None)

        options: dict[str, Any] = dict(getattr(request, "options", None) or {})
        explicit_base = getattr(request, "base_model_path", None) or options.get("base_model_path")
        dtype_name = self._normalize_dtype_name(options.get("dtype"))
        device_map = str(options.get("device_map", "cpu"))
        max_shard_size = str(options.get("max_shard_size", "5GB"))
        safe_merge = bool(options.get("safe_merge", True))
        trust_remote_code = bool(options.get("trust_remote_code", False))

        adapter_path = Path(request.source_path).expanduser().resolve()
        output_path = Path(request.output_path).expanduser().resolve()

        _emit_progress(effective_progress, 0.05, "Inspecting LoRA adapter and toolchain")
        _check_cancelled(effective_cancel, "validation")

        toolchain = self.check_toolchain()
        meta = self._inspect_adapter(adapter_path, explicit_base)

        base_dir = Path(meta.base_model_ref) if Path(meta.base_model_ref).is_dir() else None
        planned_artifacts = sorted(
            {
                p.name
                for src in (base_dir, adapter_path)
                if src is not None
                for p in _collect_auxiliary_files(src)
            }
        )

        plan_metadata: dict[str, Any] = {
            "backend": self.name,
            "adapter_path": str(meta.adapter_dir),
            "base_model_path": meta.base_model_ref,
            "output_path": str(output_path),
            "peft_type": meta.peft_type,
            "lora_r": meta.r,
            "lora_alpha": meta.lora_alpha,
            "target_modules": meta.target_modules,
            "dtype": dtype_name,
            "device_map": device_map,
            "max_shard_size": max_shard_size,
            "safe_merge": safe_merge,
            "planned_auxiliary_files": planned_artifacts,
            "toolchain": {
                "available": toolchain.available,
                "missing_packages": toolchain.missing_packages,
                "versions": toolchain.versions,
            },
        }

        if effective_dry_run:
            _emit_progress(effective_progress, 1.0, "Dry-run validation complete")
            return ConvertResult(
                success=toolchain.available,
                status="dry_run",
                output_path=output_path,
                source_format=request.source_format,
                target_format=request.target_format,
                duration_seconds=round(time.monotonic() - t0, 3),
                output_size_bytes=0,
                message=(
                    f"Dry run OK: will merge {meta.peft_type} adapter into '{meta.base_model_ref}' "
                    f"({dtype_name}) -> '{output_path}'."
                    if toolchain.available
                    else toolchain.message
                ),
                metadata=plan_metadata,
            )

        if not toolchain.available:
            raise ConversionError(toolchain.message)

        # Lazy imports of heavy ML dependencies strictly inside execution path.
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
            from peft import PeftModel
        except ImportError as exc:
            raise ConversionError(
                f"Failed to import LoRA merge dependencies: {exc}. "
                "Install with: `pip install torch transformers peft safetensors`"
            ) from exc

        base_model: Any = None
        peft_model: Any = None
        merged_model: Any = None
        staging_dir = output_path.parent / f".{output_path.name}.merging_{int(time.time())}"

        try:
            _check_cancelled(effective_cancel, "dtype resolution")
            torch_dtype = self._resolve_torch_dtype(torch, dtype_name, meta.base_model_ref)
            resolved_dtype_str = str(torch_dtype).replace("torch.", "")

            _emit_progress(
                effective_progress,
                0.15,
                f"Loading base model ({resolved_dtype_str}) on {device_map}",
            )
            _check_cancelled(effective_cancel, "base model load")

            load_kwargs: dict[str, Any] = {
                "torch_dtype": torch_dtype,
                "low_cpu_mem_usage": True,
                "trust_remote_code": trust_remote_code,
            }
            if device_map and device_map != "cpu":
                load_kwargs["device_map"] = device_map

            base_model = transformers.AutoModelForCausalLM.from_pretrained(
                meta.base_model_ref,
                **load_kwargs,
            )

            _emit_progress(effective_progress, 0.45, "Attaching LoRA adapter")
            _check_cancelled(effective_cancel, "adapter attach")

            peft_model = PeftModel.from_pretrained(
                base_model,
                str(meta.adapter_dir),
                is_trainable=False,
            )

            _emit_progress(effective_progress, 0.60, "Merging LoRA weights into base model")
            _check_cancelled(effective_cancel, "merge_and_unload")

            merged_model = peft_model.merge_and_unload(
                progressbar=False,
                safe_merge=safe_merge,
            )
            # Release PEFT wrapper reference before serialization.
            peft_model = None
            base_model = None
            gc.collect()

            _emit_progress(effective_progress, 0.75, "Saving merged HF SafeTensors shards")
            _check_cancelled(effective_cancel, "save_pretrained")

            staging_dir.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(
                str(staging_dir),
                safe_serialization=True,
                max_shard_size=max_shard_size,
            )

            _emit_progress(
                effective_progress,
                0.90,
                "Preserving tokenizer, chat_template, and generation_config.json",
            )
            _check_cancelled(effective_cancel, "auxiliary artifact preservation")

            preserved_files = self._preserve_auxiliary_artifacts(
                adapter_dir=meta.adapter_dir,
                base_model_ref=meta.base_model_ref,
                output_dir=staging_dir,
                trust_remote_code=trust_remote_code,
                transformers_mod=transformers,
            )

            _check_cancelled(effective_cancel, "finalizing output directory")
            if output_path.exists():
                shutil.rmtree(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            staging_dir.replace(output_path)

            size_bytes = _dir_size_bytes(output_path)
            plan_metadata["resolved_dtype"] = resolved_dtype_str
            plan_metadata["preserved_auxiliary_files"] = preserved_files

            _emit_progress(effective_progress, 1.0, "LoRA merge completed")
            return ConvertResult(
                success=True,
                status="completed",
                output_path=output_path,
                source_format=request.source_format,
                target_format=request.target_format,
                duration_seconds=round(time.monotonic() - t0, 3),
                output_size_bytes=size_bytes,
                message=(
                    f"Merged {meta.peft_type} adapter into '{output_path}' "
                    f"({resolved_dtype_str}, {len(preserved_files)} tokenizer/config files preserved)."
                ),
                metadata=plan_metadata,
            )

        except ConversionCancelledError:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        except ConversionError:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise ConversionError(f"LoRA merge failed: {exc}") from exc
        finally:
            del merged_model, peft_model, base_model
            gc.collect()
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
            except Exception:
                pass