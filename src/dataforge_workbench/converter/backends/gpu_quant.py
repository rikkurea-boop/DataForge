# src/dataforge_workbench/converter/backends/gpu_quant.py
"""GPU quantization backend (HF_SAFETENSORS -> GPU_INT8 / GPU_NF4 / GPU_FP8).

Supports:
- GPU_INT8 : BitsAndBytes LLM.int8() (CUDA) or TorchAO int8_weight_only (CUDA/MPS/CPU)
- GPU_NF4  : BitsAndBytes NF4 4-bit (CUDA) or TorchAO int4_weight_only (CUDA/MPS/CPU)
- GPU_FP8  : TorchAO E4M3 dynamic activation + weight quantization (NVIDIA Ada/Hopper SM >= 8.9)

Strict stdlib-only top-level imports; all ML frameworks are lazily imported
inside runtime methods.
"""

from __future__ import annotations

import gc
import importlib.metadata
import importlib.util
import json
import shutil
import threading
import time
from dataclasses import dataclass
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

_AUXILIARY_FILES: tuple[str, ...] = (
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
    "generation_config.json",
)

_FP8_MIN_SM: tuple[int, int] = (8, 9)  # NVIDIA Ada Lovelace (8.9) / Hopper (9.0+)


@dataclass(frozen=True, slots=True)
class _HardwareProbe:
    device: str  # "cuda" | "mps" | "cpu"
    cuda_available: bool
    mps_available: bool
    cuda_sm: tuple[int, int] | None
    cuda_device_name: str | None


def _pkg_version(dist_name: str) -> str | None:
    """Return distribution version without importing the module."""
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
        raise ConversionCancelledError(f"GPU quantization cancelled during: {stage}")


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


def _copy_auxiliary_files(source_dir: Path, output_dir: Path) -> list[str]:
    """Copy tokenizer*, chat_template*, and generation_config.json to output_dir."""
    copied: list[str] = []
    if not source_dir.is_dir():
        return copied

    candidates: dict[str, Path] = {}
    for name in _AUXILIARY_FILES:
        p = source_dir / name
        if p.is_file():
            candidates[name] = p
    for p in source_dir.glob("tokenizer*"):
        if p.is_file():
            candidates[p.name] = p
    for p in source_dir.glob("*chat_template*"):
        if p.is_file():
            candidates[p.name] = p

    for name in sorted(candidates):
        dst = output_dir / name
        if not dst.exists():
            shutil.copy2(candidates[name], dst)
        copied.append(name)
    return copied


def _probe_hardware(torch_mod: Any) -> _HardwareProbe:
    cuda_available = bool(torch_mod.cuda.is_available())
    mps_available = bool(
        hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available()
    )
    cuda_sm: tuple[int, int] | None = None
    cuda_name: str | None = None

    if cuda_available:
        try:
            major, minor = torch_mod.cuda.get_device_capability(0)
            cuda_sm = (int(major), int(minor))
            cuda_name = str(torch_mod.cuda.get_device_name(0))
        except Exception:
            cuda_sm = None
        device = "cuda"
    elif mps_available:
        device = "mps"
    else:
        device = "cpu"

    return _HardwareProbe(
        device=device,
        cuda_available=cuda_available,
        mps_available=mps_available,
        cuda_sm=cuda_sm,
        cuda_device_name=cuda_name,
    )


class GpuQuantBackend(ConverterBackend):
    """Quantize HF SafeTensors models to GPU_INT8, GPU_NF4, or GPU_FP8."""

    name: str = "gpu_quant"
    supported_pairs: tuple[tuple[ModelFormat, ModelFormat], ...] = (
        (ModelFormat.HF_SAFETENSORS, ModelFormat.GPU_INT8),
        (ModelFormat.HF_SAFETENSORS, ModelFormat.GPU_NF4),
        (ModelFormat.HF_SAFETENSORS, ModelFormat.GPU_FP8),
    )

    def supports(self, source_format: ModelFormat, target_format: ModelFormat) -> bool:
        return (source_format, target_format) in self.supported_pairs

    def check_toolchain(self) -> ToolchainStatus:
        """Inspect installed quantization packages without importing them."""
        core_required = ("torch", "transformers", "safetensors")
        engines = ("torchao", "bitsandbytes")
        optional = ("accelerate",)

        versions: dict[str, str] = {}
        missing_core: list[str] = []

        for pkg in core_required:
            ver = _pkg_version(pkg)
            if ver is None:
                missing_core.append(pkg)
            else:
                versions[pkg] = ver

        available_engines: list[str] = []
        for eng in engines:
            ver = _pkg_version(eng)
            if ver is not None:
                versions[eng] = ver
                available_engines.append(eng)

        for pkg in optional:
            ver = _pkg_version(pkg)
            if ver is not None:
                versions[pkg] = ver

        missing = list(missing_core)
        if not available_engines:
            missing.append("torchao|bitsandbytes")

        available = len(missing_core) == 0 and len(available_engines) > 0

        if available:
            summary = (
                f"GPU quantization toolchain ready (engines: {', '.join(available_engines)}): "
                + ", ".join(f"{k}=={v}" for k, v in versions.items())
            )
        else:
            hints: list[str] = []
            if missing_core:
                hints.append(f"pip install {' '.join(missing_core)}")
            if not available_engines:
                hints.append("pip install torchao  # CUDA/MPS/CPU (or `pip install bitsandbytes` on CUDA)")
            summary = (
                f"Missing required packages for GPU quantization: {', '.join(missing)}. "
                f"Install with: {'; '.join(hints)}"
            )

        return ToolchainStatus(
            backend=self.name,
            available=available,
            missing_packages=missing,
            versions=versions,
            message=summary,
        )

    def _select_engine(
        self,
        target_format: ModelFormat,
        preferred_engine: str,
        has_torchao: bool,
        has_bnb: bool,
        hw: _HardwareProbe | None,
    ) -> str:
        """Select the best quantization engine for the target format and hardware."""
        pref = preferred_engine.strip().lower()
        if pref not in {"auto", "torchao", "bitsandbytes"}:
            raise ConversionError(
                f"Unsupported quantization engine '{preferred_engine}'. "
                "Expected 'auto', 'torchao', or 'bitsandbytes'."
            )

        if target_format == ModelFormat.GPU_FP8:
            if pref == "bitsandbytes":
                raise ConversionError(
                    "GPU_FP8 (E4M3 dynamic) requires 'torchao', not 'bitsandbytes'."
                )
            if not has_torchao:
                raise ConversionError(
                    "GPU_FP8 requires 'torchao' (not installed). Install with: `pip install torchao`"
                )
            return "torchao"

        # GPU_INT8 and GPU_NF4
        if pref == "torchao":
            if not has_torchao:
                raise ConversionError(
                    "Engine 'torchao' was requested but is not installed. "
                    "Install with: `pip install torchao`"
                )
            return "torchao"

        if pref == "bitsandbytes":
            if not has_bnb:
                raise ConversionError(
                    "Engine 'bitsandbytes' was requested but is not installed. "
                    "Install with: `pip install bitsandbytes`"
                )
            if hw is not None and not hw.cuda_available:
                raise ConversionError(
                    "Engine 'bitsandbytes' requires a CUDA GPU, but no CUDA device is available. "
                    "Use engine='torchao' (or 'auto') for MPS/CPU."
                )
            return "bitsandbytes"

        # Automatic selection:
        # - On CUDA: prefer bitsandbytes for standard LLM.int8 / NF4 compatibility, else torchao.
        # - On MPS/CPU (or dry-run without CUDA probe): prefer torchao because it runs everywhere.
        if hw is not None:
            if hw.cuda_available:
                if has_bnb:
                    return "bitsandbytes"
                if has_torchao:
                    return "torchao"
            else:
                if has_torchao:
                    return "torchao"
                if has_bnb:
                    raise ConversionError(
                        "Only 'bitsandbytes' is installed, which requires CUDA, but this machine "
                        f"is running on '{hw.device}'. Install 'torchao' for {hw.device} quantization: "
                        "`pip install torchao`"
                    )
        else:
            # Dry-run static selection (without importing torch).
            if has_torchao:
                return "torchao"
            if has_bnb:
                return "bitsandbytes"

        raise ConversionError(
            "Neither 'torchao' nor 'bitsandbytes' is installed. "
            "Install `pip install torchao` (CUDA/MPS/CPU) or `pip install bitsandbytes` (CUDA)."
        )

    def _build_torchao_spec(
        self,
        target_format: ModelFormat,
        options: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Construct a TorchAO quant config object + canonical quantization_config metadata."""
        tao_q = importlib.import_module("torchao.quantization")

        group_size = int(options.get("group_size", 128))

        if target_format == ModelFormat.GPU_INT8:
            if hasattr(tao_q, "Int8WeightOnlyConfig"):
                ao_cfg = tao_q.Int8WeightOnlyConfig()
            elif hasattr(tao_q, "int8_weight_only"):
                ao_cfg = tao_q.int8_weight_only()
            else:
                raise ConversionError(
                    "Installed 'torchao' does not expose Int8WeightOnlyConfig or int8_weight_only."
                )
            meta = {
                "quant_method": "torchao",
                "quant_type": "int8_weight_only",
                "bits": 8,
                "engine": "torchao",
            }
            return ao_cfg, meta

        if target_format == ModelFormat.GPU_NF4:
            if hasattr(tao_q, "Int4WeightOnlyConfig"):
                ao_cfg = tao_q.Int4WeightOnlyConfig(group_size=group_size)
            elif hasattr(tao_q, "int4_weight_only"):
                ao_cfg = tao_q.int4_weight_only(group_size=group_size)
            else:
                raise ConversionError(
                    "Installed 'torchao' does not expose Int4WeightOnlyConfig or int4_weight_only."
                )
            meta = {
                "quant_method": "torchao",
                "quant_type": "int4_weight_only",
                "bits": 4,
                "group_size": group_size,
                "engine": "torchao",
            }
            return ao_cfg, meta

        if target_format == ModelFormat.GPU_FP8:
            if hasattr(tao_q, "Float8DynamicActivationFloat8WeightConfig"):
                ao_cfg = tao_q.Float8DynamicActivationFloat8WeightConfig()
            elif hasattr(tao_q, "float8_dynamic_activation_float8_weight"):
                ao_cfg = tao_q.float8_dynamic_activation_float8_weight()
            else:
                raise ConversionError(
                    "Installed 'torchao' does not expose Float8DynamicActivationFloat8WeightConfig "
                    "or float8_dynamic_activation_float8_weight."
                )
            meta = {
                "quant_method": "torchao",
                "quant_type": "float8_dynamic_activation_float8_weight",
                "activation_dtype": "float8_e4m3fn",
                "weight_dtype": "float8_e4m3fn",
                "bits": 8,
                "engine": "torchao",
            }
            return ao_cfg, meta

        raise ConversionError(f"Unsupported target format for TorchAO: {target_format}")

    def _build_bnb_config(
        self,
        target_format: ModelFormat,
        options: dict[str, Any],
        torch_mod: Any,
        transformers_mod: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Construct a Transformers BitsAndBytesConfig + metadata."""
        bnb_cls = getattr(transformers_mod, "BitsAndBytesConfig", None)
        if bnb_cls is None:
            raise ConversionError(
                "Installed 'transformers' does not expose BitsAndBytesConfig. "
                "Upgrade with: `pip install -U transformers bitsandbytes`"
            )

        if target_format == ModelFormat.GPU_INT8:
            threshold = float(options.get("llm_int8_threshold", 6.0))
            has_fp16_weight = bool(options.get("llm_int8_has_fp16_weight", False))
            bnb_cfg = bnb_cls(
                load_in_8bit=True,
                llm_int8_threshold=threshold,
                llm_int8_has_fp16_weight=has_fp16_weight,
            )
            meta = {
                "quant_method": "bitsandbytes",
                "load_in_8bit": True,
                "llm_int8_threshold": threshold,
                "llm_int8_has_fp16_weight": has_fp16_weight,
                "bits": 8,
                "engine": "bitsandbytes",
            }
            return bnb_cfg, meta

        if target_format == ModelFormat.GPU_NF4:
            double_quant = bool(options.get("double_quant", True))
            compute_dtype_name = str(options.get("compute_dtype", "auto")).lower()
            if compute_dtype_name in {"bf16", "bfloat16"}:
                compute_dtype = torch_mod.bfloat16
            elif compute_dtype_name in {"fp16", "float16"}:
                compute_dtype = torch_mod.float16
            else:
                compute_dtype = (
                    torch_mod.bfloat16
                    if torch_mod.cuda.is_available() and torch_mod.cuda.is_bf16_supported()
                    else torch_mod.float16
                )

            bnb_cfg = bnb_cls(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            meta = {
                "quant_method": "bitsandbytes",
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": double_quant,
                "bnb_4bit_compute_dtype": str(compute_dtype).replace("torch.", ""),
                "bits": 4,
                "engine": "bitsandbytes",
            }
            return bnb_cfg, meta

        raise ConversionError(f"Unsupported target format for BitsAndBytes: {target_format}")

    def _ensure_quantization_config_in_json(
        self,
        output_dir: Path,
        quant_meta: dict[str, Any],
    ) -> dict[str, Any]:
        """Guarantee output config.json contains a valid quantization_config block."""
        cfg_path = output_dir / "config.json"
        if not cfg_path.is_file():
            raise ConversionError(
                f"Quantized model save did not produce '{cfg_path}'."
            )
        cfg = _read_json_file(cfg_path)
        existing_qcfg = cfg.get("quantization_config")
        if not isinstance(existing_qcfg, dict) or not existing_qcfg:
            cfg["quantization_config"] = dict(quant_meta)
            _write_json_file(cfg_path, cfg)
        return cfg["quantization_config"]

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
        preferred_engine = str(options.get("engine", "auto"))
        max_shard_size = str(options.get("max_shard_size", "5GB"))
        trust_remote_code = bool(options.get("trust_remote_code", False))
        allow_emulated_fp8 = bool(options.get("allow_emulated_fp8", False))

        source_path = Path(request.source_path).expanduser().resolve()
        output_path = Path(request.output_path).expanduser().resolve()

        _emit_progress(effective_progress, 0.05, "Validating source model and toolchain")
        _check_cancelled(effective_cancel, "validation")

        if not source_path.is_dir():
            raise ConversionError(
                f"Source HF SafeTensors directory does not exist: '{source_path}'"
            )
        if not (source_path / "config.json").is_file():
            raise ConversionError(
                f"Source directory '{source_path}' is missing 'config.json'."
            )
        has_safetensors = any(source_path.glob("*.safetensors"))
        if not has_safetensors:
            raise ConversionError(
                f"No '*.safetensors' weight files found in '{source_path}'."
            )

        toolchain = self.check_toolchain()
        has_torchao = "torchao" in toolchain.versions
        has_bnb = "bitsandbytes" in toolchain.versions

        if effective_dry_run:
            selected_engine: str | None = None
            engine_note = toolchain.message
            if toolchain.available:
                try:
                    selected_engine = self._select_engine(
                        target_format=request.target_format,
                        preferred_engine=preferred_engine,
                        has_torchao=has_torchao,
                        has_bnb=has_bnb,
                        hw=None,
                    )
                    engine_note = (
                        f"Dry run OK: will quantize '{source_path}' -> '{output_path}' "
                        f"as {request.target_format.value} using engine '{selected_engine}'."
                    )
                except ConversionError as exc:
                    engine_note = str(exc)

            _emit_progress(effective_progress, 1.0, "Dry-run validation complete")
            return ConvertResult(
                success=toolchain.available and selected_engine is not None,
                status="dry_run",
                output_path=output_path,
                source_format=request.source_format,
                target_format=request.target_format,
                duration_seconds=round(time.monotonic() - t0, 3),
                output_size_bytes=0,
                message=engine_note,
                metadata={
                    "backend": self.name,
                    "source_path": str(source_path),
                    "output_path": str(output_path),
                    "target_format": request.target_format.value,
                    "preferred_engine": preferred_engine,
                    "selected_engine": selected_engine,
                    "toolchain": {
                        "available": toolchain.available,
                        "missing_packages": toolchain.missing_packages,
                        "versions": toolchain.versions,
                    },
                },
            )

        if not toolchain.available:
            raise ConversionError(toolchain.message)

        # Lazy imports strictly inside execution path.
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise ConversionError(
                f"Missing required runtime packages ({exc}). "
                "Install with: `pip install torch transformers safetensors`"
            ) from exc

        hw = _probe_hardware(torch)
        engine = self._select_engine(
            target_format=request.target_format,
            preferred_engine=preferred_engine,
            has_torchao=has_torchao,
            has_bnb=has_bnb,
            hw=hw,
        )

        # Hardware gate for native E4M3 FP8 (Ada SM 8.9 / Hopper SM 9.0+).
        if request.target_format == ModelFormat.GPU_FP8 and not allow_emulated_fp8:
            if not hw.cuda_available or hw.cuda_sm is None or hw.cuda_sm < _FP8_MIN_SM:
                detected = (
                    f"{hw.cuda_device_name} (SM {hw.cuda_sm[0]}.{hw.cuda_sm[1]})"
                    if hw.cuda_available and hw.cuda_sm is not None
                    else hw.device
                )
                raise ConversionError(
                    f"GPU_FP8 (E4M3 dynamic) requires NVIDIA Ada/Hopper GPU (SM >= 8.9), "
                    f"detected '{detected}'. Pass options={{'allow_emulated_fp8': True}} "
                    "to force export on unsupported hardware."
                )

        model: Any = None
        staging_dir = output_path.parent / f".{output_path.name}.quantizing_{int(time.time())}"

        try:
            _emit_progress(
                effective_progress,
                0.15,
                f"Preparing {request.target_format.value} quantization via {engine} on {hw.device}",
            )
            _check_cancelled(effective_cancel, "quantization config setup")

            quant_meta: dict[str, Any]

            if engine == "bitsandbytes":
                try:
                    _bnb = importlib.import_module("bitsandbytes")  # noqa: F841
                except ImportError as exc:
                    raise ConversionError(
                        f"Failed to import bitsandbytes: {exc}. Install with: `pip install bitsandbytes`"
                    ) from exc

                bnb_cfg, quant_meta = self._build_bnb_config(
                    target_format=request.target_format,
                    options=options,
                    torch_mod=torch,
                    transformers_mod=transformers,
                )

                _emit_progress(
                    effective_progress,
                    0.35,
                    f"Loading and quantizing model with BitsAndBytes ({request.target_format.value})",
                )
                _check_cancelled(effective_cancel, "bitsandbytes load")

                model = transformers.AutoModelForCausalLM.from_pretrained(
                    str(source_path),
                    quantization_config=bnb_cfg,
                    device_map=options.get("device_map", "auto"),
                    low_cpu_mem_usage=True,
                    trust_remote_code=trust_remote_code,
                )

            else:
                # TorchAO engine (CUDA / MPS / CPU)
                try:
                    _torchao = importlib.import_module("torchao")  # noqa: F841
                    from torchao.quantization import quantize_
                except ImportError as exc:
                    raise ConversionError(
                        f"Failed to import torchao: {exc}. Install with: `pip install torchao`"
                    ) from exc

                ao_cfg, quant_meta = self._build_torchao_spec(
                    target_format=request.target_format,
                    options=options,
                )

                torch_dtype = (
                    torch.bfloat16
                    if (hw.cuda_available and torch.cuda.is_bf16_supported())
                    or hw.device == "cpu"
                    else torch.float16
                )

                torchao_hf_cls = getattr(transformers, "TorchAoConfig", None)
                use_hf_torchao = torchao_hf_cls is not None and bool(
                    options.get("use_transformers_torchao_config", True)
                )

                _emit_progress(
                    effective_progress,
                    0.35,
                    f"Loading and quantizing model with TorchAO ({quant_meta['quant_type']})",
                )
                _check_cancelled(effective_cancel, "torchao load")

                if use_hf_torchao:
                    try:
                        hf_qcfg = torchao_hf_cls(quant_type=ao_cfg)
                        model = transformers.AutoModelForCausalLM.from_pretrained(
                            str(source_path),
                            torch_dtype=torch_dtype,
                            quantization_config=hf_qcfg,
                            device_map=options.get("device_map", hw.device),
                            low_cpu_mem_usage=True,
                            trust_remote_code=trust_remote_code,
                        )
                    except TypeError:
                        # Fallback for older transformers/torchao pairs: load then quantize_ in-place.
                        use_hf_torchao = False

                if not use_hf_torchao:
                    model = transformers.AutoModelForCausalLM.from_pretrained(
                        str(source_path),
                        torch_dtype=torch_dtype,
                        low_cpu_mem_usage=True,
                        trust_remote_code=trust_remote_code,
                    )
                    if hw.device in {"cuda", "mps"}:
                        model = model.to(hw.device)
                    _emit_progress(
                        effective_progress,
                        0.55,
                        f"Applying TorchAO {quant_meta['quant_type']} in-place",
                    )
                    _check_cancelled(effective_cancel, "torchao quantize_")
                    quantize_(model, ao_cfg)

            _emit_progress(
                effective_progress,
                0.75,
                "Serializing pre-quantized SafeTensors and config.json",
            )
            _check_cancelled(effective_cancel, "save_pretrained")

            staging_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(
                str(staging_dir),
                safe_serialization=True,
                max_shard_size=max_shard_size,
            )

            verified_qcfg = self._ensure_quantization_config_in_json(
                output_dir=staging_dir,
                quant_meta=quant_meta,
            )

            _emit_progress(
                effective_progress,
                0.90,
                "Preserving tokenizer, chat_template, and generation_config.json",
            )
            _check_cancelled(effective_cancel, "auxiliary file copy")

            copied_aux = _copy_auxiliary_files(source_path, staging_dir)

            _check_cancelled(effective_cancel, "finalizing output directory")
            if output_path.exists():
                shutil.rmtree(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            staging_dir.replace(output_path)

            size_bytes = _dir_size_bytes(output_path)
            _emit_progress(effective_progress, 1.0, "GPU quantization completed")

            return ConvertResult(
                success=True,
                status="completed",
                output_path=output_path,
                source_format=request.source_format,
                target_format=request.target_format,
                duration_seconds=round(time.monotonic() - t0, 3),
                output_size_bytes=size_bytes,
                message=(
                    f"Quantized '{source_path.name}' to {request.target_format.value} "
                    f"using {engine} on {hw.device} -> '{output_path}'."
                ),
                metadata={
                    "backend": self.name,
                    "engine": engine,
                    "device": hw.device,
                    "cuda_sm": f"{hw.cuda_sm[0]}.{hw.cuda_sm[1]}" if hw.cuda_sm else None,
                    "quantization_config": verified_qcfg,
                    "preserved_auxiliary_files": copied_aux,
                },
            )

        except ConversionCancelledError:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        except ConversionError:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise ConversionError(f"GPU quantization failed ({engine}): {exc}") from exc
        finally:
            del model
            gc.collect()
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
            except Exception:
                pass