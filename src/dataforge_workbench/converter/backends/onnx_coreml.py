"""ONNX & Apple CoreML (.mlpackage) export and quantization backend for DataForge.

Supports:
- ONNX export via ``optimum-cli`` (zero-root discovery) + optional dynamic INT8
  quantization via ``onnxruntime.quantization.quantize_dynamic``:
  ``fp32``, ``fp16``, ``int8``.
- Apple CoreML (``.mlpackage``) export via ``coremltools`` on macOS / Apple Silicon:
  ``fp16``, ``int8`` (linear symmetric weight quantization),
  ``palettized_4bit`` (4-bit k-means palettization).

Strict stdlib-only (+ internal ``dataforge_workbench``) top-level imports; heavy
optional ML dependencies are lazily imported inside runtime execution paths.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import logging
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..base import (
    ConversionCancelledError,
    ConversionError,
    ConverterBackend,
    ConvertRequest,
    ModelFormat,
    ModelInspection,
    TargetFormat,
    ToolchainStatus,
    atomic_output_dir,
    safe_atomic_move,
)
from ..models import ConversionResult, PreflightIssue, PreflightReport

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]

ONNX_SUPPORTED_QUANTIZATIONS: tuple[str, ...] = ("fp32", "fp16", "int8")
COREML_SUPPORTED_QUANTIZATIONS: tuple[str, ...] = ("fp16", "int8", "palettized_4bit")

_ONNX_INPUT_FORMATS: frozenset[ModelFormat] = frozenset(
    {
        ModelFormat.HF_SAFETENSORS,
        ModelFormat.SAFETENSORS,
        ModelFormat.PYTORCH_BIN,
    }
)
_COREML_INPUT_FORMATS: frozenset[ModelFormat] = frozenset(
    {
        ModelFormat.HF_SAFETENSORS,
        ModelFormat.SAFETENSORS,
        ModelFormat.PYTORCH_BIN,
        ModelFormat.ONNX,
    }
)

_AUXILIARY_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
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
    "chat_template.jinja",
    "chat_template.json",
)


def _pkg_version(top_level_pkg: str, dist_name: str | None = None) -> str | None:
    """Inspect whether ``top_level_pkg`` is installed without importing it."""
    if importlib.util.find_spec(top_level_pkg) is None:
        return None
    dist = dist_name or top_level_pkg
    try:
        return importlib.metadata.version(dist)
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
    try:
        progress_cb(clamped, message)
    except Exception:  # pragma: no cover - callback errors must not abort conversion
        logger.exception("Progress callback raised an unexpected error")


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelledError(f"Conversion cancelled during: {stage}")


def _parse_opset(raw_opset: Any) -> int:
    """Parse and validate an ONNX opset version number."""
    if isinstance(raw_opset, (bool, float)):
        raise ValueError(f"Invalid ONNX opset {raw_opset!r}: expected a positive integer.")
    try:
        opset = int(raw_opset)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ONNX opset {raw_opset!r}: expected a positive integer.") from exc
    if opset <= 0:
        raise ValueError(f"Invalid ONNX opset {opset}: must be >= 1.")
    return opset


def _copy_auxiliary_files(source_dir: Path, target_dir: Path) -> list[str]:
    """Copy tokenizer and config files from ``source_dir`` to ``target_dir``."""
    copied: list[str] = []
    if not source_dir.is_dir():
        return copied

    candidates: dict[str, Path] = {}
    for name in _AUXILIARY_FILES:
        item = source_dir / name
        if item.is_file():
            candidates[name] = item
    for item in source_dir.glob("tokenizer*"):
        if item.is_file():
            candidates[item.name] = item
    for item in source_dir.glob("*chat_template*"):
        if item.is_file():
            candidates[item.name] = item

    target_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(candidates):
        dst = target_dir / name
        if not dst.exists():
            shutil.copy2(candidates[name], dst)
        copied.append(name)
    return copied


def _discover_optimum_cli() -> Path | None:
    """Zero-root discovery for ``optimum-cli`` across PATH, active venv, and user toolchains."""
    exe_suffix = ".exe" if os.name == "nt" else ""
    bin_name = f"optimum-cli{exe_suffix}"

    which_hit = shutil.which(bin_name)
    if which_hit:
        return Path(which_hit)

    py_dir = Path(sys.executable).resolve().parent
    env_override = os.environ.get("DATAFORGE_TOOLCHAIN_DIR")
    candidates: list[Path] = []
    if env_override:
        base = Path(env_override).expanduser()
        candidates.extend([base / bin_name, base / "bin" / bin_name, base / "Scripts" / bin_name])

    candidates.extend(
        [
            py_dir / bin_name,
            Path.home() / ".dataforge" / "toolchains" / "optimum" / "bin" / bin_name,
            Path.home() / ".local" / "bin" / bin_name,
        ]
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


class OnnxCoremlBackend(ConverterBackend):
    """DataForge backend for ONNX and Apple CoreML (.mlpackage) export & quantization."""

    name: str = "onnx_coreml"
    supported_input_formats: frozenset[ModelFormat] = _ONNX_INPUT_FORMATS | _COREML_INPUT_FORMATS
    supported_output_formats: frozenset[TargetFormat] = frozenset({TargetFormat.ONNX, TargetFormat.COREML})

    def supported_targets(self) -> set[TargetFormat]:
        return {TargetFormat.ONNX, TargetFormat.COREML}

    def supports(self, source_format: ModelFormat, target_format: TargetFormat) -> bool:
        if target_format == TargetFormat.ONNX:
            return source_format in _ONNX_INPUT_FORMATS
        if target_format == TargetFormat.COREML:
            return source_format in _COREML_INPUT_FORMATS
        return False

    def estimate_bytes(
        self,
        inspection: ModelInspection,
        request: ConvertRequest,
    ) -> tuple[int, int]:
        source_bytes = max(
            1,
            int(getattr(inspection, "size_bytes", 0) or getattr(inspection, "total_size_bytes", 0) or 1),
        )
        target = request.target_format
        quant = self._resolve_quantization(request, target) if target in self.supported_output_formats else None

        if target == TargetFormat.ONNX:
            factor_map = {"fp32": 1.0, "fp16": 0.55, "int8": 0.30}
            factor = factor_map.get(quant or "fp32", 0.55)
            out_bytes = max(1, int(source_bytes * factor))
            # INT8 dynamic quantization writes an intermediate FP32 ONNX graph first.
            overhead = source_bytes if quant == "int8" else int(out_bytes * 0.25)
            return out_bytes, out_bytes + overhead

        if target == TargetFormat.COREML:
            factor_map = {"fp16": 0.55, "int8": 0.30, "palettized_4bit": 0.18}
            factor = factor_map.get(quant or "fp16", 0.45)
            out_bytes = max(1, int(source_bytes * factor))
            return out_bytes, out_bytes + source_bytes

        return source_bytes, source_bytes

    def check_toolchain(self, target_format: TargetFormat | str | None = None) -> ToolchainStatus:
        """Inspect ONNX and/or CoreML toolchain readiness without root privileges."""
        resolved_target: TargetFormat | None = None
        if target_format is not None:
            resolved_target = (
                target_format if isinstance(target_format, TargetFormat) else TargetFormat(str(target_format))
            )

        if resolved_target == TargetFormat.ONNX:
            return self._check_onnx_toolchain()
        if resolved_target == TargetFormat.COREML:
            return self._check_coreml_toolchain()

        onnx_status = self._check_onnx_toolchain()
        coreml_status = self._check_coreml_toolchain()

        versions = {**onnx_status.versions, **coreml_status.versions}
        binary_paths = {**onnx_status.binary_paths, **coreml_status.binary_paths}
        missing = list(dict.fromkeys([*onnx_status.missing_packages, *coreml_status.missing_packages]))
        available = onnx_status.available or coreml_status.available
        summary = f"ONNX: {onnx_status.message} | CoreML: {coreml_status.message}"
        hints = [h for h in (onnx_status.install_hint, coreml_status.install_hint) if h]

        return ToolchainStatus(
            backend=self.name,
            available=available,
            version=versions.get("onnxruntime") or versions.get("coremltools"),
            binary_paths=binary_paths,
            missing_packages=missing,
            versions=versions,
            message=summary,
            install_hint=" ; ".join(hints),
        )

    def _check_onnx_toolchain(self, *, require_onnxruntime: bool = False) -> ToolchainStatus:
        optimum_cli = _discover_optimum_cli()
        binary_paths: dict[str, str] = {}
        if optimum_cli is not None:
            binary_paths["optimum-cli"] = str(optimum_cli)

        versions: dict[str, str] = {}
        for mod, dist in (
            ("optimum", "optimum"),
            ("onnx", "onnx"),
            ("onnxruntime", "onnxruntime"),
            ("transformers", "transformers"),
            ("torch", "torch"),
        ):
            ver = _pkg_version(mod, dist)
            if ver is not None:
                versions[mod] = ver

        missing: list[str] = []
        if optimum_cli is None and "optimum" not in versions:
            missing.append("optimum")
        for req in ("onnx", "transformers", "torch"):
            if req not in versions:
                missing.append(req)
        if require_onnxruntime and "onnxruntime" not in versions:
            missing.append("onnxruntime")

        available = len(missing) == 0
        install_hint = (
            f"{sys.executable} -m pip install 'optimum[onnxruntime]' onnx onnxruntime transformers torch  "
            "# zero-root venv install"
        )
        if available:
            cli_desc = str(optimum_cli) if optimum_cli is not None else f"{sys.executable} -m optimum.exporters.onnx"
            msg = f"ONNX toolchain ready (exporter: {cli_desc})."
        else:
            msg = (
                f"ONNX export toolchain incomplete; missing: {', '.join(missing)}. "
                f"Install in local venv without root: {install_hint}"
            )
        return ToolchainStatus(
            backend=self.name,
            available=available,
            version=versions.get("onnxruntime") or versions.get("optimum"),
            binary_paths=binary_paths,
            missing_packages=missing,
            versions=versions,
            message=msg,
            install_hint=install_hint,
        )

    def _check_coreml_toolchain(self, *, source_format: ModelFormat | None = None) -> ToolchainStatus:
        sys_name = platform.system()
        arch = platform.machine()
        is_macos = sys_name == "Darwin"
        is_apple_silicon = is_macos and arch == "arm64"

        versions: dict[str, str] = {}
        check_pkgs = ("coremltools",) if source_format == ModelFormat.ONNX else ("coremltools", "torch", "transformers")
        for pkg in check_pkgs:
            ver = _pkg_version(pkg)
            if ver is not None:
                versions[pkg] = ver

        missing = [pkg for pkg in check_pkgs if pkg not in versions]
        install_hint = (
            f"{sys.executable} -m pip install {' '.join(check_pkgs)}  "
            "# macOS / Apple Silicon zero-root venv install"
        )

        if not is_macos:
            if "coremltools" not in missing and _pkg_version("coremltools") is None:
                missing.append("coremltools")
            return ToolchainStatus(
                backend=self.name,
                available=False,
                version=versions.get("coremltools"),
                missing_packages=missing,
                versions=versions,
                message=(
                    f"CoreML (.mlpackage) export requires macOS / Apple Silicon (Darwin), "
                    f"detected {sys_name}/{arch}."
                ),
                install_hint=install_hint,
            )

        if missing:
            return ToolchainStatus(
                backend=self.name,
                available=False,
                version=versions.get("coremltools"),
                missing_packages=missing,
                versions=versions,
                message=(
                    f"CoreML toolchain incomplete on {sys_name}/{arch}; missing: {', '.join(missing)}. "
                    f"Install in local venv without root: {install_hint}"
                ),
                install_hint=install_hint,
            )

        arch_note = (
            "Apple Silicon (arm64)"
            if is_apple_silicon
            else f"{sys_name}/{arch} (Apple Silicon arm64 recommended for ANE acceleration)"
        )
        return ToolchainStatus(
            backend=self.name,
            available=True,
            version=versions.get("coremltools"),
            versions=versions,
            message=f"CoreML toolchain ready on {arch_note} (coremltools=={versions['coremltools']}).",
            install_hint=install_hint,
        )

    def preflight(
        self,
        request: ConvertRequest,
        inspection: ModelInspection | None = None,
    ) -> PreflightReport:
        """Fail-closed preflight validation for ONNX and CoreML requests."""
        issues: list[PreflightIssue] = []
        target = request.target_format

        if target not in self.supported_output_formats:
            issues.append(
                PreflightIssue(
                    code="UNSUPPORTED_TARGET",
                    severity="error",
                    message=f"OnnxCoremlBackend only supports ONNX and CoreML, got '{target}'.",
                )
            )
            return PreflightReport(
                ok=False,
                estimated_output_bytes=0,
                estimated_peak_disk_bytes=0,
                disk_free_bytes=0,
                estimated_ram_gb=0.0,
                issues=issues,
                toolchain_ready=False,
            )

        source_format = inspection.format if inspection is not None else self._infer_source_format(request.source_path)
        try:
            quant = self._validate_request(request, source_format)
        except ValueError as exc:
            issues.append(
                PreflightIssue(
                    code="INVALID_QUANTIZATION" if "quantization" in str(exc).lower() else "INVALID_REQUEST",
                    severity="error",
                    message=str(exc),
                )
            )
            quant = ""

        if inspection is not None:
            est_out, est_peak = self.estimate_bytes(inspection, request)
            src_bytes = max(1, inspection.size_bytes)
        else:
            est_out, est_peak, src_bytes = 1, 1, 1
        est_ram_gb = round(max(1.0, (src_bytes / (1024**3)) * 1.5), 2)

        check_dir = Path(request.output_path).parent if request.output_path else Path(request.source_path).parent
        while not check_dir.exists() and check_dir != check_dir.parent:
            check_dir = check_dir.parent
        try:
            disk_free = shutil.disk_usage(check_dir).free
        except OSError:
            disk_free = 0

        if disk_free > 0 and est_peak > disk_free:
            issues.append(
                PreflightIssue(
                    code="INSUFFICIENT_DISK",
                    severity="error",
                    message=f"Insufficient disk space: need {est_peak} bytes, {disk_free} bytes free.",
                )
            )

        if target == TargetFormat.ONNX:
            tc = self._check_onnx_toolchain(require_onnxruntime=(quant == "int8"))
        else:
            tc = self._check_coreml_toolchain(source_format=source_format)

        if not tc.available:
            issues.append(
                PreflightIssue(
                    code="TOOLCHAIN_UNAVAILABLE",
                    severity="warning" if request.dry_run else "error",
                    message=tc.message,
                )
            )

        has_error = any(i.severity == "error" for i in issues)
        return PreflightReport(
            ok=not has_error,
            estimated_output_bytes=est_out,
            estimated_peak_disk_bytes=est_peak,
            disk_free_bytes=disk_free,
            estimated_ram_gb=est_ram_gb,
            issues=issues,
            toolchain_ready=tc.available,
        )

    def validate_request(
        self,
        request: ConvertRequest,
        source_format: ModelFormat | None = None,
    ) -> str:
        """Public validation hook returning canonical quantization string or raising ``ValueError``."""
        fmt = source_format or self._infer_source_format(request.source_path)
        return self._validate_request(request, fmt)

    def convert(
        self,
        request: ConvertRequest,
        inspection: ModelInspection | None = None,
        *,
        source_format: ModelFormat | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        dry_run: bool = False,
    ) -> ConversionResult:
        """Generate a dry-run command plan or execute ONNX / CoreML conversion."""
        start_time = time.monotonic()
        effective_dry_run = bool(dry_run or request.dry_run)
        resolved_source_format = (
            source_format
            or (inspection.format if inspection is not None else None)
            or self._infer_source_format(request.source_path)
        )
        target = request.target_format
        warnings: list[str] = []

        try:
            quantization = self._validate_request(request, resolved_source_format)
            assert target is not None  # validated above
            output_path = self._resolve_output_path(request, target, quantization)
            plan_commands, plan_meta = self._build_command_plan(
                request=request,
                target=target,
                quantization=quantization,
                source_format=resolved_source_format,
                output_path=output_path,
            )
        except (ValueError, TypeError) as exc:
            return ConversionResult(
                success=False,
                backend=self.name,
                target_format=target or "unknown",
                status="failed",
                output_path=None,
                dry_run=effective_dry_run,
                error=str(exc),
                warnings=warnings,
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        if effective_dry_run:
            _emit_progress(progress_cb, 1.0, f"Dry-run plan ready for {target.value} ({quantization}).")
            return ConversionResult(
                success=True,
                backend=self.name,
                target_format=target,
                status="dry_run",
                output_path=output_path,
                dry_run=True,
                command_plan=plan_commands,
                plan=plan_meta,
                warnings=warnings,
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        if not Path(request.source_path).exists():
            return ConversionResult(
                success=False,
                backend=self.name,
                target_format=target,
                status="failed",
                output_path=None,
                dry_run=False,
                command_plan=plan_commands,
                plan=plan_meta,
                error=f"Source model path does not exist: {request.source_path}",
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        if output_path.exists() and not request.overwrite:
            return ConversionResult(
                success=False,
                backend=self.name,
                target_format=target,
                status="failed",
                output_path=None,
                dry_run=False,
                command_plan=plan_commands,
                plan=plan_meta,
                error=f"Output path already exists: {output_path}. Enable overwrite=True to replace it.",
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        toolchain = (
            self._check_onnx_toolchain(require_onnxruntime=(quantization == "int8"))
            if target == TargetFormat.ONNX
            else self._check_coreml_toolchain(source_format=resolved_source_format)
        )
        if not toolchain.available:
            return ConversionResult(
                success=False,
                backend=self.name,
                target_format=target,
                status="failed",
                output_path=None,
                dry_run=False,
                command_plan=plan_commands,
                plan=plan_meta,
                error=toolchain.message,
                metadata={"toolchain": toolchain.to_dict()},
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        try:
            if target == TargetFormat.ONNX:
                metrics = self._execute_onnx(
                    request=request,
                    output_path=output_path,
                    quantization=quantization,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                    warnings=warnings,
                )
            else:
                metrics = self._execute_coreml(
                    request=request,
                    source_format=resolved_source_format,
                    output_path=output_path,
                    quantization=quantization,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                    warnings=warnings,
                )
        except ConversionCancelledError as exc:
            return ConversionResult(
                success=False,
                backend=self.name,
                target_format=target,
                status="cancelled",
                cancelled=True,
                output_path=None,
                command_plan=plan_commands,
                plan=plan_meta,
                warnings=warnings,
                error=str(exc),
                duration_seconds=round(time.monotonic() - start_time, 3),
            )
        except (ConversionError, ImportError, OSError, RuntimeError, ValueError) as exc:
            return ConversionResult(
                success=False,
                backend=self.name,
                target_format=target,
                status="failed",
                output_path=None,
                command_plan=plan_commands,
                plan=plan_meta,
                warnings=warnings,
                error=str(exc),
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        out_size = self._measure_path_size(output_path)
        _emit_progress(progress_cb, 1.0, f"Completed {target.value} ({quantization}) conversion.")
        return ConversionResult(
            success=True,
            backend=self.name,
            target_format=target,
            status="completed",
            output_path=output_path,
            output_size_bytes=out_size,
            command_plan=plan_commands,
            plan=plan_meta,
            metrics=metrics,
            warnings=warnings,
            metadata={"quantization": quantization, "toolchain": toolchain.to_dict()},
            duration_seconds=round(time.monotonic() - start_time, 3),
        )

    def _validate_request(self, request: ConvertRequest, source_format: ModelFormat) -> str:
        target = request.target_format
        if target not in self.supported_output_formats:
            raise ValueError(
                f"Unsupported target format '{target}'. Expected one of: "
                f"{sorted(t.value for t in self.supported_output_formats)}."
            )

        if source_format == ModelFormat.UNKNOWN:
            raise ValueError(f"Unable to determine supported source format for: {request.source_path}")

        if not self.supports(source_format, target):
            raise ValueError(
                f"Source format '{source_format.value}' cannot be converted to '{target.value}'."
            )

        quant = self._resolve_quantization(request, target)
        allowed = ONNX_SUPPORTED_QUANTIZATIONS if target == TargetFormat.ONNX else COREML_SUPPORTED_QUANTIZATIONS
        if quant not in allowed:
            raise ValueError(
                f"Invalid {target.value} quantization '{quant}'. Supported options: {', '.join(allowed)}."
            )

        if target == TargetFormat.ONNX and (request.options or {}).get("opset") is not None:
            _parse_opset((request.options or {})["opset"])

        if target == TargetFormat.COREML and source_format == ModelFormat.ONNX:
            # CoreML conversion from an ONNX artifact is supported via coremltools,
            # though standard HF/PyTorch conversion is preferred for LLM weights.
            pass

        return quant

    @staticmethod
    def _resolve_quantization(request: ConvertRequest, target: TargetFormat) -> str:
        raw = (
            request.quantization
            or request.options.get("quantization")
            or request.options.get("precision")
        )
        if raw is None or str(raw).strip() == "":
            return "fp32" if target == TargetFormat.ONNX else "fp16"
        return str(raw).strip().lower()

    @staticmethod
    def _infer_source_format(source_path: Path | str) -> ModelFormat:
        path = Path(source_path)
        if path.suffix.lower() == ".onnx":
            return ModelFormat.ONNX
        if path.suffix.lower() == ".gguf":
            return ModelFormat.GGUF
        if path.is_dir():
            if any(path.glob("*.onnx")):
                return ModelFormat.ONNX
            if (path / "adapter_config.json").is_file():
                return ModelFormat.LORA_ADAPTER
            if (path / "model_index.json").is_file():
                return ModelFormat.DIFFUSERS
            if any(path.glob("*.bin")) and not any(path.glob("*.safetensors")):
                return ModelFormat.PYTORCH_BIN
        elif path.suffix.lower() == ".bin":
            return ModelFormat.PYTORCH_BIN
        return ModelFormat.HF_SAFETENSORS

    @staticmethod
    def _resolve_output_path(request: ConvertRequest, target: TargetFormat, quantization: str) -> Path:
        source_path = Path(request.source_path)
        if request.output_path is not None:
            out = Path(request.output_path).expanduser()
            if target == TargetFormat.COREML and out.suffix.lower() != ".mlpackage":
                return (out / f"{source_path.stem}.mlpackage").resolve()
            return out.resolve()

        if target == TargetFormat.ONNX:
            return (source_path.parent / f"{source_path.stem}-onnx-{quantization}").resolve()
        return (source_path.parent / f"{source_path.stem}-{quantization}.mlpackage").resolve()

    def _build_command_plan(
        self,
        *,
        request: ConvertRequest,
        target: TargetFormat,
        quantization: str,
        source_format: ModelFormat,
        output_path: Path,
    ) -> tuple[list[list[str]], dict[str, Any]]:
        source_path = Path(request.source_path)
        options: Mapping[str, Any] = request.options or {}

        if target == TargetFormat.ONNX:
            return self._build_onnx_command_plan(
                source_path=source_path,
                output_path=output_path,
                quantization=quantization,
                options=options,
            )
        return self._build_coreml_command_plan(
            source_path=source_path,
            source_format=source_format,
            output_path=output_path,
            quantization=quantization,
            options=options,
        )

    def _build_onnx_command_plan(
        self,
        *,
        source_path: Path,
        output_path: Path,
        quantization: str,
        options: Mapping[str, Any],
    ) -> tuple[list[list[str]], dict[str, Any]]:
        optimum_cli = _discover_optimum_cli()
        if optimum_cli is not None:
            exporter_prefix = [str(optimum_cli)]
        elif _pkg_version("optimum") is not None:
            exporter_prefix = [sys.executable, "-m", "optimum.exporters.onnx"]
        else:
            exporter_prefix = ["optimum-cli"]

        export_dtype = "fp16" if quantization == "fp16" else "fp32"
        export_target = output_path.parent / f".{output_path.name}.fp32_staging" if quantization == "int8" else output_path

        export_cmd: list[str] = [
            *exporter_prefix,
            "export",
            "onnx",
            "--model",
            str(source_path),
            "--dtype",
            export_dtype,
        ]
        if options.get("task"):
            export_cmd.extend(["--task", str(options["task"])])
        if options.get("opset") is not None:
            export_cmd.extend(["--opset", str(_parse_opset(options["opset"]))])
        if bool(options.get("trust_remote_code", False)):
            export_cmd.append("--trust-remote-code")
        export_cmd.append(str(export_target))

        commands: list[list[str]] = [export_cmd]
        steps: list[str] = [f"Export ONNX ({export_dtype}) via optimum-cli"]

        if quantization == "int8":
            py_quant_snippet = (
                "import shutil; "
                "from pathlib import Path; "
                "from onnxruntime.quantization import QuantType, quantize_dynamic; "
                f"src = Path({str(export_target)!r}); dst = Path({str(output_path)!r}); "
                "dst.mkdir(parents=True, exist_ok=True); "
                "[(dst / p.relative_to(src)).parent.mkdir(parents=True, exist_ok=True) or "
                "quantize_dynamic(str(p), str(dst / p.relative_to(src)), weight_type=QuantType.QInt8) "
                "for p in sorted(src.rglob('*.onnx'))]; "
                "[((dst / p.relative_to(src)).parent.mkdir(parents=True, exist_ok=True) or "
                "shutil.copy2(p, dst / p.relative_to(src))) "
                "for p in sorted(src.rglob('*')) "
                "if p.is_file() and p.name.endswith(('.onnx_data', '.onnx.data')) "
                "and not (dst / p.relative_to(src)).exists()]"
            )
            commands.append([sys.executable, "-c", py_quant_snippet])
            steps.append("Quantize ONNX weights dynamically to INT8 via onnxruntime")

        plan_meta: dict[str, Any] = {
            "backend": self.name,
            "target_format": TargetFormat.ONNX.value,
            "quantization": quantization,
            "source_path": str(source_path),
            "output_path": str(output_path),
            "optimum_cli": str(optimum_cli) if optimum_cli else None,
            "steps": steps,
        }
        return commands, plan_meta

    def _build_coreml_command_plan(
        self,
        *,
        source_path: Path,
        source_format: ModelFormat,
        output_path: Path,
        quantization: str,
        options: Mapping[str, Any],
    ) -> tuple[list[list[str]], dict[str, Any]]:
        compute_units = str(options.get("compute_units", "ALL")).upper()
        deployment_target = str(options.get("minimum_deployment_target", "macOS14"))

        quant_step = {
            "fp16": "ct.precision.FLOAT16 (no post-convert weight compression)",
            "int8": "coremltools.optimize.coreml.linear_quantize_weights(dtype='int8')",
            "palettized_4bit": "coremltools.optimize.coreml.palettize_weights(mode='kmeans', nbits=4)",
        }[quantization]

        if source_format == ModelFormat.ONNX:
            load_and_convert = (
                f"mlmodel = ct.convert({str(source_path)!r}, "
                "convert_to='mlprogram', "
                "compute_precision=ct.precision.FLOAT16, "
                f"compute_units=getattr(ct.ComputeUnit, {compute_units!r}, ct.ComputeUnit.ALL), "
                f"minimum_deployment_target=getattr(ct.target, {deployment_target!r}, None)); "
            )
        else:
            seq_len = int(options.get("sequence_length", 128))
            load_and_convert = (
                "import torch, transformers; "
                f"m = transformers.AutoModelForCausalLM.from_pretrained({str(source_path)!r}, "
                "torch_dtype=torch.float32, low_cpu_mem_usage=True).eval(); "
                f"ex = torch.ones((1, {seq_len}), dtype=torch.int32); "
                "traced = torch.jit.trace(m, ex); "
                "mlmodel = ct.convert(traced, "
                "convert_to='mlprogram', "
                "compute_precision=ct.precision.FLOAT16, "
                f"compute_units=getattr(ct.ComputeUnit, {compute_units!r}, ct.ComputeUnit.ALL), "
                f"minimum_deployment_target=getattr(ct.target, {deployment_target!r}, None), "
                f"inputs=[ct.TensorType(name='input_ids', shape=(1, {seq_len}), dtype=int)]); "
            )

        if quantization == "int8":
            quant_code = (
                "import coremltools.optimize.coreml as cto; "
                "mlmodel = cto.linear_quantize_weights(mlmodel, "
                "cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8'))); "
            )
        elif quantization == "palettized_4bit":
            quant_code = (
                "import coremltools.optimize.coreml as cto; "
                "mlmodel = cto.palettize_weights(mlmodel, "
                "cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(mode='kmeans', nbits=4))); "
            )
        else:
            quant_code = ""

        py_script = (
            "import coremltools as ct; "
            + load_and_convert
            + quant_code
            + f"mlmodel.save({str(output_path)!r})"
        )
        commands = [[sys.executable, "-c", py_script]]
        steps = [
            f"Convert {source_format.value} to CoreML mlprogram (FLOAT16)",
        ]
        if quantization == "int8":
            steps.append("Apply coremltools linear symmetric INT8 weight quantization")
        elif quantization == "palettized_4bit":
            steps.append("Apply coremltools 4-bit k-means weight palettization")
        steps.append(f"Save .mlpackage to {output_path}")

        plan_meta: dict[str, Any] = {
            "backend": self.name,
            "target_format": TargetFormat.COREML.value,
            "artifact_type": "mlpackage",
            "quantization": quantization,
            "compression": quant_step,
            "compute_units": compute_units,
            "minimum_deployment_target": deployment_target,
            "source_path": str(source_path),
            "output_path": str(output_path),
            "steps": steps,
        }
        return commands, plan_meta

    def _execute_onnx(
        self,
        *,
        request: ConvertRequest,
        output_path: Path,
        quantization: str,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
        warnings: list[str],
    ) -> dict[str, Any]:
        del warnings
        source_path = Path(request.source_path)
        options = request.options or {}

        with atomic_output_dir(output_path.parent, prefix=f".{output_path.name}.onnx_work_") as work_dir:
            _check_cancelled(cancel_event, "onnx_init")
            _emit_progress(progress_cb, 0.05, f"Starting ONNX export ({quantization})...")

            export_dir = work_dir / "fp32_export" if quantization == "int8" else work_dir / "onnx_out"
            export_dtype = "fp16" if quantization == "fp16" else "fp32"

            optimum_cli = _discover_optimum_cli()
            exporter_prefix = (
                [str(optimum_cli)]
                if optimum_cli is not None
                else [sys.executable, "-m", "optimum.exporters.onnx"]
            )
            export_cmd: list[str] = [
                *exporter_prefix,
                "export",
                "onnx",
                "--model",
                str(source_path),
                "--dtype",
                export_dtype,
            ]
            if options.get("task"):
                export_cmd.extend(["--task", str(options["task"])])
            if options.get("opset") is not None:
                export_cmd.extend(["--opset", str(_parse_opset(options["opset"]))])
            if bool(options.get("trust_remote_code", False)):
                export_cmd.append("--trust-remote-code")
            export_cmd.append(str(export_dir))

            step_span = 0.55 if quantization == "int8" else 0.85
            rc, logs, cancelled = self._run_subprocess(
                cmd=export_cmd,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                step_base=0.05,
                step_span=step_span,
                step_label=f"Export ONNX ({export_dtype})",
            )
            if cancelled:
                raise ConversionCancelledError("ONNX export cancelled by user.")
            if rc != 0:
                tail = "\n".join(logs[-20:])
                raise ConversionError(f"ONNX export failed (exit code {rc}):\n{tail}")

            if not export_dir.exists() or not list(export_dir.rglob("*.onnx")):
                raise ConversionError(f"ONNX export produced no .onnx artifacts in {export_dir}")

            final_stage_dir = export_dir
            quantized_files: list[str] = []

            if quantization == "int8":
                _check_cancelled(cancel_event, "onnx_int8_quantization")
                _emit_progress(progress_cb, 0.65, "Applying onnxruntime dynamic INT8 quantization...")
                try:
                    from onnxruntime.quantization import QuantType, quantize_dynamic
                except ImportError as exc:
                    raise ConversionError(
                        f"Missing 'onnxruntime' for INT8 dynamic quantization: {exc}. "
                        f"Install with: {sys.executable} -m pip install onnxruntime"
                    ) from exc

                int8_dir = work_dir / "onnx_int8"
                int8_dir.mkdir(parents=True, exist_ok=True)
                onnx_files = sorted(export_dir.rglob("*.onnx"))
                total_files = max(1, len(onnx_files))
                for idx, onnx_file in enumerate(onnx_files):
                    _check_cancelled(cancel_event, f"onnx_int8_{onnx_file.name}")
                    rel_path = onnx_file.relative_to(export_dir)
                    target_file = int8_dir / rel_path
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    quantize_dynamic(
                        model_input=str(onnx_file),
                        model_output=str(target_file),
                        weight_type=QuantType.QInt8,
                    )
                    quantized_files.append(rel_path.as_posix())
                    _emit_progress(
                        progress_cb,
                        0.65 + 0.25 * ((idx + 1) / total_files),
                        f"Quantized {rel_path.as_posix()} to INT8",
                    )

                for item in sorted(export_dir.rglob("*")):
                    if not item.is_file():
                        continue
                    rel_item = item.relative_to(export_dir)
                    dst_item = int8_dir / rel_item
                    if item.name.endswith((".onnx_data", ".onnx.data")):
                        dst_item.parent.mkdir(parents=True, exist_ok=True)
                        if not dst_item.exists():
                            shutil.copy2(item, dst_item)
                    elif item.suffix.lower() != ".onnx" and rel_item.parent != Path("."):
                        dst_item.parent.mkdir(parents=True, exist_ok=True)
                        if not dst_item.exists():
                            shutil.copy2(item, dst_item)

                _copy_auxiliary_files(export_dir, int8_dir)
                _copy_auxiliary_files(source_path, int8_dir)
                final_stage_dir = int8_dir
            else:
                _copy_auxiliary_files(source_path, final_stage_dir)

            _check_cancelled(cancel_event, "onnx_atomic_move")
            _emit_progress(progress_cb, 0.94, "Committing ONNX output atomically...")
            safe_atomic_move(final_stage_dir, output_path, overwrite=request.overwrite)

            produced = sorted(p.relative_to(output_path).as_posix() for p in output_path.rglob("*.onnx"))
            return {
                "quantization": quantization,
                "onnx_files": produced,
                "quantized_files": quantized_files,
            }

    def _execute_coreml(
        self,
        *,
        request: ConvertRequest,
        source_format: ModelFormat,
        output_path: Path,
        quantization: str,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
        warnings: list[str],
    ) -> dict[str, Any]:
        del warnings
        source_path = Path(request.source_path)
        options = request.options or {}

        try:
            ct = importlib.import_module("coremltools")
        except ImportError as exc:
            raise ConversionError(
                f"Missing 'coremltools' for CoreML export: {exc}. "
                f"Install with: {sys.executable} -m pip install coremltools"
            ) from exc

        with atomic_output_dir(output_path.parent, prefix=f".{output_path.name}.coreml_work_") as work_dir:
            _check_cancelled(cancel_event, "coreml_init")
            _emit_progress(progress_cb, 0.10, "Tracing source model for CoreML conversion...")

            compute_units_name = str(options.get("compute_units", "ALL")).upper()
            compute_units = getattr(ct.ComputeUnit, compute_units_name, ct.ComputeUnit.ALL)
            target_name = str(options.get("minimum_deployment_target", "macOS14"))
            deployment_target = getattr(ct.target, target_name, None)

            convert_kwargs: dict[str, Any] = {
                "convert_to": "mlprogram",
                "compute_precision": ct.precision.FLOAT16,
                "compute_units": compute_units,
            }
            if deployment_target is not None:
                convert_kwargs["minimum_deployment_target"] = deployment_target

            if source_format == ModelFormat.ONNX:
                onnx_input = source_path if source_path.is_file() else next(iter(sorted(source_path.glob("*.onnx"))), None)
                if onnx_input is None:
                    raise ConversionError(f"No .onnx file found under {source_path}")
                _emit_progress(progress_cb, 0.40, f"Converting ONNX model {onnx_input.name} to CoreML...")
                mlmodel = ct.convert(str(onnx_input), **convert_kwargs)
            else:
                try:
                    torch = importlib.import_module("torch")
                    transformers = importlib.import_module("transformers")
                except ImportError as exc:
                    raise ConversionError(
                        f"Missing 'torch'/'transformers' for HF -> CoreML tracing: {exc}."
                    ) from exc

                _check_cancelled(cancel_event, "coreml_load_hf")
                _emit_progress(progress_cb, 0.25, "Loading Hugging Face model for TorchScript tracing...")
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    str(source_path),
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                    trust_remote_code=bool(options.get("trust_remote_code", False)),
                )
                model.eval()
                seq_len = int(options.get("sequence_length", 128))
                example_input = torch.ones((1, seq_len), dtype=torch.int32)

                class _LogitsWrapper(torch.nn.Module):
                    def __init__(self, inner: Any) -> None:
                        super().__init__()
                        self.inner = inner

                    def forward(self, input_ids: Any) -> Any:
                        out = self.inner(input_ids=input_ids, use_cache=False)
                        return out.logits if hasattr(out, "logits") else out[0]

                wrapped = _LogitsWrapper(model).eval()
                with torch.no_grad():
                    traced = torch.jit.trace(wrapped, example_input)

                _check_cancelled(cancel_event, "coreml_convert")
                _emit_progress(progress_cb, 0.55, "Compiling TorchScript graph to CoreML mlprogram...")
                convert_kwargs["inputs"] = [ct.TensorType(name="input_ids", shape=(1, seq_len), dtype=int)]
                mlmodel = ct.convert(traced, **convert_kwargs)

            if quantization in {"int8", "palettized_4bit"}:
                _check_cancelled(cancel_event, f"coreml_{quantization}")
                _emit_progress(progress_cb, 0.75, f"Applying CoreML weight compression ({quantization})...")
                try:
                    cto = importlib.import_module("coremltools.optimize.coreml")
                except ImportError as exc:
                    raise ConversionError(
                        f"coremltools.optimize.coreml is unavailable in installed coremltools: {exc}"
                    ) from exc

                if quantization == "int8":
                    op_cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
                    opt_cfg = cto.OptimizationConfig(global_config=op_cfg)
                    mlmodel = cto.linear_quantize_weights(mlmodel, opt_cfg)
                else:
                    op_cfg = cto.OpPalettizerConfig(mode="kmeans", nbits=4)
                    opt_cfg = cto.OptimizationConfig(global_config=op_cfg)
                    mlmodel = cto.palettize_weights(mlmodel, opt_cfg)

            _check_cancelled(cancel_event, "coreml_save")
            _emit_progress(progress_cb, 0.90, "Saving CoreML .mlpackage bundle...")
            stage_pkg = work_dir / output_path.name
            mlmodel.save(str(stage_pkg))
            safe_atomic_move(stage_pkg, output_path, overwrite=request.overwrite)

            return {
                "quantization": quantization,
                "artifact_type": "mlpackage",
                "compute_units": compute_units_name,
                "minimum_deployment_target": target_name,
            }

    def _run_subprocess(
        self,
        *,
        cmd: list[str],
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
        step_base: float,
        step_span: float,
        step_label: str,
    ) -> tuple[int, list[str], bool]:
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        line_queue: queue.Queue[str | None] = queue.Queue()
        logs: list[str] = []

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    line_queue.put(raw_line.rstrip("\r\n"))
            finally:
                line_queue.put(None)

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        _emit_progress(progress_cb, step_base + step_span * 0.05, step_label)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self._terminate_process(proc)
                reader_thread.join(timeout=2.0)
                return -1, logs, True
            try:
                item = line_queue.get(timeout=0.1)
            except queue.Empty:
                if proc.poll() is not None and not reader_thread.is_alive():
                    break
                continue
            if item is None:
                break
            if item:
                logs.append(item)

        rc = proc.wait()
        reader_thread.join(timeout=2.0)
        if rc == 0:
            _emit_progress(progress_cb, step_base + step_span, f"Completed step: {step_label}")
        return rc, logs, False

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

    @staticmethod
    def _measure_path_size(path: Path) -> int:
        if path.is_file():
            return path.stat().st_size
        if path.is_dir():
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        return 0
