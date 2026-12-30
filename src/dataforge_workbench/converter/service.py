"""Unified ModelConverterService orchestrating inspection, preflight, backends, jobs & verification."""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .backends.awq_gptq import AwqGptqBackend
from .backends.base import (
    ConversionCancelledError as BaseConversionCancelledError,
    ConversionError as BaseConversionError,
)
from .backends.dense_to_moe import DenseToMoEBackend
from .backends.diffusion import DiffusionBackend
from .backends.gguf import GgufConverterBackend
from .backends.gpu_quant import GpuQuantBackend
from .backends.lora_merge import LoraMergeBackend
from .backends.mlx import MlxConverterBackend
from .backends.onnx_coreml import OnnxCoremlBackend
from .detector import inspect_model_path
from .models import (
    ConversionCancelledError,
    ConversionError,
    ConversionJob,
    ConversionPreset,
    ConversionReceipt,
    ConversionResult,
    ConvertRequest,
    JobStatus,
    ModelFormat,
    ModelInspection,
    PreflightIssue,
    PreflightReport,
    TargetFormat,
    VerificationSummary,
)
from .preflight import run_preflight
from .presets import get_preset, list_presets
from .verifier import compute_sha256, verify_converted_model, write_conversion_receipt

logger = logging.getLogger(__name__)
ProgressCallback = Callable[[float, str], None]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ModelConverterService:
    """Facade orchestrating format inspection, preflight, conversion backends, jobs & verification."""

    def __init__(self, max_workers: int = 2) -> None:
        self._gguf = GgufConverterBackend()
        self._mlx = MlxConverterBackend()
        self._lora = LoraMergeBackend()
        self._gpu = GpuQuantBackend()
        self._moe = DenseToMoEBackend()
        self._onnx_coreml = OnnxCoremlBackend()
        self._diffusion = DiffusionBackend()
        self._awq_gptq = AwqGptqBackend()
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="dataforge-converter",
        )
        self._lock = threading.RLock()
        self._jobs: dict[str, ConversionJob] = {}
        self._futures: dict[str, Future[ConversionResult]] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def inspect(self, source_path: str | Path) -> ModelInspection:
        return inspect_model_path(source_path)

    def presets(self, include_advanced: bool = True) -> list[ConversionPreset]:
        return list_presets(include_advanced=include_advanced)

    @staticmethod
    def _recipe_to_dict(recipe: Any) -> dict[str, Any]:
        if hasattr(recipe, "to_dict") and callable(recipe.to_dict):
            return dict(recipe.to_dict())
        if dataclasses.is_dataclass(recipe):
            return dataclasses.asdict(recipe)
        return dict(recipe)

    def learn_recipe(
        self,
        source_path: str | Path,
        *,
        recipe_id: str | None = None,
        name: str | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        from .recipe_learner import learn_recipe_from_path, save_recipe

        recipe = learn_recipe_from_path(source_path, recipe_id=recipe_id, name=name)
        payload = self._recipe_to_dict(recipe)
        if save:
            saved_path = save_recipe(recipe)
            payload["saved_path"] = str(saved_path)
        return payload

    def recipes(self) -> list[dict[str, Any]]:
        from .recipe_learner import list_recipes

        return [self._recipe_to_dict(r) for r in list_recipes()]

    @staticmethod
    def _extract_num_layers(inspection: ModelInspection | None) -> int | None:
        if inspection is None:
            return None
        direct = getattr(inspection, "num_layers", None)
        if isinstance(direct, int) and direct > 0:
            return direct
        meta = inspection.metadata or {}
        for key in ("num_hidden_layers", "n_layer", "num_layers"):
            val = meta.get(key)
            if isinstance(val, int) and val > 0:
                return val
        return None

    def toolchains(self) -> dict[str, dict[str, Any]]:
        gguf_tc = self._gguf.check_toolchain()
        mlx_tc = self._mlx.check_toolchain().to_dict()
        lora_tc = self._lora.check_toolchain().to_dict()
        gpu_tc = self._gpu.check_toolchain().to_dict()
        return {
            TargetFormat.GGUF.value: gguf_tc if isinstance(gguf_tc, dict) else gguf_tc.to_dict(),
            TargetFormat.MLX.value: mlx_tc,
            TargetFormat.HF_SAFETENSORS.value: lora_tc,
            TargetFormat.GPU_INT8.value: gpu_tc,
            TargetFormat.GPU_NF4.value: gpu_tc,
            TargetFormat.GPU_FP8.value: gpu_tc,
            TargetFormat.DENSE_TO_MOE.value: {
                "backend": "dense_to_moe",
                "available": True,
                "message": "Built-in FFN splitter + mergekit-moe config generator ready.",
            },
            TargetFormat.ONNX.value: self._onnx_coreml.check_toolchain(TargetFormat.ONNX).to_dict(),
            TargetFormat.COREML.value: self._onnx_coreml.check_toolchain(TargetFormat.COREML).to_dict(),
            TargetFormat.DIFFUSION_FP8.value: self._diffusion.check_toolchain().to_dict(),
            TargetFormat.AWQ.value: self._awq_gptq.check_toolchain("awq").to_dict(),
            TargetFormat.GPTQ.value: self._awq_gptq.check_toolchain("gptq").to_dict(),
            TargetFormat.EXL2.value: self._awq_gptq.check_toolchain("exl2").to_dict(),
        }

    def _resolve_request(
        self,
        request: ConvertRequest,
        inspection: ModelInspection | None = None,
    ) -> ConvertRequest:
        if request.preset_id:
            preset = get_preset(request.preset_id)
            merged_opts = dict(preset.options)
            merged_opts.update(request.options)
            resolved = ConvertRequest(
                source_path=request.source_path,
                output_path=request.output_path,
                target_format=request.target_format or preset.target_format,
                preset_id=preset.id,
                quantization=request.quantization or preset.quantization,
                base_model_path=request.base_model_path,
                allow_lossy=request.allow_lossy,
                dry_run=request.dry_run,
                overwrite=request.overwrite,
                options=merged_opts,
            )
        else:
            resolved = ConvertRequest(
                source_path=request.source_path,
                output_path=request.output_path,
                target_format=request.target_format,
                preset_id=request.preset_id,
                quantization=request.quantization,
                base_model_path=request.base_model_path,
                allow_lossy=request.allow_lossy,
                dry_run=request.dry_run,
                overwrite=request.overwrite,
                options=dict(request.options),
            )

        recipe_id = resolved.options.get("recipe_id")
        if recipe_id:
            from .recipe_learner import adapt_recipe_for_target, load_recipe

            recipe = load_recipe(str(recipe_id))
            adapted = adapt_recipe_for_target(
                recipe,
                target_num_layers=self._extract_num_layers(inspection),
                target_architecture=(inspection.architecture or "") if inspection is not None else "",
            )
            if resolved.target_format is None and adapted.get("target_format"):
                try:
                    resolved.target_format = TargetFormat(str(adapted["target_format"]))
                except ValueError:
                    pass
            if not resolved.quantization and adapted.get("quantization"):
                resolved.quantization = str(adapted["quantization"])
            if adapted.get("quantization") and "quantization" not in resolved.options:
                resolved.options["quantization"] = str(adapted["quantization"])
            if adapted.get("tensor_type_rules") and "tensor_type_rules" not in resolved.options:
                resolved.options["tensor_type_rules"] = list(adapted["tensor_type_rules"])
            if adapted.get("mlx_layer_bits") and "mlx_layer_bits" not in resolved.options:
                resolved.options["mlx_layer_bits"] = dict(adapted["mlx_layer_bits"])
            if adapted.get("mlx_edge_layer_indices") and "mlx_edge_layer_indices" not in resolved.options:
                resolved.options["mlx_edge_layer_indices"] = list(adapted["mlx_edge_layer_indices"])
            if adapted.get("mlx_edge_bits") is not None and "mlx_edge_bits" not in resolved.options:
                resolved.options["mlx_edge_bits"] = adapted["mlx_edge_bits"]
            if adapted.get("group_size") is not None and "q_group_size" not in resolved.options:
                resolved.options["q_group_size"] = int(adapted["group_size"])
            if adapted.get("use_imatrix") is not None and "use_imatrix" not in resolved.options:
                resolved.options["use_imatrix"] = bool(adapted["use_imatrix"])
            if adapted.get("recipe_id"):
                resolved.options["recipe_id"] = str(adapted["recipe_id"])

        return resolved

    def preflight(self, request: ConvertRequest) -> PreflightReport:
        if request.format_ref is not None or request.format_spec is not None:
            from .formats.bridge import FormatBridgeError, build_format_plan

            try:
                recipe = None
                if request.options.get("recipe_id"):
                    from .recipe_learner import load_recipe

                    recipe = self._recipe_to_dict(load_recipe(str(request.options["recipe_id"])))
                plan_data = build_format_plan(
                    request.source_path,
                    format_ref=request.format_ref,
                    format_spec=request.format_spec,
                    preset_id=request.preset_id,
                    recipe=recipe,
                    allow_lossy=request.allow_lossy,
                )
                est = int(plan_data["estimated_bytes"])
                return PreflightReport(
                    ok=True,
                    estimated_output_bytes=est,
                    estimated_peak_disk_bytes=est * 2,
                    disk_free_bytes=0,
                    estimated_ram_gb=0.25,
                    issues=[],
                    toolchain_ready=True,
                )
            except (FormatBridgeError, FileNotFoundError, KeyError, ValueError) as exc:
                code = exc.code if isinstance(exc, FormatBridgeError) else "SPEC_INVALID"
                return PreflightReport(
                    ok=False,
                    estimated_output_bytes=0,
                    estimated_peak_disk_bytes=0,
                    disk_free_bytes=0,
                    estimated_ram_gb=0.0,
                    issues=[PreflightIssue(code=code, severity="error", message=str(exc))],
                    toolchain_ready=False,
                )
        try:
            inspection = self.inspect(request.source_path)
            resolved = self._resolve_request(request, inspection=inspection)
        except (KeyError, FileNotFoundError, ValueError) as exc:
            code = "UNKNOWN_RECIPE" if request.options.get("recipe_id") and not request.preset_id else "UNKNOWN_PRESET"
            return PreflightReport(
                ok=False,
                estimated_output_bytes=0,
                estimated_peak_disk_bytes=0,
                disk_free_bytes=0,
                estimated_ram_gb=0.0,
                issues=[PreflightIssue(code=code, severity="error", message=str(exc))],
                toolchain_ready=False,
            )
        return run_preflight(resolved, inspection, available_backends=self.toolchains())

    def verify(self, output_path: str | Path) -> VerificationSummary:
        return verify_converted_model(output_path)

    def run_sync(
        self,
        request: ConvertRequest,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ConversionResult:
        t0 = time.monotonic()
        if request.format_ref is not None or request.format_spec is not None:
            return self._run_format_sdk(request, cancel_event=cancel_event, t0=t0)
        try:
            inspection = self.inspect(request.source_path)
        except FileNotFoundError as exc:
            return ConversionResult(
                success=False,
                backend="none",
                target_format=request.target_format or "unknown",
                status="failed",
                error=str(exc),
                dry_run=request.dry_run,
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        try:
            resolved = self._resolve_request(request, inspection=inspection)
        except (KeyError, FileNotFoundError, ValueError) as exc:
            return ConversionResult(
                success=False,
                backend="none",
                target_format=request.target_format or "unknown",
                status="failed",
                error=str(exc),
                dry_run=request.dry_run,
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        if resolved.target_format is None:
            return ConversionResult(
                success=False,
                backend="none",
                target_format="unknown",
                status="failed",
                error="Missing target_format or preset_id.",
                dry_run=resolved.dry_run,
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        preflight_report = run_preflight(resolved, inspection, available_backends=self.toolchains())
        if not preflight_report.ok:
            return ConversionResult(
                success=False,
                backend="preflight",
                target_format=resolved.target_format,
                status="failed",
                dry_run=resolved.dry_run,
                warnings=list(preflight_report.warnings),
                error="; ".join(preflight_report.errors) or "Preflight check failed.",
                metadata={"preflight": preflight_report.to_dict()},
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        out_path = resolved.output_path or self._default_output_path(resolved)
        resolved.output_path = out_path
        target = resolved.target_format

        def _normalized_progress(fraction: float, message: str) -> None:
            if progress_cb is None:
                return
            norm = fraction / 100.0 if fraction > 1.0 else fraction
            progress_cb(max(0.0, min(1.0, float(norm))), message)

        norm_cb = _normalized_progress if progress_cb is not None else None

        try:
            if target == TargetFormat.GGUF:
                result = self._run_gguf(resolved, inspection, norm_cb, cancel_event)
            elif target == TargetFormat.MLX:
                result = self._mlx.convert(
                    resolved,
                    source_format=inspection.format,
                    progress_cb=norm_cb,
                    cancel_event=cancel_event,
                    dry_run=resolved.dry_run,
                )
            elif target == TargetFormat.HF_SAFETENSORS:
                if inspection.format == ModelFormat.DIFFUSERS or (
                    inspection.format == ModelFormat.HF_SAFETENSORS and resolved.options.get("diffusion")
                ):
                    result = self._diffusion.convert(
                        resolved,
                        inspection=inspection,
                        progress_cb=norm_cb,
                        cancel_event=cancel_event,
                        dry_run=resolved.dry_run,
                    )
                else:
                    result = self._run_lora_merge(resolved, inspection, norm_cb, cancel_event)
            elif target in {TargetFormat.GPU_INT8, TargetFormat.GPU_NF4, TargetFormat.GPU_FP8}:
                result = self._run_gpu_quant(resolved, inspection, norm_cb, cancel_event)
            elif target == TargetFormat.DENSE_TO_MOE:
                result = self._run_dense_to_moe(resolved)
            elif target in {TargetFormat.ONNX, TargetFormat.COREML}:
                result = self._onnx_coreml.convert(
                    resolved,
                    inspection=inspection,
                    source_format=inspection.format,
                    progress_cb=norm_cb,
                    cancel_event=cancel_event,
                    dry_run=resolved.dry_run,
                )
            elif target == TargetFormat.DIFFUSION_FP8:
                result = self._diffusion.convert(
                    resolved,
                    inspection=inspection,
                    progress_cb=norm_cb,
                    cancel_event=cancel_event,
                    dry_run=resolved.dry_run,
                )
            elif target in {TargetFormat.AWQ, TargetFormat.GPTQ, TargetFormat.EXL2}:
                result = self._awq_gptq.convert(
                    resolved,
                    inspection=inspection,
                    progress_cb=norm_cb,
                    cancel_event=cancel_event,
                    dry_run=resolved.dry_run,
                    method=target.value,
                )
            else:
                return ConversionResult(
                    success=False,
                    backend="none",
                    target_format=target,
                    status="failed",
                    error=f"Unsupported target format: {target.value}",
                    dry_run=resolved.dry_run,
                    duration_seconds=round(time.monotonic() - t0, 3),
                )
        except (ConversionCancelledError, BaseConversionCancelledError) as exc:
            return ConversionResult(
                success=False,
                backend=target.value,
                target_format=target,
                status="cancelled",
                cancelled=True,
                dry_run=resolved.dry_run,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )
        except (ConversionError, BaseConversionError, FileExistsError, OSError, ValueError) as exc:
            return ConversionResult(
                success=False,
                backend=target.value,
                target_format=target,
                status="failed",
                dry_run=resolved.dry_run,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        for warn in preflight_report.warnings:
            if warn not in result.warnings:
                result.warnings.append(warn)

        result.duration_seconds = round(time.monotonic() - t0, 3)

        if result.success and not resolved.dry_run and result.output_path and result.output_path.exists():
            verification = verify_converted_model(
                result.output_path,
                source_inspection=inspection,
                target_format=target,
            )
            result.verification = verification
            file_size = (
                result.output_path.stat().st_size
                if result.output_path.is_file()
                else sum(p.stat().st_size for p in result.output_path.rglob("*") if p.is_file())
            )
            result.output_size_bytes = file_size
            sha = compute_sha256(result.output_path, full_hash=False) if result.output_path.is_file() else ""
            receipt = ConversionReceipt(
                model_name=Path(resolved.source_path).name,
                source_format=inspection.format.value,
                target_format=target.value,
                output_path=str(result.output_path),
                file_size_bytes=file_size,
                sha256_hash=sha,
                verification_status=verification.status,
                preset_id=resolved.preset_id,
                metrics=verification.metrics,
            )
            result.receipt_path = write_conversion_receipt(result.output_path, receipt)

            failed_details = [
                str(c.get("detail") or c.get("check") or "verification check failed")
                for c in verification.checks
                if not c.get("passed", True)
            ]
            for detail in failed_details:
                if detail not in result.warnings:
                    result.warnings.append(detail)

            if verification.status == "FAIL":
                result.success = False
                result.status = "failed"
                err_msg = verification.error_message or "; ".join(failed_details) or "Post-conversion verification failed."
                result.error = f"{result.error}; {err_msg}" if result.error else err_msg

        return result

    def _run_format_sdk(
        self,
        request: ConvertRequest,
        *,
        cancel_event: threading.Event | None,
        t0: float,
    ) -> ConversionResult:
        from .formats.bridge import (
            FormatBridgeError,
            build_format_plan,
            run_format_conversion,
        )

        target_label = request.format_ref or (
            f"{request.format_spec.get('id')}@{request.format_spec.get('version')}"
            if isinstance(request.format_spec, dict)
            else "indexed_v1"
        )
        try:
            recipe = None
            if request.options.get("recipe_id"):
                from .recipe_learner import load_recipe

                recipe = self._recipe_to_dict(load_recipe(str(request.options["recipe_id"])))
            if request.dry_run:
                plan_data = build_format_plan(
                    request.source_path,
                    format_ref=request.format_ref,
                    format_spec=request.format_spec,
                    preset_id=request.preset_id,
                    recipe=recipe,
                    allow_lossy=request.allow_lossy,
                )
                return ConversionResult(
                    success=True,
                    backend="format_sdk",
                    target_format=target_label,
                    status="dry_run",
                    dry_run=True,
                    output_path=Path(request.output_path) if request.output_path else None,
                    plan=plan_data,
                    metadata={"runtime_capabilities": plan_data["runtime_capabilities"]},
                    duration_seconds=round(time.monotonic() - t0, 3),
                )

            out_path = request.output_path or Path(request.source_path).with_suffix(".dfidx")
            expected_digest = request.options.get("expected_plan_digest")
            cancel_fn = cancel_event.is_set if cancel_event is not None else None
            receipt = run_format_conversion(
                request.source_path,
                out_path,
                format_ref=request.format_ref,
                format_spec=request.format_spec,
                expected_plan_digest=str(expected_digest) if expected_digest else None,
                preset_id=request.preset_id,
                recipe=recipe,
                allow_lossy=request.allow_lossy,
                overwrite=request.overwrite,
                cancel=cancel_fn,
            )
            return ConversionResult(
                success=True,
                backend="format_sdk",
                target_format=target_label,
                status="completed",
                output_path=Path(receipt["output_path"]),
                output_size_bytes=int(receipt["output_bytes"]),
                verification=VerificationSummary(
                    status="PASS",
                    checks=[{"check": "indexed_v1_roundtrip_verify", "passed": True}],
                    metrics={"output_sha256": receipt["output_sha256"]},
                ),
                metadata=receipt,
                duration_seconds=round(time.monotonic() - t0, 3),
            )
        except InterruptedError as exc:
            return ConversionResult(
                success=False,
                backend="format_sdk",
                target_format=target_label,
                status="cancelled",
                cancelled=True,
                dry_run=request.dry_run,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )
        except (FormatBridgeError, FileNotFoundError, FileExistsError, KeyError, OSError, ValueError) as exc:
            meta: dict[str, Any] = {}
            if isinstance(exc, FormatBridgeError):
                meta = exc.to_dict()
            return ConversionResult(
                success=False,
                backend="format_sdk",
                target_format=target_label,
                status="failed",
                dry_run=request.dry_run,
                error=str(exc),
                metadata=meta,
                duration_seconds=round(time.monotonic() - t0, 3),
            )

    def _default_output_path(self, request: ConvertRequest) -> Path:
        src = Path(request.source_path)
        suffix = request.preset_id or (request.target_format.value if request.target_format else "converted")
        if request.target_format == TargetFormat.GGUF:
            return src.parent / f"{src.stem}-{suffix}.gguf"
        if request.target_format == TargetFormat.COREML:
            return src.parent / f"{src.stem}-{suffix}.mlpackage"
        return src.parent / f"{src.stem}-{suffix}"

    def _run_gguf(
        self,
        request: ConvertRequest,
        inspection: ModelInspection,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> ConversionResult:
        from .backends.base import (
            ConversionRequest as BaseReq,
            ModelInspection as BaseInsp,
            SourceFormat as BaseSrcFmt,
            TargetFormat as BaseTgtFmt,
        )

        quant = (request.quantization or request.options.get("quant_type") or "Q4_K_M").upper()
        raw_base = request.base_model_path or inspection.base_model_path
        base_req = BaseReq(
            source_path=Path(request.source_path),
            output_path=Path(request.output_path),
            target_format=BaseTgtFmt.GGUF,
            quantization=quant,
            base_model_path=Path(raw_base) if raw_base else None,
            imatrix_path=Path(request.options["imatrix_path"]) if request.options.get("imatrix_path") else None,
            calibration_file=Path(request.options["calibration_file"]) if request.options.get("calibration_file") else None,
            overwrite=request.overwrite,
            dry_run=request.dry_run,
            extra_args=dict(request.options),
        )
        src_fmt: Any = (
            BaseSrcFmt(inspection.format.value)
            if inspection.format.value in BaseSrcFmt._value2member_map_
            else inspection.format
        )
        base_insp = BaseInsp(
            source_path=inspection.path,
            source_format=src_fmt,
            architecture=inspection.architecture,
            model_type=inspection.model_type,
            total_size_bytes=inspection.size_bytes,
            num_parameters=inspection.estimated_params,
            dtype=inspection.dtype,
            extra=inspection.metadata,
        )
        if request.dry_run:
            out_dry = self._gguf.convert(base_req, base_insp, progress_cb=progress_cb, cancel_event=cancel_event)
            return ConversionResult(
                success=True,
                backend="gguf",
                target_format=TargetFormat.GGUF,
                status="dry_run",
                output_path=out_dry,
                dry_run=True,
                plan={"quantization": quant, "source": str(request.source_path)},
            )
        out = self._gguf.convert(base_req, base_insp, progress_cb=progress_cb, cancel_event=cancel_event)
        return ConversionResult(
            success=True,
            backend="gguf",
            target_format=TargetFormat.GGUF,
            output_path=out,
            dry_run=False,
        )

    def _run_lora_merge(
        self,
        request: ConvertRequest,
        inspection: ModelInspection,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> ConversionResult:
        if request.dry_run:
            return ConversionResult(
                success=True,
                backend="lora_merge",
                target_format=TargetFormat.HF_SAFETENSORS,
                status="dry_run",
                output_path=Path(request.output_path),
                dry_run=True,
                plan={
                    "adapter_path": str(request.source_path),
                    "base_model_path": str(request.base_model_path or inspection.base_model_path or ""),
                    "dtype": request.options.get("dtype", "bf16"),
                },
            )
        # Delegate to Swarm-4 LoraMergeBackend
        req_shim = _BackendReqShim(
            source_path=Path(request.source_path),
            output_path=Path(request.output_path),
            source_format=inspection.format,
            target_format=ModelFormat.HF_SAFETENSORS,
            base_model_path=request.base_model_path or inspection.base_model_path,
            options=request.options,
            dry_run=request.dry_run,
        )
        return self._lora.convert(req_shim, dry_run=request.dry_run, cancel_event=cancel_event, progress_cb=progress_cb)

    def _run_gpu_quant(
        self,
        request: ConvertRequest,
        inspection: ModelInspection,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> ConversionResult:
        if request.dry_run:
            return ConversionResult(
                success=True,
                backend="gpu_quant",
                target_format=request.target_format,
                status="dry_run",
                output_path=Path(request.output_path),
                dry_run=True,
                plan={
                    "source_path": str(request.source_path),
                    "target_format": request.target_format.value,
                    "engine": request.options.get("engine", "auto"),
                },
            )
        req_shim = _BackendReqShim(
            source_path=Path(request.source_path),
            output_path=Path(request.output_path),
            source_format=inspection.format,
            target_format=request.target_format,
            base_model_path=request.base_model_path,
            options=request.options,
            dry_run=request.dry_run,
        )
        return self._gpu.convert(req_shim, dry_run=request.dry_run, cancel_event=cancel_event, progress_cb=progress_cb)

    def _run_dense_to_moe(self, request: ConvertRequest) -> ConversionResult:
        moe_req = _BackendReqShim(
            source_model=Path(request.source_path),
            output_dir=Path(request.output_path),
            target_format=TargetFormat.DENSE_TO_MOE,
            options=dict(request.options),
            dry_run=request.dry_run,
        )
        moe_res = self._moe.convert(moe_req)
        metadata = dict(moe_res.metrics or moe_res.metadata)
        healing_note = (
            "Dense-to-MoE split creates uncalibrated router/expert splits (NEEDS_HEALING). "
            "Run a LoRA or router healing fine-tune before production use."
        )
        metadata["needs_healing"] = True
        metadata["healing_note"] = healing_note
        warnings = list(moe_res.warnings)
        healing_warn = f"NEEDS_HEALING: {healing_note}"
        if healing_warn not in warnings:
            warnings.append(healing_warn)
        return ConversionResult(
            success=moe_res.success,
            backend="dense_to_moe",
            target_format=TargetFormat.DENSE_TO_MOE,
            status="dry_run" if request.dry_run else ("completed" if moe_res.success else "failed"),
            output_path=moe_res.output_path,
            dry_run=request.dry_run,
            warnings=warnings,
            plan=dict(moe_res.plan),
            metadata=metadata,
            error=moe_res.error,
        )

    def start_job(self, request: ConvertRequest) -> ConversionJob:
        job_id = f"conv_{uuid.uuid4().hex[:12]}"
        cancel_event = threading.Event()
        job = ConversionJob(
            job_id=job_id,
            status=JobStatus.QUEUED,
            request=request,
            created_at=_utc_now_iso(),
        )
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_event

        def _progress(fraction: float, message: str) -> None:
            norm = fraction / 100.0 if fraction > 1.0 else fraction
            with self._lock:
                job.progress = max(0.0, min(1.0, float(norm)))
                job.message = message

        def _runner() -> ConversionResult:
            with self._lock:
                if cancel_event.is_set() or job.status == JobStatus.CANCELLED:
                    job.status = JobStatus.CANCELLED
                    job.stage = "cancelled"
                    job.finished_at = job.finished_at or _utc_now_iso()
                    cancelled_res = ConversionResult(
                        success=False,
                        target_format=request.target_format or "",
                        status="cancelled",
                        cancelled=True,
                        dry_run=request.dry_run,
                        error="Conversion job cancelled before execution.",
                    )
                    job.result = cancelled_res
                    return cancelled_res
                job.status = JobStatus.RUNNING
                job.started_at = _utc_now_iso()
                job.stage = "running"
            try:
                res = self.run_sync(request, progress_cb=_progress, cancel_event=cancel_event)
                with self._lock:
                    job.result = res
                    job.finished_at = _utc_now_iso()
                    if res.cancelled:
                        job.status = JobStatus.CANCELLED
                        job.stage = "cancelled"
                        job.error = res.error
                    elif res.success:
                        job.status = JobStatus.COMPLETED
                        job.stage = "completed"
                        job.progress = 1.0
                    else:
                        job.status = JobStatus.FAILED
                        job.stage = "failed"
                        job.error = res.error
                return res
            except (ConversionCancelledError, BaseConversionCancelledError) as exc:
                with self._lock:
                    job.status = JobStatus.CANCELLED
                    job.stage = "cancelled"
                    job.error = str(exc)
                    job.finished_at = _utc_now_iso()
                raise
            except Exception as exc:
                with self._lock:
                    job.status = JobStatus.FAILED
                    job.stage = "failed"
                    job.error = str(exc)
                    job.finished_at = _utc_now_iso()
                raise

        future = self._executor.submit(_runner)
        with self._lock:
            self._futures[job_id] = future
        return job

    def get_job(self, job_id: str) -> ConversionJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[ConversionJob]:
        with self._lock:
            return list(self._jobs.values())

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            job = self._jobs.get(job_id)
            future = self._futures.get(job_id)
            if ev is None or job is None:
                return False
            ev.set()
            if job.status == JobStatus.QUEUED:
                if future is not None:
                    future.cancel()
                job.status = JobStatus.CANCELLED
                job.stage = "cancelled"
                job.finished_at = _utc_now_iso()
                job.message = "Cancelled while queued."
            return True


class _BackendReqShim:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)
