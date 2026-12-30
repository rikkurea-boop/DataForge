"""Preflight estimator and fail-closed safety gate for model conversion."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .models import (
    ConvertRequest,
    ModelFormat,
    ModelInspection,
    PreflightIssue,
    PreflightReport,
    TargetFormat,
)

# Approximate output size ratio relative to FP16/BF16 source weights
_TARGET_SIZE_FACTORS: dict[TargetFormat, float] = {
    TargetFormat.GGUF: 0.35,
    TargetFormat.MLX: 0.32,
    TargetFormat.GPU_INT8: 0.55,
    TargetFormat.GPU_NF4: 0.32,
    TargetFormat.GPU_FP8: 0.52,
    TargetFormat.HF_SAFETENSORS: 1.0,
    TargetFormat.DENSE_TO_MOE: 1.05,
    TargetFormat.ONNX: 0.55,
    TargetFormat.COREML: 0.45,
    TargetFormat.DIFFUSION_FP8: 0.55,
    TargetFormat.AWQ: 0.30,
    TargetFormat.GPTQ: 0.30,
    TargetFormat.EXL2: 0.30,
}


def _quant_size_factor(target: TargetFormat, quantization: str | None) -> float:
    q = (quantization or "").strip().upper()
    if target == TargetFormat.GGUF:
        if q in {"F16", "BF16"}:
            return 1.0
        if q in {"Q8_0"}:
            return 0.55
        if q in {"Q6_K"}:
            return 0.43
        if q in {"Q5_K_M", "Q5_K_S"}:
            return 0.38
        if q in {"Q4_K_M", "Q4_0", "IQ4_XS", "IQ4_NL"}:
            return 0.32
        if q.startswith("IQ3") or q.startswith("IQ2"):
            return 0.24
    if target == TargetFormat.MLX:
        if "8" in q:
            return 0.55
        if "6" in q:
            return 0.42
        if "FP16" in q or "BF16" in q:
            return 1.0
        return 0.32
    return _TARGET_SIZE_FACTORS.get(target, 0.5)


def run_preflight(
    request: ConvertRequest,
    inspection: ModelInspection,
    available_backends: dict[str, dict[str, Any]] | None = None,
) -> PreflightReport:
    """Validate format compatibility, disk headroom, RAM estimate, and toolchain status."""
    issues: list[PreflightIssue] = []
    target = request.target_format

    if target is None:
        issues.append(
            PreflightIssue(
                code="MISSING_TARGET",
                severity="error",
                message="Chưa chỉ định target_format hoặc preset_id hợp lệ.",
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

    # 1. Incompatible / lossy / empty gates
    if inspection.size_bytes <= 0:
        issues.append(
            PreflightIssue(
                code="EMPTY_SOURCE_MODEL",
                severity="error",
                message=f"Model nguồn rỗng (0 bytes) tại {inspection.path}.",
            )
        )

    if inspection.format == ModelFormat.UNKNOWN:
        issues.append(
            PreflightIssue(
                code="UNKNOWN_SOURCE_FORMAT",
                severity="error",
                message=f"Không nhận diện được định dạng model nguồn tại {inspection.path}.",
            )
        )

    if (inspection.format == ModelFormat.GGUF and target != TargetFormat.GGUF) or (
        inspection.format == ModelFormat.MLX and target == TargetFormat.GGUF
    ):
        transition = f"{inspection.format.value} -> {target.value}"
        if not request.allow_lossy:
            issues.append(
                PreflightIssue(
                    code="LOSSY_DEQUANTIZATION_BLOCKED",
                    severity="error",
                    message=(
                        f"Chặn chuyển đổi mất mát {transition} (dequantization làm suy giảm chất lượng). "
                        "Bật allow_lossy=True nếu thực sự muốn ép thực hiện."
                    ),
                )
            )
        else:
            issues.append(
                PreflightIssue(
                    code="LOSSY_DEQUANTIZATION_WARNING",
                    severity="warning",
                    message=f"Cảnh báo: Chuyển đổi {transition} là quá trình mất mát chất lượng.",
                )
            )

    if inspection.format == ModelFormat.DIFFUSERS and target in {
        TargetFormat.GGUF,
        TargetFormat.MLX,
        TargetFormat.DENSE_TO_MOE,
    }:
        issues.append(
            PreflightIssue(
                code="MODALITY_MISMATCH",
                severity="error",
                message=(
                    f"Model Diffusion/Diffusers không thể chuyển thẳng sang định dạng LLM ({target.value}). "
                    "Hãy dùng bộ chuyển đổi Diffusion (FP16/BF16/FP8 UNet giữ nguyên VAE FP16)."
                ),
            )
        )

    if inspection.format == ModelFormat.LORA_ADAPTER and not (
        request.base_model_path or inspection.base_model_path
    ):
        issues.append(
            PreflightIssue(
                code="MISSING_BASE_MODEL",
                severity="error",
                message="LoRA adapter yêu cầu cung cấp base_model_path để hợp nhất trước khi chuyển đổi.",
            )
        )

    # 2. Disk & RAM estimates
    factor = _quant_size_factor(target, request.quantization)
    source_bytes = max(0, inspection.size_bytes)
    estimated_output_bytes = int(source_bytes * factor)
    # GGUF often writes an intermediate F16/BF16 GGUF before quantizing
    temp_overhead = source_bytes if target == TargetFormat.GGUF and factor < 0.95 else int(estimated_output_bytes * 0.25)
    estimated_peak_disk_bytes = estimated_output_bytes + temp_overhead
    estimated_ram_gb = (
        0.0
        if source_bytes == 0
        else round(max(1.0, (source_bytes / (1024**3)) * 1.25), 2)
    )

    check_dir = Path(request.output_path).parent if request.output_path else inspection.path.parent
    while not check_dir.exists() and check_dir != check_dir.parent:
        check_dir = check_dir.parent
    disk_check_failed = False
    try:
        disk_free_bytes = shutil.disk_usage(check_dir).free
    except OSError as exc:
        disk_free_bytes = 0
        disk_check_failed = True
        issues.append(
            PreflightIssue(
                code="DISK_CHECK_FAILED",
                severity="error",
                message=f"Không thể kiểm tra dung lượng đĩa trống tại {check_dir}: {exc}",
            )
        )

    if not disk_check_failed and estimated_peak_disk_bytes > disk_free_bytes:
        issues.append(
            PreflightIssue(
                code="INSUFFICIENT_DISK",
                severity="error",
                message=(
                    f"Không đủ dung lượng đĩa trống: cần tối đa {estimated_peak_disk_bytes / (1024**3):.2f} GB, "
                    f"hiện còn {disk_free_bytes / (1024**3):.2f} GB."
                ),
            )
        )

    # 3. Toolchain availability (zero-root)
    toolchain_ready = True
    if available_backends is not None:
        tc = available_backends.get(target.value)
        if tc is None or not bool(tc.get("available", False)):
            toolchain_ready = False
            hint = (
                (tc.get("install_hint") or tc.get("message"))
                if tc is not None
                else None
            ) or "Cài đặt công cụ vào venv cục bộ (không cần root)."
            issues.append(
                PreflightIssue(
                    code="TOOLCHAIN_UNAVAILABLE",
                    severity="warning" if request.dry_run else "error",
                    message=f"Thiếu toolchain cho {target.value}: {hint}",
                )
            )

    has_error = any(i.severity == "error" for i in issues)
    return PreflightReport(
        ok=not has_error,
        estimated_output_bytes=estimated_output_bytes,
        estimated_peak_disk_bytes=estimated_peak_disk_bytes,
        disk_free_bytes=disk_free_bytes,
        estimated_ram_gb=estimated_ram_gb,
        issues=issues,
        toolchain_ready=toolchain_ready,
    )
