"""DataForge Universal Model Format Converter package."""

from .benchmark import (
    BenchmarkSummary,
    DriftReport,
    compute_kl_divergence,
    compute_moe_router_entropy,
    compute_top1_agreement,
    evaluate_conversion_drift,
)
from .detector import inspect_model_path
from .models import (
    ConversionCancelledError,
    ConversionError,
    ConversionJob,
    ConversionPreset,
    ConversionProgress,
    ConversionReceipt,
    ConversionResult,
    ConvertRequest,
    JobStatus,
    ModelFormat,
    ModelInspection,
    PreflightIssue,
    PreflightReport,
    TargetFormat,
    ToolchainMissingError,
    ToolchainStatus,
    VerificationSummary,
)
from .preflight import run_preflight
from .presets import CONVERSION_PRESETS, get_preset, list_presets
from .service import ModelConverterService
from .toolchain_manager import (
    ToolchainProbeSpec,
    ToolchainReport,
    discover_toolchain,
    get_zero_root_install_hint,
    probe_all_toolchains,
)
from .verifier import compute_sha256, verify_converted_model, write_conversion_receipt

__all__ = [
    "BenchmarkSummary",
    "CONVERSION_PRESETS",
    "ConversionCancelledError",
    "ConversionError",
    "ConversionJob",
    "ConversionPreset",
    "ConversionProgress",
    "ConversionReceipt",
    "ConversionResult",
    "ConvertRequest",
    "DriftReport",
    "JobStatus",
    "ModelConverterService",
    "ModelFormat",
    "ModelInspection",
    "PreflightIssue",
    "PreflightReport",
    "TargetFormat",
    "ToolchainMissingError",
    "ToolchainProbeSpec",
    "ToolchainReport",
    "ToolchainStatus",
    "VerificationSummary",
    "compute_kl_divergence",
    "compute_moe_router_entropy",
    "compute_sha256",
    "compute_top1_agreement",
    "discover_toolchain",
    "evaluate_conversion_drift",
    "get_preset",
    "get_zero_root_install_hint",
    "inspect_model_path",
    "list_presets",
    "probe_all_toolchains",
    "run_preflight",
    "verify_converted_model",
    "write_conversion_receipt",
]
