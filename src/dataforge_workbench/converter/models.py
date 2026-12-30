"""Core data models, enums, and exceptions for DataForge Model Format Converter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class ModelFormat(StrEnum):
    HF_SAFETENSORS = "hf_safetensors"
    SAFETENSORS = "safetensors"
    PYTORCH_BIN = "pytorch_bin"
    GGUF = "gguf"
    MLX = "mlx"
    LORA_ADAPTER = "lora_adapter"
    DIFFUSERS = "diffusers"
    ONNX = "onnx"
    GPU_INT8 = "gpu_int8"
    GPU_NF4 = "gpu_nf4"
    GPU_FP8 = "gpu_fp8"
    UNKNOWN = "unknown"


# Backwards-compatible alias used by some backend modules
SourceFormat = ModelFormat


class TargetFormat(StrEnum):
    GGUF = "gguf"
    MLX = "mlx"
    GPU_INT8 = "gpu_int8"
    GPU_NF4 = "gpu_nf4"
    GPU_FP8 = "gpu_fp8"
    HF_SAFETENSORS = "hf_safetensors"
    DENSE_TO_MOE = "dense_to_moe"
    ONNX = "onnx"
    COREML = "coreml"
    DIFFUSION_FP8 = "diffusion_fp8"
    AWQ = "awq"
    GPTQ = "gptq"
    EXL2 = "exl2"


ConversionTarget = TargetFormat


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ConversionError(RuntimeError):
    """Base error raised when model conversion fails."""


class ConversionCancelledError(ConversionError):
    """Raised when a conversion job is cancelled."""


class ToolchainMissingError(ConversionError):
    """Raised when a required zero-root conversion toolchain is unavailable."""


def _serialize(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, StrEnum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize(v) for v in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    return obj


@dataclass(slots=True)
class ToolchainStatus:
    backend: str
    available: bool
    version: str | None = None
    binary_paths: dict[str, str] = field(default_factory=dict)
    missing_packages: list[str] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)
    message: str = ""
    install_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(slots=True)
class ModelInspection:
    path: Path
    format: ModelFormat
    size_bytes: int = 0
    shard_count: int = 0
    tensor_count: int = 0
    estimated_params: int = 0
    architecture: str = "unknown"
    model_type: str = "unknown"
    dtype: str = "unknown"
    gguf_version: int | None = None
    has_tokenizer: bool = False
    has_chat_template: bool = False
    base_model_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source_path(self) -> str:
        return str(self.path)

    @property
    def total_size_bytes(self) -> int:
        return self.size_bytes

    def to_dict(self) -> dict[str, Any]:
        data = _serialize(asdict(self))
        data["source_path"] = str(self.path)
        data["total_size_bytes"] = self.size_bytes
        return data


@dataclass(frozen=True, slots=True)
class ConversionPreset:
    id: str
    label: str
    target_format: TargetFormat
    tier: str = "phase1_popular"  # "phase1_popular" | "phase2_advanced"
    quantization: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    requires_lora: bool = False
    supports_imatrix: bool = False
    supports_group_size: bool = False
    supports_moe: bool = False
    default_lossy: bool = True

    @property
    def advanced_only(self) -> bool:
        return self.tier != "phase1_popular"

    def to_dict(self) -> dict[str, Any]:
        data = _serialize(asdict(self))
        data["advanced_only"] = self.advanced_only
        return data


@dataclass(slots=True)
class ConvertRequest:
    source_path: Path | str
    output_path: Path | str | None = None
    target_format: TargetFormat | None = None
    preset_id: str | None = None
    quantization: str | None = None
    base_model_path: Path | str | None = None
    allow_lossy: bool = False
    dry_run: bool = False
    overwrite: bool = False
    options: dict[str, Any] = field(default_factory=dict)
    format_ref: str | None = None
    format_spec: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.source_path, str):
            self.source_path = Path(self.source_path)
        if isinstance(self.output_path, str):
            self.output_path = Path(self.output_path)
        if isinstance(self.target_format, str):
            self.target_format = TargetFormat(self.target_format)

    @property
    def input_path(self) -> Path:
        return Path(self.source_path)

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


ConversionRequest = ConvertRequest


@dataclass(slots=True)
class PreflightIssue:
    code: str
    severity: str  # "error" | "warning"
    message: str

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(slots=True)
class PreflightReport:
    ok: bool
    estimated_output_bytes: int
    estimated_peak_disk_bytes: int
    disk_free_bytes: int
    estimated_ram_gb: float
    issues: list[PreflightIssue] = field(default_factory=list)
    toolchain_ready: bool = True

    @property
    def ready(self) -> bool:
        return self.ok

    @property
    def errors(self) -> list[str]:
        return [i.message for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[str]:
        return [i.message for i in self.issues if i.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        data = _serialize(asdict(self))
        data["ready"] = self.ready
        data["errors"] = self.errors
        data["warnings"] = self.warnings
        return data


@dataclass(slots=True)
class ConversionProgress:
    fraction: float
    stage: str
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(slots=True)
class VerificationSummary:
    status: str  # "PASS" | "WARN" | "FAIL"
    checks: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(slots=True)
class ConversionReceipt:
    model_name: str
    source_format: str
    target_format: str
    output_path: str
    file_size_bytes: int
    sha256_hash: str
    verification_status: str
    preset_id: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(slots=True)
class ConversionResult:
    success: bool
    target_format: TargetFormat | str = ""
    backend: str = "unknown"
    output_path: Path | None = None
    status: str = "completed"
    dry_run: bool = False
    cancelled: bool = False
    duration_seconds: float = 0.0
    output_size_bytes: int = 0
    command_plan: list[list[str]] = field(default_factory=list)
    plan: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    verification: VerificationSummary | None = None
    receipt_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(slots=True)
class ConversionJob:
    job_id: str
    status: JobStatus
    request: ConvertRequest
    progress: float = 0.0
    stage: str = "queued"
    message: str = ""
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    result: ConversionResult | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))
