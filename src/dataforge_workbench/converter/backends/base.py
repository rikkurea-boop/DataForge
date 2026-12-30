from __future__ import annotations

import errno
import logging
import os
import shutil
import tempfile
import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class SourceFormat(StrEnum):
    """Supported input model formats."""

    HF_SAFETENSORS = "hf_safetensors"
    LORA_ADAPTER = "lora_adapter"
    GGUF = "gguf"
    PYTORCH_BIN = "pytorch_bin"


class TargetFormat(StrEnum):
    """Supported output artifact formats."""

    GGUF = "gguf"
    HF_SAFETENSORS = "hf_safetensors"
    MLX = "mlx"
    AWQ = "awq"
    GPTQ = "gptq"


class ConversionError(RuntimeError):
    """Base exception raised when a conversion job fails."""


class ConversionCancelledError(ConversionError):
    """Raised when a conversion job is cancelled via cancel_event."""


class ToolchainMissingError(ConversionError):
    """Raised when required external binaries or scripts are unavailable."""


@dataclass(slots=True)
class ModelInspection:
    """Metadata produced by inspecting a source model directory or artifact."""

    source_path: Path
    source_format: SourceFormat
    architecture: str = ""
    model_type: str = ""
    model_name: str = ""
    num_parameters: int = 0
    total_size_bytes: int = 0
    dtype: str = "float16"
    vocab_size: int | None = None
    context_length: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ConversionRequest:
    """Parameters defining a single model conversion job."""

    source_path: Path
    output_path: Path
    target_format: TargetFormat
    quantization: str = "Q4_K_M"
    outtype: str | None = None
    dry_run: bool = False
    overwrite: bool = True
    threads: int | None = None
    base_model_path: Path | None = None
    merged_model_dir: Path | None = None
    imatrix_path: Path | None = None
    calibration_file: Path | None = None
    imatrix_chunks: int = 100
    imatrix_ctx_size: int = 512
    preserve_quality: bool = True
    force: bool = False
    extra_args: dict[str, Any] = field(default_factory=dict)


ProgressCallback = Callable[[float, str], None]


def emit_progress(
    progress_cb: ProgressCallback | None,
    percent: float,
    message: str,
) -> None:
    """Safely clamp and emit a progress update to the callback."""
    if progress_cb is None:
        return
    clamped = max(0.0, min(100.0, float(percent)))
    try:
        progress_cb(clamped, message)
    except Exception:  # pragma: no cover - callback errors must not abort cleanup
        logger.exception("Progress callback raised an unexpected error")


def _cleanup_path(path: Path) -> None:
    """Best-effort removal of a file or directory tree."""
    if not path.exists() and not path.is_symlink():
        return
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=False)
        else:
            path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to clean up temporary path %s: %s", path, exc)


def safe_atomic_move(
    src: Path,
    dst: Path,
    *,
    overwrite: bool = True,
) -> Path:
    """Atomically move ``src`` to ``dst`` without leaving partial files behind.

    Uses ``os.replace`` directly when source and destination reside on the same
    filesystem. On cross-device moves (``EXDEV``), copies ``src`` into a hidden
    staging artifact inside ``dst.parent``, fsyncs it, atomically replaces
    ``dst``, and removes ``src``.
    """
    src_path = Path(src).resolve()
    dst_path = Path(dst).resolve()

    if not src_path.exists():
        raise FileNotFoundError(f"Source artifact does not exist: {src_path}")

    if dst_path.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists and overwrite=False: {dst_path}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if src_path == dst_path:
        return dst_path

    # Same-filesystem atomic rename/replace
    try:
        if dst_path.is_dir() and not src_path.is_dir():
            raise IsADirectoryError(f"Cannot replace directory {dst_path} with file {src_path}")
        if src_path.is_dir() and dst_path.exists():
            shutil.rmtree(dst_path)
        os.replace(src_path, dst_path)
        _fsync_directory(dst_path.parent)
        return dst_path
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise

    # Cross-device fallback: stage inside destination directory, then os.replace
    stage_name = f".{dst_path.name}.staging-{uuid.uuid4().hex}"
    stage_path = dst_path.parent / stage_name
    try:
        if src_path.is_dir():
            shutil.copytree(src_path, stage_path)
            if dst_path.exists():
                shutil.rmtree(dst_path)
            os.replace(stage_path, dst_path)
        else:
            shutil.copy2(src_path, stage_path)
            _fsync_file(stage_path)
            os.replace(stage_path, dst_path)
        _fsync_directory(dst_path.parent)
        _cleanup_path(src_path)
        return dst_path
    except BaseException:
        _cleanup_path(stage_path)
        raise


def _fsync_file(path: Path) -> None:
    """Flush file data to disk on POSIX/Windows."""
    try:
        with path.open("rb") as fh:
            os.fsync(fh.fileno())
    except OSError:
        pass


def _fsync_directory(path: Path) -> None:
    """Flush directory entry updates on POSIX filesystems."""
    if os.name != "posix":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


@contextmanager
def atomic_output_dir(
    target_dir: Path,
    *,
    prefix: str = ".dataforge_work_",
    keep_on_error: bool = False,
) -> Iterator[Path]:
    """Create an isolated temporary working directory inside ``target_dir``.

    Placing the working directory inside ``target_dir`` guarantees same-filesystem
    atomic moves via ``safe_atomic_move``. All temporary files are guaranteed to
    be cleaned up when the context exits—including on cancellation or exceptions.
    """
    parent = Path(target_dir).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=str(parent)))
    failed = False
    try:
        yield work_dir
    except BaseException:
        failed = True
        raise
    finally:
        if not (failed and keep_on_error):
            _cleanup_path(work_dir)


class ConverterBackend(ABC):
    """Abstract base class for all DataForge model conversion backends."""

    @property
    @abstractmethod
    def backend_id(self) -> str:
        """Unique identifier for this backend (e.g., ``'gguf'``)."""

    @abstractmethod
    def supported_targets(self) -> set[TargetFormat]:
        """Return the set of ``TargetFormat`` values supported by this backend."""

    @abstractmethod
    def check_toolchain(self) -> dict[str, Any]:
        """Inspect local toolchain readiness without requiring root privileges.

        Returns a dictionary with at least:
            - ``available`` (bool): True if all required binaries/scripts are found.
            - ``binary_paths`` (dict[str, str | None]): Discovered executable paths.
            - ``install_hint`` (str): Zero-root installation instructions.
        """

    @abstractmethod
    def estimate_bytes(
        self,
        inspection: ModelInspection,
        request: ConversionRequest,
    ) -> tuple[int, int]:
        """Estimate disk requirements for the conversion job.

        Returns:
            A tuple ``(estimated_output_bytes, estimated_peak_bytes)`` where
            ``estimated_peak_bytes`` accounts for intermediate artifacts during
            conversion.
        """

    @abstractmethod
    def convert(
        self,
        request: ConversionRequest,
        inspection: ModelInspection,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        """Execute the conversion job and return the final output path."""