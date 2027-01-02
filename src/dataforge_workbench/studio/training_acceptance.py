"""Post-training acceptance gate separating structure, reload, and smoke inference checks."""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dataforge_workbench.security.paths import open_artifact_file, reject_link_ancestors

from .models import StudioError, _workspace_dir
from .weights_codec import _parse_safetensors_header, _parse_tensor_entries

_WEIGHT_FILENAMES = ("adapter_model.safetensors", "adapters.safetensors")
_PROCESSOR_FILENAMES = ("tokenizer_config.json", "preprocessor_config.json", "tokenizer.json", "vocab.json")

CheckStatus = Literal["verified", "failed", "not_checked"]
StructureStatus = Literal["verified", "failed"]
VerificationLevel = Literal["failed", "unverified", "structure_only", "reload_verified", "inference_verified"]

_CALLBACK_ERRORS = (StudioError, OSError, RuntimeError, ValueError, TypeError, ImportError, LookupError, MemoryError)


@dataclass(frozen=True)
class AcceptanceCheckResult:
    """Result separating structural checks, actual reload verification, and smoke inference."""

    passed: bool
    adapter_reload_ok: bool
    processor_reload_ok: bool
    smoke_inference_status: str
    smoke_inference_warning: str | None
    checked_files: tuple[str, ...]
    errors: tuple[str, ...]
    structure_ok: bool = False
    structure_status: StructureStatus = "failed"
    adapter_reload_status: CheckStatus = "not_checked"
    processor_reload_status: CheckStatus = "not_checked"
    reload_status: CheckStatus = "not_checked"
    inference_status: CheckStatus = "not_checked"
    verification_level: VerificationLevel = "failed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "files_verified": self.structure_ok,
            "inference_verified": self.inference_status == "verified",
            "structure_ok": self.structure_ok,
            "structure_status": self.structure_status,
            "adapter_reload_ok": self.adapter_reload_ok,
            "adapter_reload_status": self.adapter_reload_status,
            "processor_reload_ok": self.processor_reload_ok,
            "processor_reload_status": self.processor_reload_status,
            "reload_status": self.reload_status,
            "smoke_inference_status": self.smoke_inference_status,
            "inference_status": self.inference_status,
            "smoke_inference_warning": self.smoke_inference_warning,
            "verification_level": self.verification_level,
            "checked_files": list(self.checked_files),
            "errors": list(self.errors),
        }


def _compute_verification_level(
    *,
    passed: bool,
    structure_status: str,
    reload_status: str,
    inference_status: str,
) -> VerificationLevel:
    if not passed or structure_status == "failed" or reload_status == "failed" or inference_status == "failed":
        return "failed"
    if reload_status == "verified" and inference_status == "verified":
        return "inference_verified"
    if reload_status == "verified":
        return "reload_verified"
    if structure_status == "verified":
        return "structure_only"
    return "unverified"


def normalize_acceptance_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Read new or legacy acceptance dicts without trusting unverified legacy reload booleans."""
    has_explicit_dims = (
        "structure_status" in report
        and "reload_status" in report
        and "inference_status" in report
    )
    errors = list(report.get("errors") or ())
    passed = bool(report.get("passed", False))
    smoke_raw = str(report.get("smoke_inference_status") or "skipped")

    if has_explicit_dims:
        structure_status = str(report["structure_status"])
        adapter_reload_status = str(report.get("adapter_reload_status") or "not_checked")
        processor_reload_status = str(report.get("processor_reload_status") or "not_checked")
        reload_status = str(report["reload_status"])
        inference_status = str(report["inference_status"])
        legacy_unverified = False
    else:
        # Legacy reports conflated structural pass with reload_ok=True when no loader ran.
        structure_status = "verified" if (passed and not errors) else "failed" if errors else "not_checked"
        adapter_reload_status = "not_checked"
        processor_reload_status = "not_checked"
        reload_status = "not_checked"
        if smoke_raw == "passed":
            inference_status = "verified"
        elif smoke_raw == "failed":
            inference_status = "failed"
        else:
            inference_status = "not_checked"
        legacy_unverified = True

    level = _compute_verification_level(
        passed=passed,
        structure_status=structure_status,
        reload_status=reload_status,
        inference_status=inference_status,
    )
    return {
        "passed": passed,
        "files_verified": structure_status == "verified",
        "inference_verified": inference_status == "verified",
        "structure_ok": structure_status == "verified",
        "structure_status": structure_status,
        "adapter_reload_ok": adapter_reload_status == "verified",
        "adapter_reload_status": adapter_reload_status,
        "processor_reload_ok": processor_reload_status == "verified",
        "processor_reload_status": processor_reload_status,
        "reload_status": reload_status,
        "smoke_inference_status": smoke_raw,
        "inference_status": inference_status,
        "smoke_inference_warning": report.get("smoke_inference_warning"),
        "verification_level": "unverified" if legacy_unverified and passed else level,
        "legacy_unverified": legacy_unverified,
        "checked_files": list(report.get("checked_files") or ()),
        "errors": errors,
    }


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    message = str(exc).lower()
    return "out of memory" in message or "oom" in message


def _read_json_mapping(path: Path, label: str) -> Mapping[str, Any]:
    try:
        with open_artifact_file(path) as handle:
            parsed = json.load(handle)
    except FileNotFoundError:
        raise StudioError("DF618", f"Missing required {label}: {path.name}") from None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise StudioError("DF618", f"Invalid {label} ({path.name}): {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise StudioError("DF618", f"{path.name} must be a JSON object")
    return parsed


def _verify_weights_header(path: Path) -> None:
    with open_artifact_file(path) as handle:
        total_bytes = os.fstat(handle.fileno()).st_size
        if total_bytes <= 0:
            raise StudioError("DF618", f"Adapter weights file is empty: {path.name}")
        if path.suffix.lower() == ".gguf":
            spec = struct.Struct("<4sIQQ")
            raw = handle.read(spec.size)
            if len(raw) != spec.size:
                raise StudioError("DF618", f"Truncated GGUF header: {path.name}")
            magic, version, tensors, keys = spec.unpack(raw)
            if magic != b"GGUF" or version not in (2, 3) or not 0 < tensors <= 100_000 or keys > 4096:
                raise StudioError("DF618", f"Invalid GGUF header: {path.name}")
            return
        header, data_start = _parse_safetensors_header(handle, total_bytes=total_bytes)
        entries = _parse_tensor_entries(header)
        max_end = max((off1 for _, _, _, _, off1 in entries), default=0)
        if max_end > total_bytes - data_start:
            raise StudioError("DF618", f"Corrupt safetensors file: tensor data truncated in {path.name}")


def run_training_acceptance_gate(
    output_dir: str | Path,
    *,
    require_processor: bool = True,
    adapter_loader: Callable[[Path], Any] | None = None,
    processor_loader: Callable[[Path], Any] | None = None,
    smoke_runner: Callable[[Any, Any], Any] | None = None,
    fail_on_smoke_error: bool = False,
) -> AcceptanceCheckResult:
    """Verify structure, optional actual reload, and optional smoke inference separately.

    Omitting ``adapter_loader`` / ``processor_loader`` marks reload as ``"not_checked"``
    (and ``*_reload_ok=False``) rather than falsely claiming reload succeeded.
    """
    try:
        root = _workspace_dir(output_dir)
        reject_link_ancestors(root)
    except (OSError, ValueError) as exc:
        raise StudioError("DF618", f"Unsafe training output directory: {exc}") from exc
    if not root.is_dir():
        return AcceptanceCheckResult(
            passed=False,
            structure_ok=False,
            structure_status="failed",
            adapter_reload_ok=False,
            adapter_reload_status="failed",
            processor_reload_ok=False,
            processor_reload_status="failed" if require_processor else "not_checked",
            reload_status="failed",
            smoke_inference_status="skipped",
            inference_status="not_checked",
            smoke_inference_warning=None,
            verification_level="failed",
            checked_files=(),
            errors=(f"Output directory does not exist: {root}",),
        )

    errors: list[str] = []
    checked: list[str] = []

    config_path = root / "adapter_config.json"
    if not config_path.is_file():
        errors.append("Missing required adapter_config.json")
    else:
        try:
            _read_json_mapping(config_path, "adapter_config")
            checked.append("adapter_config.json")
        except StudioError as exc:
            errors.append(exc.message)

    weights_path = next((root / name for name in _WEIGHT_FILENAMES if (root / name).is_file()), None)
    if weights_path is None:
        errors.append("Missing required adapter safetensors weights")
    else:
        try:
            _verify_weights_header(weights_path)
            checked.append(weights_path.name)
        except StudioError as exc:
            errors.append(exc.message)
        except (OSError, ValueError) as exc:
            errors.append(f"Unreadable adapter weights {weights_path.name}: {exc}")

    adapter_structure_ok = not errors
    loaded_adapter: Any = None
    adapter_reload_status: CheckStatus
    if not adapter_structure_ok:
        adapter_reload_status = "failed"
    elif adapter_loader is None:
        adapter_reload_status = "not_checked"
    else:
        try:
            loaded_adapter = adapter_loader(root)
            if loaded_adapter is None:
                adapter_reload_status = "failed"
                errors.append("Adapter reload returned None")
            else:
                adapter_reload_status = "verified"
        except _CALLBACK_ERRORS as exc:
            adapter_reload_status = "failed"
            errors.append(f"Adapter reload failed: {exc}")

    processor_file = next((root / name for name in _PROCESSOR_FILENAMES if (root / name).is_file()), None)
    processor_structure_ok = True
    processor_reload_status: CheckStatus = "not_checked"
    loaded_processor: Any = None
    if require_processor:
        if processor_file is None:
            processor_structure_ok = False
            processor_reload_status = "failed"
            errors.append("Missing tokenizer or processor configuration artifact")
        else:
            try:
                _read_json_mapping(processor_file, "processor config")
                checked.append(processor_file.name)
            except StudioError as exc:
                processor_structure_ok = False
                processor_reload_status = "failed"
                errors.append(exc.message)
        if processor_structure_ok:
            if processor_loader is None:
                processor_reload_status = "not_checked"
            else:
                try:
                    loaded_processor = processor_loader(root)
                    if loaded_processor is None:
                        processor_reload_status = "failed"
                        errors.append("Processor/tokenizer reload returned None")
                    else:
                        processor_reload_status = "verified"
                except _CALLBACK_ERRORS as exc:
                    processor_reload_status = "failed"
                    errors.append(f"Processor/tokenizer reload failed: {exc}")

    structure_ok = adapter_structure_ok and processor_structure_ok
    structure_status: StructureStatus = "verified" if structure_ok else "failed"

    if adapter_reload_status == "failed" or processor_reload_status == "failed":
        reload_status: CheckStatus = "failed"
    elif adapter_reload_status == "verified" and (not require_processor or processor_reload_status == "verified"):
        reload_status = "verified"
    else:
        reload_status = "not_checked"

    adapter_reload_ok = adapter_reload_status == "verified"
    processor_reload_ok = processor_reload_status == "verified"
    passed = structure_ok and reload_status != "failed" and not errors

    smoke_status = "skipped"
    inference_status: CheckStatus = "not_checked"
    smoke_warning: str | None = None
    if passed and smoke_runner is not None:
        try:
            smoke_runner(loaded_adapter, loaded_processor)
            smoke_status = "passed"
            inference_status = "verified"
        except _CALLBACK_ERRORS as exc:
            if _is_oom_error(exc):
                smoke_status = "oom_skipped"
                inference_status = "not_checked"
                smoke_warning = f"Smoke inference skipped due to memory pressure (adapter preserved): {exc}"
            else:
                smoke_status = "failed"
                inference_status = "failed"
                smoke_warning = f"Smoke inference failed: {exc}"
                if fail_on_smoke_error:
                    passed = False
                    errors.append(smoke_warning)

    level = _compute_verification_level(
        passed=passed,
        structure_status=structure_status,
        reload_status=reload_status,
        inference_status=inference_status,
    )
    return AcceptanceCheckResult(
        passed=passed,
        structure_ok=structure_ok,
        structure_status=structure_status,
        adapter_reload_ok=adapter_reload_ok,
        adapter_reload_status=adapter_reload_status,
        processor_reload_ok=processor_reload_ok,
        processor_reload_status=processor_reload_status,
        reload_status=reload_status,
        smoke_inference_status=smoke_status,
        inference_status=inference_status,
        smoke_inference_warning=smoke_warning,
        verification_level=level,
        checked_files=tuple(checked),
        errors=tuple(errors),
    )
