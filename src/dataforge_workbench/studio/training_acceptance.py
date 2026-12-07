"""Post-training reload acceptance gate decoupled from optional smoke inference."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import open_artifact_file, reject_link_ancestors

from .models import StudioError, _workspace_dir

_WEIGHT_FILENAMES = ("adapter_model.safetensors", "adapters.safetensors")
_PROCESSOR_FILENAMES = ("tokenizer_config.json", "preprocessor_config.json", "tokenizer.json", "vocab.json")


_CALLBACK_ERRORS = (StudioError, OSError, RuntimeError, ValueError, TypeError, ImportError, LookupError, MemoryError)


@dataclass(frozen=True)
class AcceptanceCheckResult:
    """Result of mandatory adapter/processor reload verification plus optional smoke inference."""

    passed: bool
    adapter_reload_ok: bool
    processor_reload_ok: bool
    smoke_inference_status: str
    smoke_inference_warning: str | None
    checked_files: tuple[str, ...]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "adapter_reload_ok": self.adapter_reload_ok,
            "processor_reload_ok": self.processor_reload_ok,
            "smoke_inference_status": self.smoke_inference_status,
            "smoke_inference_warning": self.smoke_inference_warning,
            "checked_files": list(self.checked_files),
            "errors": list(self.errors),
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


def run_training_acceptance_gate(
    output_dir: str | Path,
    *,
    require_processor: bool = True,
    adapter_loader: Callable[[Path], Any] | None = None,
    processor_loader: Callable[[Path], Any] | None = None,
    smoke_runner: Callable[[Any, Any], Any] | None = None,
    fail_on_smoke_error: bool = False,
) -> AcceptanceCheckResult:
    """Verify trained adapter/processor reloadability without risking OOM loss on smoke inference."""
    try:
        root = _workspace_dir(output_dir)
        reject_link_ancestors(root)
    except (OSError, ValueError) as exc:
        raise StudioError("DF618", f"Unsafe training output directory: {exc}") from exc
    if not root.is_dir():
        return AcceptanceCheckResult(
            passed=False,
            adapter_reload_ok=False,
            processor_reload_ok=False,
            smoke_inference_status="skipped",
            smoke_inference_warning=None,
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
            with open_artifact_file(weights_path) as handle:
                header = handle.read(8)
            if not header:
                errors.append(f"Adapter weights file is empty: {weights_path.name}")
            else:
                checked.append(weights_path.name)
        except (OSError, ValueError) as exc:
            errors.append(f"Unreadable adapter weights {weights_path.name}: {exc}")

    loaded_adapter: Any = None
    adapter_reload_ok = not errors
    if adapter_reload_ok and adapter_loader is not None:
        try:
            loaded_adapter = adapter_loader(root)
        except _CALLBACK_ERRORS as exc:
            adapter_reload_ok = False
            errors.append(f"Adapter reload failed: {exc}")

    processor_file = next((root / name for name in _PROCESSOR_FILENAMES if (root / name).is_file()), None)
    processor_reload_ok = True
    loaded_processor: Any = None
    if require_processor:
        if processor_file is None:
            processor_reload_ok = False
            errors.append("Missing tokenizer or processor configuration artifact")
        else:
            try:
                _read_json_mapping(processor_file, "processor config")
                checked.append(processor_file.name)
            except StudioError as exc:
                processor_reload_ok = False
                errors.append(exc.message)
        if processor_reload_ok and processor_loader is not None:
            try:
                loaded_processor = processor_loader(root)
            except _CALLBACK_ERRORS as exc:
                processor_reload_ok = False
                errors.append(f"Processor/tokenizer reload failed: {exc}")

    passed = adapter_reload_ok and processor_reload_ok and not errors
    smoke_status = "skipped"
    smoke_warning: str | None = None
    if passed and smoke_runner is not None:
        try:
            smoke_runner(loaded_adapter, loaded_processor)
            smoke_status = "passed"
        except _CALLBACK_ERRORS as exc:
            if _is_oom_error(exc):
                smoke_status = "oom_skipped"
                smoke_warning = f"Smoke inference skipped due to memory pressure (adapter preserved): {exc}"
            else:
                smoke_status = "failed"
                smoke_warning = f"Smoke inference failed: {exc}"
                if fail_on_smoke_error:
                    passed = False
                    errors.append(smoke_warning)

    return AcceptanceCheckResult(
        passed=passed,
        adapter_reload_ok=adapter_reload_ok,
        processor_reload_ok=processor_reload_ok,
        smoke_inference_status=smoke_status,
        smoke_inference_warning=smoke_warning,
        checked_files=tuple(checked),
        errors=tuple(errors),
    )
