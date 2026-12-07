from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any, BinaryIO

_MAX_REQUEST_BYTES = 64 * 1024
_MAX_REQUIREMENTS = 128
_REQUIREMENT = re.compile(r"^[A-Za-z0-9_.-]+==[A-Za-z0-9][A-Za-z0-9.+!-]*$")
_MODULE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")


def run(input_stream: BinaryIO) -> int:
    operation = "request"
    try:
        operation, target, wheelhouse, requirements, capability = _read_request(input_stream)
        if not requirements:
            return 0
        from pip._internal.cli.main import main as pip_main

        if operation == "download":
            arguments = [
                "download",
                "--disable-pip-version-check",
                "--no-input",
                "--no-cache-dir",
                "--only-binary=:all:",
                "--retries",
                "0",
                "--timeout",
                "30",
                "--index-url",
                "https://pypi.org/simple",
                "--dest",
                str(target),
                *requirements,
            ]
        else:
            assert wheelhouse is not None
            arguments = [
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "--no-cache-dir",
                "--only-binary=:all:",
                "--no-index",
                "--find-links",
                str(wheelhouse),
                "--target",
                str(target),
                *requirements,
            ]
        result = int(
            pip_main(arguments)
        )
        if result != 0 or operation != "install" or capability is None:
            return result
        sys.path.insert(0, str(target))
        try:
            try:
                check_result = int(pip_main(["check"]))
            except Exception as exc:  # noqa: BLE001 - only a safe failure class crosses the worker boundary.
                sys.stderr.write(
                    f"verification_category=pip_check; error_type={type(exc).__name__}\n"
                )
                return 1
            if check_result != 0:
                sys.stderr.write(
                    f"verification_category=pip_check; exit_code={check_result}\n"
                )
                return check_result
            for module in {
                "documents": ("docling",),
                "asr": ("faster_whisper", "ctranslate2", "av"),
            }[capability]:
                try:
                    importlib.import_module(module)
                except Exception as exc:  # noqa: BLE001 - do not serialize exception text.
                    missing_module = getattr(exc, "name", None)
                    missing_detail = (
                        f"; missing_module={missing_module}"
                        if isinstance(exc, ModuleNotFoundError)
                        and isinstance(missing_module, str)
                        and _MODULE_NAME.fullmatch(missing_module)
                        else ""
                    )
                    sys.stderr.write(
                        f"verification_category=import; module={module}; "
                        f"error_type={type(exc).__name__}{missing_detail}\n"
                    )
                    return 1
            return 0
        finally:
            sys.path.remove(str(target))
    except Exception as exc:  # noqa: BLE001 - only the exception class crosses the worker boundary.
        sys.stderr.write(
            f"failure_category=package_worker; operation={operation}; "
            f"error_type={type(exc).__name__}\n"
        )
        return 1


def _read_request(
    stream: BinaryIO,
) -> tuple[str, Path, Path | None, list[str], str | None]:
    raw = stream.readline(_MAX_REQUEST_BYTES + 1)
    if not raw or len(raw) > _MAX_REQUEST_BYTES or not raw.endswith(b"\n"):
        raise ValueError("package worker request is invalid")
    value = json.loads(raw[:-1].decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict) or set(value) != {
        "operation", "environment", "target", "requirements", "capability"
    }:
        raise ValueError("package worker request fields are invalid")
    operation = value["operation"]
    if not isinstance(operation, str) or operation not in {"download", "install"}:
        raise ValueError("package worker operation is invalid")
    environment = _managed_directory(value["environment"])
    target = _managed_directory(value["target"])
    wheelhouse = environment / ".wheelhouse"
    expected_target = (
        wheelhouse
        if operation == "download"
        else environment
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if target != expected_target or any(target.iterdir()):
        raise ValueError("package worker target is unavailable")
    requirements = value["requirements"]
    if (
        not isinstance(requirements, list)
        or len(requirements) > _MAX_REQUIREMENTS
        or any(
            not isinstance(item, str)
            or len(item) > 256
            or not _REQUIREMENT.fullmatch(item)
            for item in requirements
        )
        or len(set(requirements)) != len(requirements)
    ):
        raise ValueError("package worker requirements are invalid")
    capability = value["capability"]
    if capability is not None and (
        not isinstance(capability, str) or capability not in {"documents", "asr"}
    ):
        raise ValueError("package worker capability is invalid")
    if (operation == "download" and capability is not None) or (
        operation == "install" and capability is not None and not requirements
    ):
        raise ValueError("package worker capability requirements are empty")
    if operation == "install":
        _validate_wheelhouse(wheelhouse)
    return operation, target, wheelhouse if operation == "install" else None, requirements, capability


def _managed_directory(value: Any) -> Path:
    if not isinstance(value, str) or not value or len(value) > 4096 or "\x00" in value:
        raise ValueError("package worker path is invalid")
    path = Path(value)
    if (
        not path.is_absolute()
        or path.is_symlink()
        or not path.is_dir()
        or path.resolve() != path.absolute()
    ):
        raise ValueError("package worker path is unavailable")
    return path


def _validate_wheelhouse(wheelhouse: Path) -> None:
    if wheelhouse.is_symlink() or not wheelhouse.is_dir():
        raise ValueError("package worker wheelhouse is unavailable")
    files = tuple(wheelhouse.iterdir())
    if not files or len(files) > 4096 or any(
        file.is_symlink() or not file.is_file() or file.suffix != ".whl" for file in files
    ):
        raise ValueError("package worker wheelhouse is invalid")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("package worker request has duplicate keys")
        result[key] = value
    return result
