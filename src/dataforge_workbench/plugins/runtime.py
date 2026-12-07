from __future__ import annotations

import importlib
import os
import re
import site
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .sdk import serve as serve_plugin

Handler = Callable[[str, dict[str, object]], dict[str, object]]


def _sample(operation: str, payload: dict[str, object]) -> dict[str, object]:
    if operation == "health":
        return {"state": "healthy"}
    if operation != "process":
        raise ValueError("unsupported operation")
    text = payload.get("text")
    if not isinstance(text, str):
        raise TypeError("invalid sample input")
    return {"text": text.upper()}


def _crash(operation: str, _payload: dict[str, object]) -> dict[str, object]:
    if operation == "health":
        return {"state": "healthy"}
    os._exit(17)


def _slow(operation: str, payload: dict[str, object]) -> dict[str, object]:
    if operation == "health":
        return {"state": "healthy"}
    delay = payload.get("delay_seconds", 0.0)
    if not isinstance(delay, (int, float)) or isinstance(delay, bool) or not 0 <= delay <= 2:
        raise ValueError("invalid delay")
    time.sleep(delay)
    return {"state": "complete"}


def _direct_url(operation: str, payload: dict[str, object]) -> dict[str, object]:
    if operation == "health":
        return {"state": "healthy"}
    from .url_plugins import direct_url_operation

    return direct_url_operation(operation, payload)


def _web_content(operation: str, payload: dict[str, object]) -> dict[str, object]:
    if operation == "health":
        return {"state": "healthy"}
    from .url_plugins import web_content_operation

    return web_content_operation(operation, payload)


def _capability(operation: str, _payload: dict[str, object]) -> dict[str, object]:
    if operation == "health":
        return {"state": "healthy"}
    if operation == "capabilities":
        return {"state": "managed"}
    raise ValueError("unsupported operation")


_ENTRYPOINTS: dict[str, Handler] = {
    "builtin.sample": _sample,
    "builtin.test_crash": _crash,
    "builtin.test_slow": _slow,
    "builtin.direct_url": _direct_url,
    "builtin.web_content": _web_content,
    "builtin.documents": _capability,
    "builtin.media": _capability,
    "builtin.asr": _capability,
}
_PYTHON_ENTRYPOINT = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)
_CAPABILITIES = {
    "builtin.direct_url": ["source.url.inspect", "source.url.direct-file", "extract.text"],
    "builtin.web_content": ["source.url.inspect", "source.url.web", "extract.text"],
    "builtin.documents": ["extract.document"],
    "builtin.media": ["extract.media"],
    "builtin.asr": ["asr"],
}


def serve(entrypoint: str) -> int:
    handler = _ENTRYPOINTS.get(entrypoint)
    if handler is None:
        return 2
    return serve_plugin(
        handler,
        capabilities=_CAPABILITIES.get(entrypoint, ["transform"]),
    )


def serve_python(
    entrypoint: str,
    runtime_dir: str,
    environment_dir: str,
    capabilities: tuple[str, ...],
) -> int:
    if _PYTHON_ENTRYPOINT.fullmatch(entrypoint) is None:
        return 2
    runtime = Path(runtime_dir)
    environment = Path(environment_dir)
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_packages = environment / "lib" / version / "site-packages"
    if (
        not runtime.is_dir()
        or runtime.is_symlink()
        or not site_packages.is_dir()
        or site_packages.is_symlink()
    ):
        return 2
    site.addsitedir(str(site_packages))
    sys.path.insert(0, str(runtime))
    module_name, function_name = entrypoint.split(":", 1)
    try:
        handler = getattr(importlib.import_module(module_name), function_name)
        if not callable(handler):
            return 2
        return serve_plugin(handler, capabilities=capabilities)
    except Exception:  # noqa: BLE001 - plugin import failures stay inside the child.
        return 2
