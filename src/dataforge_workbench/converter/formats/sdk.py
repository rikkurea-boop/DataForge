"""Developer SDK helpers for registering and scaffolding custom format adapters (DF-169).

Security invariant:
- Model files can NEVER auto-register executable Python code.
- Only explicit Python caller code may invoke register_external_adapter().
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .api import FormatAdapter
from .conformance import run_conformance_suite
from .registry import FormatRegistry


def compute_adapter_digest(file_path: str | Path) -> str:
    """Compute SHA-256 digest of an adapter Python file for pinning in isolated workers."""
    p = Path(file_path).resolve(strict=True)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def register_external_adapter(
    registry: FormatRegistry,
    adapter: FormatAdapter,
    *,
    verify_conformance: bool = False,
) -> dict[str, Any]:
    """Explicitly register a Python-authored adapter in the caller's process-local registry."""
    if not isinstance(adapter, FormatAdapter):
        raise TypeError("Expected a FormatAdapter instance")
    report: dict[str, Any] = {"registered": False, "format_ref": str(adapter.ref)}
    if verify_conformance:
        conf = run_conformance_suite(adapter)
        report["conformance"] = conf
        if not conf["passed"]:
            raise ValueError(f"Adapter conformance failed for {adapter.ref}: {conf['checks']}")
    registry.register(adapter)
    report["registered"] = True
    return report


def create_adapter_skeleton(namespace: str, name: str, version: str = "0.1.0", magic: bytes = b"CUSTFMT1") -> str:
    """Generate a minimal, dependency-free custom adapter Python module skeleton."""
    if len(magic) < 4:
        raise ValueError("magic must be at least 4 bytes")
    return f'''"""Custom DataForge format adapter: {namespace}.{name}@{version}."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

from dataforge_workbench.converter.formats.api import FormatAdapter, FormatRef, TensorInfo

MAGIC = {magic!r}


class CustomReader:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def inspect(self) -> Mapping[str, object]:
        raise NotImplementedError

    def iter_tensors(self) -> Iterator[TensorInfo]:
        raise NotImplementedError

    def read_range(self, name: str, offset: int, length: int) -> bytes:
        raise NotImplementedError


class CustomWriter:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def begin(self, metadata: Mapping[str, object]) -> None:
        raise NotImplementedError

    def append(self, tensor: TensorInfo, offset: int, data: bytes) -> None:
        raise NotImplementedError

    def finalize(self) -> None:
        raise NotImplementedError

    def abort(self) -> None:
        self.path.unlink(missing_ok=True)


def build_adapter() -> FormatAdapter:
    return FormatAdapter(
        ref=FormatRef("{namespace}", "{name}", "{version}"),
        magic=MAGIC,
        reader=CustomReader,
        writer=CustomWriter,
        random_access=True,
        codecs=("raw",),
        runtimes=("python_decode",),
    )
'''
