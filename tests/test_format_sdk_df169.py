"""Tests for DF-169: Python SDK, conformance suite, and external DFX2 adapter."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from dataforge_workbench.converter.formats.conformance import run_conformance_suite
from dataforge_workbench.converter.formats.registry import FormatRegistry
from dataforge_workbench.converter.formats.sdk import (
    compute_adapter_digest,
    create_adapter_skeleton,
    register_external_adapter,
)

_ADAPTER_PATH = Path(__file__).resolve().parents[1] / "examples" / "custom_format_adapter" / "dfx2_adapter.py"


def _load_dfx2_module():
    spec = importlib.util.spec_from_file_location("dfx2_adapter", _ADAPTER_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_external_dfx2_adapter_passes_conformance():
    mod = _load_dfx2_module()
    adapter = mod.build_adapter()
    reg = FormatRegistry()
    report = register_external_adapter(reg, adapter, verify_conformance=True)
    assert report["registered"] is True
    assert report["conformance"]["passed"] is True
    assert all(c["passed"] for c in report["conformance"]["checks"])
    # Verify digest computation is deterministic
    d1 = compute_adapter_digest(_ADAPTER_PATH)
    d2 = compute_adapter_digest(_ADAPTER_PATH)
    assert len(d1) == 64 and d1 == d2


def test_conformance_rejects_bad_adapter_type():
    reg = FormatRegistry()
    with pytest.raises(TypeError):
        register_external_adapter(reg, object())  # type: ignore[arg-type]


def test_skeleton_compiles_as_valid_python():
    src = create_adapter_skeleton("acme", "my_fmt", "0.2.0", b"ACMEFMT1")
    code = compile(src, "my_fmt.py", "exec")
    ns: dict[str, object] = {}
    exec(code, ns)
    adapter = ns["build_adapter"]()  # type: ignore[operator]
    assert str(adapter.ref) == "acme.my_fmt@0.2.0"


def test_model_bytes_cannot_auto_register_adapter():
    reg = FormatRegistry()
    with pytest.raises(LookupError, match="FORMAT_UNKNOWN"):
        reg.detect(b"DFX2FMT!" + b"\x00" * 16)
    assert run_conformance_suite(_load_dfx2_module().build_adapter())["passed"] is True
    # Detecting in original registry still fails (no side-effect registration)
    with pytest.raises(LookupError, match="FORMAT_UNKNOWN"):
        reg.detect(b"DFX2FMT!" + b"\x00" * 16)
