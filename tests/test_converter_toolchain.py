"""Unit tests for zero-root converter toolchain discovery and health probes."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import inspect
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.converter import toolchain_manager as tm
from dataforge_workbench.converter.toolchain_manager import (
    TOOLCHAIN_SPECS,
    PlatformPreference,
    ToolchainKind,
    ToolchainProbeSpec,
    ToolchainReport,
    discover_toolchain,
    get_probe_spec,
    get_zero_root_install_hint,
    list_toolchain_names,
    probe_all_toolchains,
)

EXPECTED_TOOLCHAINS = {
    "llama-quantize",
    "llama-imatrix",
    "convert_hf_to_gguf",
    "gguf",
    "mlx_lm",
    "torch",
    "transformers",
    "peft",
    "bitsandbytes",
    "torchao",
    "optimum-cli",
    "onnx",
    "onnxruntime",
    "coremltools",
    "autoawq",
    "gptqmodel",
    "auto_gptq",
    "exllamav2",
    "diffusers",
    "safetensors",
}


def test_registry_covers_all_required_toolchains() -> None:
    names = set(list_toolchain_names())
    assert names == EXPECTED_TOOLCHAINS
    assert len(TOOLCHAIN_SPECS) == len(EXPECTED_TOOLCHAINS)

    spec = get_probe_spec("mlx_lm")
    assert isinstance(spec, ToolchainProbeSpec)
    assert spec.kind == ToolchainKind.PYTHON
    assert spec.to_dict()["name"] == "mlx_lm"

    with pytest.raises(KeyError, match="Unknown toolchain"):
        get_probe_spec("nonexistent-toolchain")


def test_probe_all_toolchains_returns_reports_for_every_spec(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(tm, "DEFAULT_TOOLCHAIN_ROOT", tmp_path / "empty_toolchains")
    monkeypatch.delenv(tm.ENV_LLAMA_CPP_DIR, raising=False)
    monkeypatch.delenv(tm.ENV_TOOLCHAIN_DIR, raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "venv" / "bin" / "python"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

    reports = probe_all_toolchains(system="Darwin", machine="arm64")
    assert set(reports.keys()) == EXPECTED_TOOLCHAINS
    for name, report in reports.items():
        assert isinstance(report, ToolchainReport)
        assert report.name == name
        assert report.available is False
        assert report.healthy is False
        assert report.source == "missing"
        assert report.install_hint
        serialized = report.to_dict()
        assert serialized["name"] == name
        assert serialized["available"] is False


def test_binary_and_script_discovery_with_mocked_shutil_which(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(tm, "DEFAULT_TOOLCHAIN_ROOT", tmp_path / "empty_toolchains")
    monkeypatch.delenv(tm.ENV_LLAMA_CPP_DIR, raising=False)
    monkeypatch.delenv(tm.ENV_TOOLCHAIN_DIR, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "venv" / "bin" / "python"))

    fake_paths = {
        "llama-quantize": "/opt/tester/.local/bin/llama-quantize",
        "llama-imatrix": "/opt/tester/.local/bin/llama-imatrix",
        "convert_hf_to_gguf.py": "/opt/tester/.dataforge/toolchains/llama.cpp/convert_hf_to_gguf.py",
        "optimum-cli": "/opt/tester/.venv/bin/optimum-cli",
    }
    monkeypatch.setattr(shutil, "which", lambda name: fake_paths.get(name))
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda pkg: "1.23.0" if pkg == "optimum" else (_ for _ in ()).throw(
            importlib.metadata.PackageNotFoundError(pkg)
        ),
    )

    quantize = discover_toolchain("llama-quantize")
    assert quantize.available is True
    assert quantize.healthy is True
    assert quantize.path == fake_paths["llama-quantize"]
    assert quantize.source == "path"

    imatrix = discover_toolchain("llama-imatrix")
    assert imatrix.available is True
    assert imatrix.path == fake_paths["llama-imatrix"]

    convert_script = discover_toolchain("convert_hf_to_gguf")
    assert convert_script.available is True
    assert convert_script.kind == "script"
    assert convert_script.path == fake_paths["convert_hf_to_gguf.py"]

    optimum = discover_toolchain("optimum-cli")
    assert optimum.available is True
    assert optimum.healthy is True
    assert optimum.version == "1.23.0"
    assert optimum.path == fake_paths["optimum-cli"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX chmod executable bit check not enforceable on Windows")
def test_user_space_llama_cpp_dir_discovery_without_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    llama_dir = tmp_path / "llama.cpp"
    build_bin = llama_dir / "build" / "bin"
    build_bin.mkdir(parents=True)

    quantize_bin = build_bin / "llama-quantize"
    quantize_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    quantize_bin.chmod(0o755)

    non_exec = build_bin / "llama-imatrix"
    non_exec.write_text("not executable", encoding="utf-8")
    non_exec.chmod(0o644)

    script = llama_dir / "convert_hf_to_gguf.py"
    script.write_text("# convert script\n", encoding="utf-8")

    monkeypatch.setenv(tm.ENV_LLAMA_CPP_DIR, str(llama_dir))

    quant_report = discover_toolchain("llama-quantize")
    assert quant_report.available is True
    assert quant_report.healthy is True
    assert quant_report.source == "env"
    assert Path(quant_report.path) == quantize_bin.resolve()

    imatrix_report = discover_toolchain("llama-imatrix")
    assert imatrix_report.available is False
    assert imatrix_report.source == "missing"

    script_report = discover_toolchain("convert_hf_to_gguf")
    assert script_report.available is True
    assert script_report.source == "env"
    assert Path(script_report.path) == script.resolve()


@pytest.mark.parametrize(
    "pkg_name",
    [
        "gguf",
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "torchao",
        "onnx",
        "onnxruntime",
        "autoawq",
        "gptqmodel",
        "auto_gptq",
        "exllamav2",
        "diffusers",
        "safetensors",
    ],
)
def test_python_package_discovery_with_mocked_find_spec(
    monkeypatch: pytest.MonkeyPatch,
    pkg_name: str,
) -> None:
    def fake_find_spec(name: str):
        if name == pkg_name or (pkg_name == "autoawq" and name == "awq"):
            return SimpleNamespace(origin=f"/mock/site-packages/{name}/__init__.py")
        return None

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(importlib.metadata, "version", lambda _pkg: "9.9.9")

    report = discover_toolchain(pkg_name, system="Linux", machine="x86_64")
    assert report.available is True
    assert report.healthy is True
    assert report.version == "9.9.9"
    assert report.source == "python_env"
    assert report.path is not None


def test_python_package_handles_find_spec_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_find_spec(_name: str):
        raise ValueError("broken __spec__")

    monkeypatch.setattr(importlib.util, "find_spec", broken_find_spec)
    report = discover_toolchain("torch", system="Linux", machine="x86_64")
    assert report.available is False
    assert report.healthy is False
    assert report.source == "missing"


def test_platform_aware_marking_for_apple_silicon_and_macos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=f"/mock/{name}/__init__.py")
        if name in {"mlx_lm", "coremltools"}
        else None,
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda _pkg: "0.1.0")

    mlx_arm = discover_toolchain("mlx_lm", system="Darwin", machine="arm64")
    assert mlx_arm.platform == "Darwin/arm64"
    assert mlx_arm.platform_preference == PlatformPreference.APPLE_SILICON.value
    assert mlx_arm.preferred_platforms == ("Darwin/arm64",)
    assert mlx_arm.platform_preferred is True
    assert mlx_arm.platform_supported is True
    assert mlx_arm.healthy is True

    mlx_linux = discover_toolchain("mlx_lm", system="Linux", machine="x86_64")
    assert mlx_linux.available is True
    assert mlx_linux.platform_preferred is False
    assert mlx_linux.platform_supported is False
    assert mlx_linux.healthy is False
    assert "unsupported" in mlx_linux.message.lower()

    mlx_intel_mac = discover_toolchain("mlx_lm", system="Darwin", machine="x86_64")
    assert mlx_intel_mac.platform_preferred is False
    assert mlx_intel_mac.platform_supported is False
    assert mlx_intel_mac.healthy is False

    coreml_mac = discover_toolchain("coremltools", system="Darwin", machine="arm64")
    assert coreml_mac.platform_preference == PlatformPreference.MACOS.value
    assert coreml_mac.preferred_platforms == ("Darwin",)
    assert coreml_mac.platform_preferred is True
    assert coreml_mac.platform_supported is True
    assert coreml_mac.healthy is True

    coreml_linux = discover_toolchain("coremltools", system="Linux", machine="x86_64")
    assert coreml_linux.available is True
    assert coreml_linux.platform_preferred is False
    assert coreml_linux.platform_supported is True
    assert coreml_linux.healthy is True
    assert "macos" in coreml_linux.platform_note.lower()


def test_zero_root_safety_of_install_hints_and_module() -> None:
    forbidden_tokens = ("sudo", "doas", "pkexec", "apt-get", "yum ", "dnf ", "pacman ")
    allowed_user_space_markers = ("pip install", "uv pip install", "brew", "~/.dataforge/toolchains")

    for name in list_toolchain_names():
        hint = get_zero_root_install_hint(name)
        lower = hint.lower()
        for token in forbidden_tokens:
            assert token not in lower, f"Forbidden root token '{token}' in install hint for {name}"
        assert any(
            marker in lower for marker in allowed_user_space_markers
        ), f"Install hint for {name} must specify user-space install method: {hint}"

    with pytest.raises(KeyError, match="Unknown toolchain"):
        get_zero_root_install_hint("unknown-tool")

    # Verify the module never executes shell commands or imports subprocess/os.system
    source = inspect.getsource(tm)
    assert "subprocess" not in source
    assert "os.system" not in source
    assert "shell=True" not in source
