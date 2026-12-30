"""Zero-root toolchain discovery and health probes for DataForge Model Converter.

Inspects local user-space binaries, conversion scripts, and Python packages without
requiring root privileges, executing arbitrary shell strings, or importing heavy
ML frameworks during discovery.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from .models import _serialize

ENV_LLAMA_CPP_DIR = "DATAFORGE_LLAMA_CPP_DIR"
ENV_TOOLCHAIN_DIR = "DATAFORGE_TOOLCHAIN_DIR"
DEFAULT_TOOLCHAIN_ROOT = Path.home() / ".dataforge" / "toolchains"


class ToolchainKind(StrEnum):
    """Classification of discoverable converter toolchain artifacts."""

    BINARY = "binary"
    SCRIPT = "script"
    PYTHON = "python"


class PlatformPreference(StrEnum):
    """Platform affinity classification for a toolchain."""

    CROSS_PLATFORM = "cross_platform"
    APPLE_SILICON = "apple_silicon"
    MACOS = "macos"
    CUDA_PREFERRED = "cuda_preferred"


@dataclass(frozen=True, slots=True)
class ToolchainProbeSpec:
    """Declarative specification for probing a zero-root converter toolchain."""

    name: str
    kind: ToolchainKind
    aliases: tuple[str, ...] = ()
    package_name: str | None = None
    env_var: str | None = None
    search_subpaths: tuple[str, ...] = ()
    preferred_platforms: tuple[str, ...] = ()
    require_preferred_platform: bool = False
    platform_preference: PlatformPreference = PlatformPreference.CROSS_PLATFORM
    platform_note: str = "Cross-platform (macOS, Linux, Windows)."
    install_hint: str = ""
    description: str = ""
    check_venv_bin: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


@dataclass(slots=True)
class ToolchainReport:
    """Health and discovery report for a single converter toolchain."""

    name: str
    kind: str
    available: bool
    healthy: bool
    path: str | None = None
    version: str | None = None
    platform: str = ""
    platform_preference: str = PlatformPreference.CROSS_PLATFORM.value
    preferred_platforms: tuple[str, ...] = field(default_factory=tuple)
    platform_preferred: bool = True
    platform_supported: bool = True
    platform_note: str = ""
    source: str = "missing"
    install_hint: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _serialize(asdict(self))


_LLAMA_CPP_SUBPATHS: tuple[str, ...] = (
    "",
    "llama.cpp",
    "llama.cpp/build/bin",
    "llama.cpp/build/bin/Release",
    "llama.cpp/bin",
    "llama.cpp/scripts",
    "build/bin",
    "build/bin/Release",
    "bin",
    "scripts",
)

_LLAMA_CPP_ZERO_ROOT_HINT = (
    "Install llama.cpp in user-space without root privileges:\n"
    "  brew install llama.cpp  # macOS / Linuxbrew (user-space)\n"
    "Or build from source in ~/.dataforge/toolchains:\n"
    "  mkdir -p ~/.dataforge/toolchains && cd ~/.dataforge/toolchains\n"
    "  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git\n"
    "  cd llama.cpp && cmake -B build -DLLAMA_CURL=OFF && "
    "cmake --build build --target llama-quantize llama-imatrix -j\n"
    "Or set DATAFORGE_LLAMA_CPP_DIR=/path/to/llama.cpp"
)

_CONVERT_HF_TO_GGUF_HINT = (
    "Install convert_hf_to_gguf.py in user-space without root privileges:\n"
    "  mkdir -p ~/.dataforge/toolchains && cd ~/.dataforge/toolchains\n"
    "  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git\n"
    "  uv pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt\n"
    "  # Or outside a venv: pip install --user -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt\n"
    "Or set DATAFORGE_LLAMA_CPP_DIR=/path/to/llama.cpp"
)


def _py_install_hint(package: str, extra_note: str = "") -> str:
    """Build a standardized user-space Python package install hint."""
    base = f"uv pip install {package}  # or: pip install --user {package}"
    return f"{base} ({extra_note})" if extra_note else base


TOOLCHAIN_SPECS: tuple[ToolchainProbeSpec, ...] = (
    ToolchainProbeSpec(
        name="llama-quantize",
        kind=ToolchainKind.BINARY,
        aliases=("llama-quantize", "quantize"),
        env_var=ENV_LLAMA_CPP_DIR,
        search_subpaths=_LLAMA_CPP_SUBPATHS,
        install_hint=_LLAMA_CPP_ZERO_ROOT_HINT,
        description="llama.cpp model quantizer CLI binary.",
    ),
    ToolchainProbeSpec(
        name="llama-imatrix",
        kind=ToolchainKind.BINARY,
        aliases=("llama-imatrix", "imatrix"),
        env_var=ENV_LLAMA_CPP_DIR,
        search_subpaths=_LLAMA_CPP_SUBPATHS,
        install_hint=_LLAMA_CPP_ZERO_ROOT_HINT,
        description="llama.cpp importance-matrix calibration CLI binary.",
    ),
    ToolchainProbeSpec(
        name="convert_hf_to_gguf",
        kind=ToolchainKind.SCRIPT,
        aliases=("convert_hf_to_gguf.py", "convert-hf-to-gguf.py", "convert_hf_to_gguf"),
        env_var=ENV_LLAMA_CPP_DIR,
        search_subpaths=_LLAMA_CPP_SUBPATHS,
        install_hint=_CONVERT_HF_TO_GGUF_HINT,
        description="llama.cpp HuggingFace-to-GGUF conversion script.",
    ),
    ToolchainProbeSpec(
        name="gguf",
        kind=ToolchainKind.PYTHON,
        aliases=("gguf",),
        package_name="gguf",
        install_hint=_py_install_hint("gguf"),
        description="Python GGUF reader/writer library.",
    ),
    ToolchainProbeSpec(
        name="mlx_lm",
        kind=ToolchainKind.PYTHON,
        aliases=("mlx_lm",),
        package_name="mlx-lm",
        preferred_platforms=("Darwin/arm64",),
        require_preferred_platform=True,
        platform_preference=PlatformPreference.APPLE_SILICON,
        platform_note="Apple Silicon (macOS arm64) preferred and required for MLX execution.",
        install_hint=_py_install_hint("mlx-lm", "Apple Silicon / macOS arm64 preferred"),
        description="Apple MLX language model conversion and quantization toolkit.",
    ),
    ToolchainProbeSpec(
        name="torch",
        kind=ToolchainKind.PYTHON,
        aliases=("torch",),
        package_name="torch",
        install_hint=_py_install_hint("torch"),
        description="PyTorch tensor runtime.",
    ),
    ToolchainProbeSpec(
        name="transformers",
        kind=ToolchainKind.PYTHON,
        aliases=("transformers",),
        package_name="transformers",
        install_hint=_py_install_hint("transformers"),
        description="HuggingFace Transformers library.",
    ),
    ToolchainProbeSpec(
        name="peft",
        kind=ToolchainKind.PYTHON,
        aliases=("peft",),
        package_name="peft",
        install_hint=_py_install_hint("peft"),
        description="Parameter-Efficient Fine-Tuning (LoRA) library.",
    ),
    ToolchainProbeSpec(
        name="bitsandbytes",
        kind=ToolchainKind.PYTHON,
        aliases=("bitsandbytes",),
        package_name="bitsandbytes",
        platform_preference=PlatformPreference.CUDA_PREFERRED,
        platform_note="NVIDIA CUDA GPU preferred (Linux/Windows); CPU/MPS support varies by build.",
        install_hint=_py_install_hint("bitsandbytes"),
        description="8-bit and 4-bit (NF4) quantization library.",
    ),
    ToolchainProbeSpec(
        name="torchao",
        kind=ToolchainKind.PYTHON,
        aliases=("torchao",),
        package_name="torchao",
        install_hint=_py_install_hint("torchao"),
        description="PyTorch native INT8/FP8/INT4 quantization library.",
    ),
    ToolchainProbeSpec(
        name="optimum-cli",
        kind=ToolchainKind.BINARY,
        aliases=("optimum-cli",),
        package_name="optimum",
        search_subpaths=("", "bin"),
        install_hint=_py_install_hint('"optimum[exporters,onnxruntime]"'),
        description="HuggingFace Optimum export CLI.",
        check_venv_bin=True,
    ),
    ToolchainProbeSpec(
        name="onnx",
        kind=ToolchainKind.PYTHON,
        aliases=("onnx",),
        package_name="onnx",
        install_hint=_py_install_hint("onnx"),
        description="ONNX model graph serialization library.",
    ),
    ToolchainProbeSpec(
        name="onnxruntime",
        kind=ToolchainKind.PYTHON,
        aliases=("onnxruntime",),
        package_name="onnxruntime",
        install_hint=_py_install_hint("onnxruntime"),
        description="ONNX Runtime inference and graph verification engine.",
    ),
    ToolchainProbeSpec(
        name="coremltools",
        kind=ToolchainKind.PYTHON,
        aliases=("coremltools",),
        package_name="coremltools",
        preferred_platforms=("Darwin",),
        require_preferred_platform=False,
        platform_preference=PlatformPreference.MACOS,
        platform_note="macOS / Apple Silicon preferred for CoreML conversion and validation.",
        install_hint=_py_install_hint("coremltools", "macOS / Apple Silicon preferred"),
        description="Apple CoreML model conversion and validation toolkit.",
    ),
    ToolchainProbeSpec(
        name="autoawq",
        kind=ToolchainKind.PYTHON,
        aliases=("awq", "autoawq"),
        package_name="autoawq",
        platform_preference=PlatformPreference.CUDA_PREFERRED,
        platform_note="NVIDIA CUDA GPU preferred for AWQ quantization.",
        install_hint=_py_install_hint("autoawq"),
        description="Activation-aware Weight Quantization (AWQ) package.",
    ),
    ToolchainProbeSpec(
        name="gptqmodel",
        kind=ToolchainKind.PYTHON,
        aliases=("gptqmodel",),
        package_name="gptqmodel",
        platform_preference=PlatformPreference.CUDA_PREFERRED,
        platform_note="NVIDIA CUDA GPU preferred; CPU/MPS kernels supported on select builds.",
        install_hint=_py_install_hint("gptqmodel"),
        description="GPTQ quantization toolkit.",
    ),
    ToolchainProbeSpec(
        name="auto_gptq",
        kind=ToolchainKind.PYTHON,
        aliases=("auto_gptq",),
        package_name="auto-gptq",
        platform_preference=PlatformPreference.CUDA_PREFERRED,
        platform_note="NVIDIA CUDA GPU preferred for AutoGPTQ quantization.",
        install_hint=_py_install_hint("auto-gptq"),
        description="AutoGPTQ quantization toolkit.",
    ),
    ToolchainProbeSpec(
        name="exllamav2",
        kind=ToolchainKind.PYTHON,
        aliases=("exllamav2",),
        package_name="exllamav2",
        platform_preference=PlatformPreference.CUDA_PREFERRED,
        platform_note="NVIDIA CUDA GPU preferred for ExLlamaV2 EXL2 quantization.",
        install_hint=_py_install_hint("exllamav2"),
        description="ExLlamaV2 EXL2 quantization and inference library.",
    ),
    ToolchainProbeSpec(
        name="diffusers",
        kind=ToolchainKind.PYTHON,
        aliases=("diffusers",),
        package_name="diffusers",
        install_hint=_py_install_hint("diffusers"),
        description="HuggingFace Diffusers pipeline library.",
    ),
    ToolchainProbeSpec(
        name="safetensors",
        kind=ToolchainKind.PYTHON,
        aliases=("safetensors",),
        package_name="safetensors",
        install_hint=_py_install_hint("safetensors"),
        description="SafeTensors fast zero-copy tensor serialization library.",
    ),
)

_SPECS_BY_NAME: dict[str, ToolchainProbeSpec] = {spec.name: spec for spec in TOOLCHAIN_SPECS}
_ALIAS_TO_NAME: dict[str, str] = {
    alias: spec.name
    for spec in TOOLCHAIN_SPECS
    for alias in (spec.name, *spec.aliases, *( (spec.package_name,) if spec.package_name else () ))
}


def get_probe_spec(name: str) -> ToolchainProbeSpec:
    """Return the probe specification for a known toolchain or alias."""
    canonical = _ALIAS_TO_NAME.get(name, name)
    spec = _SPECS_BY_NAME.get(canonical)
    if spec is None:
        valid = ", ".join(sorted(_SPECS_BY_NAME))
        raise KeyError(f"Unknown toolchain '{name}'. Valid toolchains: {valid}")
    return spec


def list_toolchain_names() -> tuple[str, ...]:
    """Return all canonical toolchain names managed by the probe registry."""
    return tuple(spec.name for spec in TOOLCHAIN_SPECS)


def get_zero_root_install_hint(name: str) -> str:
    """Return the user-space, root-free install command/instructions for a toolchain."""
    return get_probe_spec(name).install_hint


def _evaluate_platform(
    spec: ToolchainProbeSpec,
    *,
    system: str | None = None,
    machine: str | None = None,
) -> tuple[str, bool, bool]:
    sys_name = system or platform.system()
    arch = machine or platform.machine()
    host = f"{sys_name}/{arch}"

    if not spec.preferred_platforms:
        return host, True, True

    preferred = any(host == pref or sys_name == pref for pref in spec.preferred_platforms)
    supported = preferred if spec.require_preferred_platform else True
    return host, preferred, supported


def _safe_pkg_version(package_name: str | None) -> str | None:
    if not package_name:
        return None
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _candidate_search_roots(
    spec: ToolchainProbeSpec,
    search_dirs: Iterable[Path | str] | None,
) -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = []
    if search_dirs:
        for item in search_dirs:
            roots.append(("search_dir", Path(item).expanduser()))

    if spec.env_var:
        env_val = os.environ.get(spec.env_var, "").strip()
        if env_val:
            roots.append(("env", Path(env_val).expanduser()))

    global_env = os.environ.get(ENV_TOOLCHAIN_DIR, "").strip()
    if global_env:
        roots.append(("env", Path(global_env).expanduser()))

    roots.append(("dataforge_toolchains", DEFAULT_TOOLCHAIN_ROOT))
    return roots


def _is_valid_file(candidate: Path, *, is_script: bool) -> bool:
    if not candidate.is_file():
        return False
    if is_script:
        return os.access(candidate, os.R_OK)
    return os.access(candidate, os.X_OK)


def _probe_binary_or_script(
    spec: ToolchainProbeSpec,
    *,
    search_dirs: Iterable[Path | str] | None = None,
) -> tuple[bool, str | None, str | None, str]:
    is_script = spec.kind == ToolchainKind.SCRIPT
    suffixes = ("", ".exe") if os.name == "nt" and not is_script else ("",)
    subpaths = spec.search_subpaths or ("",)

    # 1. User-space configured directories (~/.dataforge/toolchains, env vars, overrides)
    for source_label, root in _candidate_search_roots(spec, search_dirs):
        if not root.exists():
            continue
        for sub in subpaths:
            base = root / sub if sub else root
            if not base.is_dir():
                continue
            for alias in spec.aliases or (spec.name,):
                for suffix in suffixes:
                    candidate = base / f"{alias}{suffix}"
                    if _is_valid_file(candidate, is_script=is_script):
                        return (
                            True,
                            str(candidate.resolve()),
                            _safe_pkg_version(spec.package_name),
                            source_label,
                        )

    # 2. PATH lookup via shutil.which
    for alias in spec.aliases or (spec.name,):
        found = shutil.which(alias)
        if found:
            return True, found, _safe_pkg_version(spec.package_name), "path"

    # 3. Active Python environment bin directory (for CLI wrappers such as optimum-cli)
    if spec.check_venv_bin and sys.executable:
        venv_bin = Path(sys.executable).resolve().parent
        for alias in spec.aliases or (spec.name,):
            for suffix in suffixes:
                candidate = venv_bin / f"{alias}{suffix}"
                if _is_valid_file(candidate, is_script=is_script):
                    return (
                        True,
                        str(candidate),
                        _safe_pkg_version(spec.package_name),
                        "venv_bin",
                    )

    return False, None, None, "missing"


def _probe_python_package(spec: ToolchainProbeSpec) -> tuple[bool, str | None, str | None, str]:
    candidates = spec.aliases or (spec.name,)
    for mod_name in candidates:
        try:
            found_spec = importlib.util.find_spec(mod_name)
        except (ValueError, ImportError):
            found_spec = None
        if found_spec is None:
            continue

        origin = getattr(found_spec, "origin", None)
        path = origin if isinstance(origin, str) and origin != "namespace" else None
        version = _safe_pkg_version(spec.package_name or mod_name)
        return True, path, version, "python_env"

    return False, None, None, "missing"


def discover_toolchain(
    name: str,
    *,
    search_dirs: Iterable[Path | str] | None = None,
    system: str | None = None,
    machine: str | None = None,
) -> ToolchainReport:
    """Discover a single toolchain in user-space and return a health report."""
    spec = get_probe_spec(name)
    host_platform, platform_preferred, platform_supported = _evaluate_platform(
        spec,
        system=system,
        machine=machine,
    )

    if spec.kind == ToolchainKind.PYTHON:
        available, path, version, source = _probe_python_package(spec)
    else:
        available, path, version, source = _probe_binary_or_script(spec, search_dirs=search_dirs)

    healthy = available and platform_supported
    if healthy:
        ver_suffix = f" ({version})" if version else ""
        pref_suffix = "" if platform_preferred else f" [Note: {spec.platform_note}]"
        message = f"{spec.name} available at {path or 'python_env'}{ver_suffix}.{pref_suffix}"
    elif available and not platform_supported:
        message = (
            f"{spec.name} found at {path or 'python_env'}, but host {host_platform} is unsupported: "
            f"{spec.platform_note}"
        )
    else:
        message = f"{spec.name} not found. {spec.platform_note}"

    return ToolchainReport(
        name=spec.name,
        kind=spec.kind.value,
        available=available,
        healthy=healthy,
        path=path,
        version=version,
        platform=host_platform,
        platform_preference=spec.platform_preference.value,
        preferred_platforms=spec.preferred_platforms,
        platform_preferred=platform_preferred,
        platform_supported=platform_supported,
        platform_note=spec.platform_note,
        source=source,
        install_hint=spec.install_hint,
        message=message,
    )


def probe_all_toolchains(
    *,
    search_dirs: Iterable[Path | str] | None = None,
    system: str | None = None,
    machine: str | None = None,
) -> dict[str, ToolchainReport]:
    """Probe all registered converter toolchains and return reports keyed by name."""
    return {
        spec.name: discover_toolchain(
            spec.name,
            search_dirs=search_dirs,
            system=system,
            machine=machine,
        )
        for spec in TOOLCHAIN_SPECS
    }


__all__ = [
    "DEFAULT_TOOLCHAIN_ROOT",
    "ENV_LLAMA_CPP_DIR",
    "ENV_TOOLCHAIN_DIR",
    "PlatformPreference",
    "TOOLCHAIN_SPECS",
    "ToolchainKind",
    "ToolchainProbeSpec",
    "ToolchainReport",
    "discover_toolchain",
    "get_probe_spec",
    "get_zero_root_install_hint",
    "list_toolchain_names",
    "probe_all_toolchains",
]
