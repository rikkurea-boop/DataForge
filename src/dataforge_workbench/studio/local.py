"""Local compute hardware probing and isolated subprocess execution for DataForge Studio."""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import (
    atomic_write_bytes,
    atomic_write_text,
    destination_key,
    external_relative_path,
    is_link_metadata,
    open_artifact,
    pin_artifact_directory,
    reject_link_ancestors,
    snapshot_artifact,
    snapshot_artifact_fd,
)
from dataforge_workbench.security.sandbox import (
    SandboxPolicy,
    prepare_sandboxed_command,
    sanitized_subprocess_env,
    spawn_sandboxed_process,
)

from .models import StudioError, require_text
from .telemetry import (
    append_telemetry_event,
    consume_dataforge_event_lines,
    extract_emitted_artifact_targets,
    iter_physical_jsonl_lines,
)

_LOCAL_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "safetensors",
    "bitsandbytes",
    "unsloth",
    "mlx",
    "mlx_lm",
    "numpy",
)
_FINETUNE_REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "datasets",
    "accelerate",
    "safetensors",
)
_MLX_REQUIRED_PACKAGES = ("mlx", "mlx_lm")
_STEERING_REQUIRED_PACKAGES = ("torch", "transformers", "safetensors")
_MAX_STDOUT_TAIL_CHARS = 64 * 1024
_PROBE_SNIPPET = """
import importlib.metadata, importlib.util, json, sys
pkgs = {}
for name in ("torch", "transformers", "peft", "trl", "datasets", "accelerate", "safetensors", "bitsandbytes", "unsloth", "mlx", "mlx_lm", "numpy"):
    dist_names = ("mlx-lm", "mlx_lm") if name == "mlx_lm" else (name,)
    ver = None
    for dist in dist_names:
        try:
            ver = importlib.metadata.version(dist)
            break
        except Exception:
            continue
    if ver is None:
        if name == "mlx":
            ver = name if (importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx.core") is not None) else None
        else:
            ver = name if importlib.util.find_spec(name) is not None else None
    pkgs[name] = ver
cuda_avail = False
cuda_bf16 = False
cuda_name = None
cuda_vram_gb = 0.0
mps_avail = False
mlx_avail = False
mlx_metal_avail = False
mlx_dev = None
if pkgs.get("torch") is not None:
    try:
        import torch
        cuda_avail = bool(torch.cuda.is_available())
        if cuda_avail:
            cuda_bf16 = bool(torch.cuda.is_bf16_supported())
            cuda_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            cuda_vram_gb = round(float(props.total_memory) / (1024 ** 3), 2)
        mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_mod is not None and callable(getattr(mps_mod, "is_available", None)):
            mps_avail = bool(mps_mod.is_available())
    except Exception:
        pass
if pkgs.get("mlx") is not None:
    try:
        import mlx.core as mx
        mlx_avail = True
        mlx_dev = str(mx.default_device())
        metal_mod = getattr(mx, "metal", None)
        if metal_mod is not None and callable(getattr(metal_mod, "is_available", None)):
            mlx_metal_avail = bool(metal_mod.is_available())
        else:
            mlx_metal_avail = "gpu" in mlx_dev.lower()
    except Exception:
        pass
print(json.dumps({
    "python_version": sys.version.split()[0],
    "packages": pkgs,
    "cuda_available": cuda_avail,
    "cuda_bf16_supported": cuda_bf16,
    "cuda_device_name": cuda_name,
    "cuda_vram_gb": cuda_vram_gb,
    "mps_available": mps_avail,
    "mlx_available": mlx_avail,
    "mlx_metal_available": mlx_metal_avail,
    "mlx_device": mlx_dev,
}))
""".strip()


def _detect_system_ram_gb() -> float:
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            raw = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            return round(int(raw) / (1024**3), 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0.0
    if sys_name == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return round((kb * 1024) / (1024**3), 1)
        except (OSError, ValueError):
            return 0.0
    if sys_name == "Windows":
        try:

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            kernel32 = getattr(ctypes, "windll", None)
            if kernel32 is not None and kernel32.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(float(stat.ullTotalPhys) / (1024**3), 1)
        except (OSError, AttributeError, ValueError):
            return 0.0
    return 0.0


def _detect_disk_free_gb() -> float:
    for candidate in (Path.cwd(), Path.home()):
        try:
            return round(shutil.disk_usage(candidate).free / (1024**3), 1)
        except OSError:
            continue
    return 0.0


def _probe_nvidia_smi() -> tuple[str | None, float, float]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None, 0.0, 0.0
    try:
        out = subprocess.check_output(
            [
                nvsmi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None, 0.0, 0.0
    if not out:
        return None, 0.0, 0.0
    first = out.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 3:
        return None, 0.0, 0.0
    try:
        total_gb = round(float(parts[1]) / 1024.0, 2)
        free_gb = round(float(parts[2]) / 1024.0, 2)
    except ValueError:
        return parts[0] or None, 0.0, 0.0
    return parts[0] or None, total_gb, free_gb


def _validate_python_candidate(candidate: str) -> str | None:
    cleaned = candidate.strip()
    if not cleaned or "\x00" in cleaned or len(cleaned) > 4096:
        return None
    if os.path.sep not in cleaned and "/" not in cleaned and "\\" not in cleaned:
        found = shutil.which(cleaned)
        return found if found and Path(found).is_file() else None
    path = Path(cleaned).expanduser()
    if path.is_file():
        # Preserve the venv executable symlink leaf so pyvenv.cfg discovery remains intact.
        return str(path.parent.resolve() / path.name)
    return None


def resolve_local_python(python_executable: str = "") -> str | None:
    """Resolve the local Python interpreter used for on-device ML workloads."""
    explicit = python_executable.strip()
    if explicit:
        return _validate_python_candidate(explicit)
    env_py = str(os.environ.get("DATAFORGE_LOCAL_PYTHON") or "").strip()
    if env_py:
        resolved = _validate_python_candidate(env_py)
        if resolved:
            return resolved
    if not getattr(sys, "frozen", False) and sys.executable and Path(sys.executable).is_file():
        return sys.executable
    managed_rel = Path("Scripts") / "python.exe" if sys.platform == "win32" else Path("bin") / "python"
    managed_venv = Path.home() / ".dataforge" / "local-ml-venv" / managed_rel
    if managed_venv.is_file():
        resolved_venv = _validate_python_candidate(str(managed_venv))
        if resolved_venv:
            return resolved_venv
    for cmd in ("python3", "python"):
        found = shutil.which(cmd)
        if found and Path(found).is_file():
            return found
    return None


def _build_tier_recommendations(
    *,
    accelerator: str,
    effective_mem_gb: float,
    system_ram_gb: float,
    cuda_bf16: bool,
    mlx_ready: bool = False,
) -> list[dict[str, str]]:
    recs: list[dict[str, str]] = []
    if accelerator == "cuda":
        dtype_note = "bf16" if cuda_bf16 else "fp16 (Turing/older GPU safe)"
        if effective_mem_gb >= 20:
            ft_03 = f"Fast QLoRA 4-bit ({dtype_note})"
            ft_7 = f"Comfortable QLoRA 4-bit ({dtype_note})"
            ft_30 = f"Viable with Unsloth 4-bit + Qwen3-30B-A3B MoE ({dtype_note})"
        elif effective_mem_gb >= 12:
            ft_03 = f"Fast QLoRA 4-bit ({dtype_note})"
            ft_7 = f"Supported with QLoRA 4-bit + LISA layer sampling ({dtype_note})"
            ft_30 = "Dense 32B requires CPU offload or Colab L4/A100; MoE/LISA slow on PCIe"
        else:
            ft_03 = f"Good for 0.5B–3B QLoRA 4-bit ({dtype_note})"
            ft_7 = f"Tight on {effective_mem_gb:.0f} GB VRAM: use batch=1, LISA=2, short seq_len"
            ft_30 = "Backprop infeasible in 8 GB VRAM without severe swap/PCIe slowdown; use Streaming Weight Surgery or Colab"
    elif accelerator == "mps":
        if mlx_ready:
            if system_ram_gb >= 32:
                ft_03 = "Fast Apple Silicon MLX 4-bit LoRA on Unified Memory"
                ft_7 = "Comfortable Apple Silicon MLX 4-bit LoRA (Unified Memory)"
                ft_30 = "14B–30B MoE 4-bit MLX QLoRA viable on >=32 GB Unified Memory"
            elif system_ram_gb >= 16:
                ft_03 = "Fast Apple Silicon MLX 4-bit LoRA (recommended for 0.5B–3B)"
                ft_7 = "Apple Silicon MLX 4-bit LoRA supported on 16 GB Unified Memory (batch=1 avoids PyTorch MPS swap thrashing)"
                ft_30 = "Backprop infeasible on 16 GB RAM; use Streaming Weight Surgery (peak ~1 tensor) or Colab"
            else:
                ft_03 = "Light 0.5B–1B MLX 4-bit LoRA; watch Unified Memory pressure"
                ft_7 = "Avoid local fine-tune on <16 GB RAM (heavy OS swap thrashing)"
                ft_30 = "Use Streaming Weight Surgery (O(1) tensor RAM) or Colab"
        elif system_ram_gb >= 32:
            ft_03 = "Fast LoRA FP16 on Apple MPS"
            ft_7 = "Supported via MPS FP16 LoRA (enable LISA=2 to trim optimizer memory)"
            ft_30 = "Fine-tune exceeds practical 32 GB Unified Memory; use Streaming Weight Surgery"
        elif system_ram_gb >= 16:
            ft_03 = "Recommended 0.5B–3B FP16 LoRA on Apple MPS (use LISA=2 if needed)"
            ft_7 = "Risk of macOS SSD swap thrashing on 16 GB Unified Memory; prefer batch=1 & short seq_len or Colab"
            ft_30 = "Backprop infeasible on 16 GB RAM; use Streaming Weight Surgery (peak ~1 tensor) or Colab"
        else:
            ft_03 = "Light 0.5B–1B only; watch Unified Memory pressure to avoid SSD swap"
            ft_7 = "Avoid local fine-tune on <16 GB RAM (heavy OS swap thrashing)"
            ft_30 = "Use Streaming Weight Surgery (O(1) tensor RAM) or Colab"
    else:
        ft_03 = "CPU FP32 LoRA works for tiny adapters (<1B), expect slow steps"
        ft_7 = "Not recommended on CPU without GPU; use Colab or CPU Streaming Weight Surgery"
        ft_30 = "Fine-tune impractical on CPU; use Streaming Weight Surgery (no backprop)"

    recs.append({"tier": "0.5B–3B", "status": "ready" if effective_mem_gb >= 8 else "caution", "note": ft_03})
    recs.append({"tier": "7B", "status": "ready" if effective_mem_gb >= 12 else "caution", "note": ft_7})
    recs.append(
        {
            "tier": "14B–30B MoE Finetune",
            "status": (
                "ready"
                if (
                    (accelerator == "cuda" and effective_mem_gb >= 18)
                    or (accelerator == "mps" and mlx_ready and system_ram_gb >= 32)
                )
                else "limited"
            ),
            "note": ft_30,
        }
    )
    recs.append(
        {
            "tier": "30B–70B Streaming Weight Surgery",
            "status": "ready",
            "note": "Runs O(1) tensor shard-by-shard without GPU backprop or OS swap thrashing",
        }
    )
    return recs


def probe_local_compute(python_executable: str = "") -> dict[str, Any]:
    """Inspect local CPU/RAM/GPU hardware and Python ML runtime readiness."""
    sys_name = platform.system()
    arch = platform.machine()
    cpu_count = os.cpu_count() or 1
    system_ram_gb = _detect_system_ram_gb()
    disk_free_gb = _detect_disk_free_gb()
    nvsmi_name, nvsmi_total_gb, nvsmi_free_gb = _probe_nvidia_smi()

    explicit = python_executable.strip()
    resolved_py = resolve_local_python(explicit)
    probe_error: str | None = None
    py_info: dict[str, Any] = {
        "python_version": None,
        "packages": {name: None for name in _LOCAL_PACKAGES},
        "cuda_available": False,
        "cuda_bf16_supported": False,
        "cuda_device_name": None,
        "cuda_vram_gb": 0.0,
        "mps_available": False,
        "mlx_available": False,
        "mlx_metal_available": False,
        "mlx_device": None,
    }

    if explicit and not resolved_py:
        probe_error = f"Python executable not found: {explicit}"
    elif not resolved_py:
        probe_error = "No Python interpreter found for local ML execution"
    else:
        try:
            proc = subprocess.run(
                [resolved_py, "-c", _PROBE_SNIPPET],
                capture_output=True,
                text=True,
                timeout=25,
                check=False,
            )
            if proc.returncode == 0 and (stdout_lines := list(iter_physical_jsonl_lines(proc.stdout))):
                parsed = json.loads(stdout_lines[-1])
                if isinstance(parsed, dict):
                    py_info.update(parsed)
            else:
                stderr_tail = (proc.stderr or proc.stdout or "").strip()[-240:]
                probe_error = stderr_tail or f"Python probe exited with code {proc.returncode}"
        except (OSError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
            probe_error = f"Python probe failed: {exc}"

    packages = {
        name: py_info.get("packages", {}).get(name) if isinstance(py_info.get("packages"), Mapping) else None
        for name in _LOCAL_PACKAGES
    }
    cuda_available = bool(py_info.get("cuda_available"))
    cuda_bf16 = bool(py_info.get("cuda_bf16_supported"))
    cuda_name = py_info.get("cuda_device_name") or nvsmi_name
    cuda_vram_gb = float(py_info.get("cuda_vram_gb") or 0.0) or nvsmi_total_gb
    mps_available = bool(py_info.get("mps_available"))
    apple_silicon = sys_name == "Darwin" and arch.lower() in {"arm64", "aarch64"}

    mlx_available = bool(py_info.get("mlx_available")) or bool(
        apple_silicon and packages.get("mlx") is not None
    )
    mlx_metal_available = bool(py_info.get("mlx_metal_available")) or bool(
        apple_silicon and mlx_available
    )
    mlx_device = py_info.get("mlx_device")
    mlx_missing_packages = [pkg for pkg in _MLX_REQUIRED_PACKAGES if packages.get(pkg) is None]
    mlx_ready = bool(apple_silicon and resolved_py and not probe_error and not mlx_missing_packages)

    if cuda_available or cuda_vram_gb > 0:
        accelerator = "cuda"
        effective_mem_gb = cuda_vram_gb or system_ram_gb
    elif mps_available or apple_silicon:
        accelerator = "mps"
        effective_mem_gb = system_ram_gb
    else:
        accelerator = "cpu"
        effective_mem_gb = system_ram_gb

    missing_packages = [pkg for pkg in _FINETUNE_REQUIRED_PACKAGES if packages.get(pkg) is None]
    finetune_ready = bool(resolved_py and not probe_error and not missing_packages)
    steering_ready = bool(
        resolved_py
        and not probe_error
        and all(packages.get(pkg) is not None for pkg in _STEERING_REQUIRED_PACKAGES)
    )

    target_py = resolved_py or "python3"
    mlx_install_hint = (
        f"uv pip install --python {target_py} mlx mlx-lm"
        if (apple_silicon and mlx_missing_packages)
        else ""
    )

    install_hint = ""
    if missing_packages:
        extras = list(missing_packages)
        if accelerator == "cuda" and sys_name != "Darwin" and packages.get("bitsandbytes") is None:
            extras.append("bitsandbytes")
        install_hint = f"uv pip install --python {target_py} " + " ".join(extras)
    elif accelerator == "cuda" and packages.get("unsloth") is None and sys_name != "Darwin":
        install_hint = f"Optional faster CUDA QLoRA: uv pip install --python {target_py} unsloth"
    elif apple_silicon and not mlx_ready:
        install_hint = f"Optional faster Apple Silicon MLX: uv pip install --python {target_py} mlx mlx-lm"

    return {
        "os": sys_name,
        "arch": arch,
        "cpu_count": cpu_count,
        "system_ram_gb": system_ram_gb,
        "disk_free_gb": disk_free_gb,
        "python_found": bool(resolved_py and not probe_error),
        "python_executable": resolved_py or explicit,
        "python_version": py_info.get("python_version"),
        "probe_error": probe_error,
        "accelerator": accelerator,
        "apple_silicon": apple_silicon,
        "cuda_available": cuda_available,
        "cuda_bf16_supported": cuda_bf16,
        "cuda_device_name": cuda_name,
        "cuda_vram_gb": cuda_vram_gb,
        "cuda_free_vram_gb": nvsmi_free_gb,
        "mps_available": mps_available,
        "mlx_available": mlx_available,
        "mlx_metal_available": mlx_metal_available,
        "mlx_device": mlx_device,
        "mlx_ready": mlx_ready,
        "mlx_missing_packages": mlx_missing_packages,
        "mlx_install_hint": mlx_install_hint,
        "effective_memory_gb": effective_mem_gb,
        "packages": packages,
        "missing_packages": missing_packages,
        "finetune_ready": finetune_ready,
        "steering_ready": steering_ready,
        "streaming_surgery_ready": True,
        "install_hint": install_hint,
        "tier_recommendations": _build_tier_recommendations(
            accelerator=accelerator,
            effective_mem_gb=effective_mem_gb,
            system_ram_gb=system_ram_gb,
            cuda_bf16=cuda_bf16,
            mlx_ready=mlx_ready,
        ),
    }


def _safe_work_child(work_dir_resolved: Path, raw_rel_path: str) -> Path:
    clean_rel = str(raw_rel_path).replace("\\", "/").strip()
    if not clean_rel or "\x00" in clean_rel:
        raise StudioError("DF618", f"Invalid upload or artifact path: {raw_rel_path!r}")
    rel_path = Path(clean_rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise StudioError("DF618", f"Unsafe path outside local work dir: {raw_rel_path!r}")
    target = (work_dir_resolved / rel_path).resolve()
    if not target.is_relative_to(work_dir_resolved):
        raise StudioError("DF618", f"Unsafe path escapes local work dir: {raw_rel_path!r}")
    return target


def _resolve_emitted_artifact(work_dir_resolved: Path, raw_path: str) -> Path:
    clean = str(raw_path).replace("\\", "/").strip()
    if not clean or "\x00" in clean:
        raise StudioError("DF099", f"Invalid emitted artifact path: {raw_path!r}")
    cand = Path(clean)
    if not cand.is_absolute():
        if ".." in cand.parts:
            raise StudioError("DF099", f"Unsafe emitted artifact path: {raw_path!r}")
        resolved = (work_dir_resolved / cand).resolve()
    else:
        resolved = cand.resolve()
    if not resolved.is_relative_to(work_dir_resolved):
        raise StudioError("DF099", f"Emitted artifact path outside work dir: {raw_path!r}")
    lexical = cand if cand.is_absolute() else work_dir_resolved / cand
    for component in (lexical, *lexical.parents):
        if component == work_dir_resolved:
            break
        if is_link_metadata(component.lstat()):
            raise StudioError("DF099", f"Symlinked emitted artifact: {raw_path!r}")
    _validate_artifact_tree(lexical)
    return lexical


def _extract_artifact_targets(events: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    targets, _meta = extract_emitted_artifact_targets(events)
    return targets


def _artifact_entry_mode(metadata: os.stat_result) -> int:
    mode = metadata.st_mode
    if (not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)) or
            is_link_metadata(metadata)):
        raise StudioError("DF099", "Symlinks and special files are forbidden in artifacts")
    return mode


def _walk_artifact_directory(source: Path, destination: Path | None = None) -> None:
    """Retain ancestor handles throughout validation and snapshot copying."""
    try:
        snapshot_artifact(source, destination, directory=True)
    except ValueError as exc:
        raise StudioError("DF099", str(exc)) from exc


def _validate_artifact_tree(path: Path) -> None:
    if stat.S_ISDIR(_artifact_entry_mode(path.lstat())):
        _walk_artifact_directory(path)


def _copy_artifact_tree(source: Path, destination: Path) -> None:
    _walk_artifact_directory(source, destination)


def _copy_file_atomic(src: Path, dst: Path, *, source_fd: int | None = None) -> None:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", dir=dst.parent))
    tmp = staging / "new"
    try:
        if source_fd is None:
            snapshot_artifact(src, tmp, directory=False)
        else:
            snapshot_artifact_fd(source_fd, tmp)
        os.replace(tmp, dst)
    except Exception as exc:
        if isinstance(exc, (OSError, ValueError)):
            raise StudioError("DF099", f"Unsafe or unreadable artifact source: {exc}") from exc
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _move_or_copy_dir_atomic(src: Path, dst: Path, *, source_fd: int | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", dir=dst.parent))
    copied = staging / "new"
    previous = staging / "previous"
    installed = False
    try:
        if source_fd is None:
            _copy_artifact_tree(src, copied)
        else:
            snapshot_artifact_fd(source_fd, copied)
        if dst.exists() or dst.is_symlink():
            dst.rename(previous)
        try:
            copied.rename(dst)
        except BaseException:
            if previous.exists() or previous.is_symlink():
                previous.rename(dst)
            raise
        installed = True
    finally:
        if installed or not (previous.exists() or previous.is_symlink()):
            shutil.rmtree(staging, ignore_errors=True)


class StudioRunCancelled(Exception):
    """Raised when an active local Studio run is cancelled by the user."""


def terminate_local_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Force-terminate a local Studio worker process and its process group."""
    if os.name != "nt":
        with contextlib.suppress(OSError):
            # Studio workers start a new session: their PID remains the group ID after exit.
            os.killpg(proc.pid, 9)
            return
    with contextlib.suppress(OSError):
        proc.kill()


def _collect_local_cache_dirs() -> tuple[Path, ...]:
    home = Path.home()
    xdg = Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache")
    hf_home = Path(os.environ.get("HF_HOME") or xdg / "huggingface")
    candidates = [
        Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or hf_home / "hub"),
        hf_home / "xet",
        Path(os.environ.get("TORCH_HOME") or xdg / "torch"),
        Path(os.environ.get("MLX_CACHE_DIR") or xdg / "mlx"),
    ]
    return tuple(candidates)


_PY_EXCEPTION_LINE_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Exit|Interrupt|Warning):\s*.+"
)
_PY_TRACEBACK_FRAME_RE = re.compile(
    r'^(?:Traceback \(most recent call last\):|File ".+", line \d+(?:, in .+)?|\^+~*|~+\^*)$'
)


def _extract_script_error_detail(tail_buf: str, *, max_chars: int = 360) -> str:
    """Extract the root exception or meaningful error lines from script output without traceback frames."""
    lines = [line.strip() for line in tail_buf.splitlines() if line.strip()]
    if not lines:
        return ""
    for idx in range(len(lines) - 1, -1, -1):
        if _PY_EXCEPTION_LINE_RE.match(lines[idx]):
            collected = [lines[idx]]
            for cont in lines[idx + 1:]:
                if _PY_TRACEBACK_FRAME_RE.match(cont):
                    break
                collected.append(cont)
            msg = " ".join(collected).strip()
            return (msg[: max_chars - 3] + "...") if len(msg) > max_chars else msg
    meaningful = [
        line for line in lines
        if not _PY_TRACEBACK_FRAME_RE.match(line)
        and not line.startswith("raise ")
    ]
    chosen = meaningful[-3:] if meaningful else lines[-3:]
    msg = " ".join(chosen).strip()
    return (msg[: max_chars - 3] + "...") if len(msg) > max_chars else msg


def run_local_script(
    *,
    script: str,
    work_dir: Path,
    uploads: Sequence[tuple[str, bytes | Path]],
    python_executable: str = "",
    job_tag: str = "local_job",
    device_preference: str = "auto",
    execution_mode: str = "local",
    download_dir: Path | None = None,
    on_stage: Callable[[str], None] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    timeout_s: float = 14400.0,
    cancel_event: threading.Event | None = None,
    on_process_start: Callable[[subprocess.Popen[Any]], None] | None = None,
    workspace_dir: Path | None = None,
    allow_network: bool = True,
    sandbox_policy: SandboxPolicy | None = None,
    readonly_mount_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Execute a rendered Studio training/eval script in a local Python subprocess."""
    if cancel_event is not None and cancel_event.is_set():
        raise StudioRunCancelled("Cancelled by user")
    clean_device = str(device_preference or "auto").strip().lower()
    if clean_device not in {"auto", "cuda", "mps", "cpu"}:
        raise StudioError("DF618", "local_device must be auto, cuda, mps, or cpu")
    clean_mode = str(execution_mode or "local").strip().lower()
    if clean_mode not in {"local", "local_mlx"}:
        raise StudioError("DF618", "execution_mode must be local or local_mlx")

    explicit = python_executable.strip()
    resolved_py = resolve_local_python(explicit)
    if not resolved_py:
        detail = f": {explicit}" if explicit else ""
        raise StudioError("DF611", f"Local Python interpreter not found or not executable{detail}")
    if os.name != "nt" and not os.access(resolved_py, os.X_OK):
        raise StudioError("DF611", f"Local Python interpreter is not executable: {resolved_py}")

    require_text(script, "script", max_chars=2_000_000)
    work_dir.mkdir(parents=True, exist_ok=True)
    work_dir_resolved = work_dir.resolve()

    if on_stage is not None:
        on_stage("uploading_dataset")
    destinations = set()
    for remote_name, content in uploads:
        try:
            key = destination_key(remote_name)
        except ValueError as exc:
            raise StudioError("DF618", f"Unsafe path: {exc}") from exc
        if key in destinations:
            raise StudioError("DF618", "Duplicate normalized local upload destination")
        destinations.add(key)
        target = _safe_work_child(work_dir_resolved, remote_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, Path):
            _copy_file_atomic(content, target)
        else:
            atomic_write_bytes(target, content)

    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", str(job_tag or "local_job")).strip("._") or "local_job"
    script_path = work_dir_resolved / f"{safe_tag}.py"
    atomic_write_text(script_path, script)

    if cancel_event is not None and cancel_event.is_set():
        raise StudioRunCancelled("Cancelled by user")

    sandbox_tmp = work_dir_resolved / ".tmp"
    sandbox_tmp.mkdir(parents=True, exist_ok=True)
    mounted_readonly_dirs: list[Path] = []
    for raw_mount in readonly_mount_dirs:
        mount_path = Path(raw_mount)
        try:
            reject_link_ancestors(mount_path)
            resolved_mount = mount_path.resolve()
        except (OSError, ValueError) as exc:
            raise StudioError("DF618", f"Unsafe readonly_mount_dir {raw_mount!r}: {exc}") from exc
        if not resolved_mount.is_dir():
            raise StudioError("DF618", f"readonly_mount_dir is not a directory: {resolved_mount}")
        if (
            resolved_mount == work_dir_resolved
            or resolved_mount.is_relative_to(work_dir_resolved)
            or work_dir_resolved.is_relative_to(resolved_mount)
        ):
            raise StudioError("DF618", "readonly_mount_dir cannot overlap writable work_dir")
        mounted_readonly_dirs.append(resolved_mount)

    cache_dirs = list(_collect_local_cache_dirs())
    for index, cache_dir in enumerate(cache_dirs):
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            cache_dirs[index] = sandbox_tmp / "cache" / str(index)
            cache_dirs[index].mkdir(parents=True, exist_ok=True)
    extra_env = {
        "PYTHONUNBUFFERED": "1",
        "DATAFORGE_LOCAL_MODE": "1",
        "DATAFORGE_EXECUTION_MODE": clean_mode,
        "DATAFORGE_LOCAL_DEVICE": clean_device,
        "HF_HOME": str(sandbox_tmp / "huggingface"),
        "HUGGINGFACE_HUB_CACHE": str(cache_dirs[0]),
        "HF_HUB_CACHE": str(cache_dirs[0]),
        "HF_XET_CACHE": str(cache_dirs[1]),
        "TORCH_HOME": str(cache_dirs[2]),
        "MLX_CACHE_DIR": str(cache_dirs[3]),
        "XDG_CACHE_HOME": str(sandbox_tmp / "cache"),
        "TMPDIR": str(sandbox_tmp),
        "TEMP": str(sandbox_tmp),
        "TMP": str(sandbox_tmp),
    }
    if len(mounted_readonly_dirs) == 1:
        extra_env["DATAFORGE_BUNDLE_ROOT"] = str(mounted_readonly_dirs[0])
    env = sanitized_subprocess_env(extra_env=extra_env)

    if on_stage is not None:
        on_stage("running_training")

    active_policy = sandbox_policy or SandboxPolicy(
        workspace_dir=(workspace_dir.resolve() if workspace_dir is not None else work_dir_resolved.parent),
        writable_dirs=(work_dir_resolved, *cache_dirs),
        readable_dirs=(work_dir_resolved, *mounted_readonly_dirs),
        allow_network=allow_network,
        read_workspace=(workspace_dir is not None),
        # Only explicitly configured overrides may disable kernel isolation for tests.
        mode="off" if os.environ.get("DATAFORGE_SANDBOX_MODE", "").strip().lower() == "off" else "enforce",
    )
    launch = prepare_sandboxed_command(
        [resolved_py, "-u", str(script_path)],
        active_policy,
        extra_executable_paths=(Path(resolved_py),),
    )

    popen_kwargs: dict[str, Any] = {
        "cwd": str(work_dir_resolved),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
        "env": env,
        "start_new_session": (os.name != "nt"),
    }
    with contextlib.ExitStack() as stack:
        cleanup_fn = getattr(launch, "cleanup", None)
        if cleanup_fn is not None:
            stack.callback(cleanup_fn)
        work_fd = stack.enter_context(pin_artifact_directory(work_dir_resolved))
        if getattr(launch, "launcher", None) is not None:
            proc = spawn_sandboxed_process(launch, **popen_kwargs)
        else:
            preexec_fn = getattr(launch, "preexec_fn", None)
            if preexec_fn is not None and os.name == "posix":
                popen_kwargs["preexec_fn"] = preexec_fn
            proc = subprocess.Popen(launch.argv, **popen_kwargs)
        timed_out = threading.Event()

        def _kill_proc_tree() -> None:
            timed_out.set()
            terminate_local_process_tree(proc)

        timer = threading.Timer(float(timeout_s), _kill_proc_tree)
        timer.daemon = True

        events: list[dict[str, Any]] = []
        tail_buf = ""
        line_buf = ""
        try:
            if launch.preexec_fn is not None:
                launch.status["enforced"] = True  # The fail-closed preexec hook completed before exec.
                if launch.status.get("engine") == "linux_landlock":
                    launch.status["network_isolated"] = not launch.status.get("allow_network", False)
            if on_process_start is not None:
                on_process_start(proc)
            timer.start()
            assert proc.stdout is not None
            for chunk in iter(proc.stdout.readline, ""):
                if cancel_event is not None and cancel_event.is_set():
                    terminate_local_process_tree(proc)
                    break
                tail_buf = (tail_buf + chunk)[-_MAX_STDOUT_TAIL_CHARS:]
                line_buf, parsed = consume_dataforge_event_lines(line_buf, chunk)
                for ev in parsed:
                    append_telemetry_event(events, ev)
                    if on_event is not None:
                        on_event(ev)
            if cancel_event is not None and cancel_event.is_set():
                terminate_local_process_tree(proc)
            else:
                line_buf, final_parsed = consume_dataforge_event_lines(line_buf, "", flush=True)
                for ev in final_parsed:
                    append_telemetry_event(events, ev)
                    if on_event is not None:
                        on_event(ev)
            proc.stdout.close()
            returncode = proc.wait()
        finally:
            timer.cancel()
            terminate_local_process_tree(proc)
            if proc.stdout is not None:
                with contextlib.suppress(OSError):
                    proc.stdout.close()
            proc.wait()

        if cancel_event is not None and cancel_event.is_set():
            raise StudioRunCancelled("Cancelled by user")
        if timed_out.is_set():
            raise StudioError("DF626", f"Local compute run timed out after {int(timeout_s)}s")
        if returncode != 0:
            err_tail = _extract_script_error_detail(tail_buf)
            detail = f": {err_tail}" if err_tail else ""
            raise StudioError("DF099", f"Local compute script exited with code {returncode}{detail}")

        downloaded: dict[str, str] = {}
        if download_dir is not None:
            targets = _extract_artifact_targets(events)
            if targets:
                if on_stage is not None:
                    has_train = any(isinstance(ev, Mapping) and ev.get("stage") == "training_completed" for ev in events)
                    on_stage("downloading_adapter" if has_train else "downloading_artifacts")
                download_dir.mkdir(parents=True, exist_ok=True)
                for local_key, raw_remote in targets:
                    candidate = Path(raw_remote)
                    if candidate.is_absolute():
                        try:
                            candidate = candidate.relative_to(work_dir_resolved)
                        except ValueError:
                            raise StudioError("DF099", "Emitted artifact path outside work dir") from None
                    try:
                        relative = external_relative_path(candidate.as_posix())
                        src_entry = work_dir_resolved / relative
                        dst_entry = download_dir / relative.name
                        if src_entry == dst_entry:
                            raise StudioError("DF099", "Artifact publication requires a separate snapshot destination")
                        source = (open_artifact(Path(relative), root_fd=work_fd) if work_fd is not None
                                  else contextlib.nullcontext())
                        with source as source_fd:
                            # Windows snapshot copying rechecks the type and pins every component before use.
                            metadata = os.fstat(source_fd) if source_fd is not None else src_entry.lstat()
                            mode = _artifact_entry_mode(metadata)
                            if stat.S_ISREG(mode):
                                _copy_file_atomic(src_entry, dst_entry, source_fd=source_fd)
                            else:
                                _move_or_copy_dir_atomic(src_entry, dst_entry, source_fd=source_fd)
                            downloaded[local_key] = str(dst_entry)
                    except ValueError as exc:
                        raise StudioError("DF099", str(exc)) from exc

        return {
            "stdout": tail_buf,
            "events": events,
            "downloaded_artifacts": downloaded,
            "resolved_runtime_spec": "local_mlx" if clean_mode == "local_mlx" else f"local_{clean_device}",
            "local_compute": True,
            "gpu_auto_shutdown": False,
            "sandbox": launch.status,
        }
