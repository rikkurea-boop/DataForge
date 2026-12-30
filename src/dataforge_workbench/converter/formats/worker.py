"""Subprocess-isolated worker for pinned external format adapters (DF-172).

Security & isolation invariants:
- External adapters are ONLY run in a separate Python subprocess (`-I` isolated mode).
- SHA-256 digest of the adapter file is verified before execution (`ADAPTER_DIGEST_MISMATCH`).
- Source and staging paths must stay within explicitly allowed roots (`PATH_OUTSIDE_WORKSPACE`).
- Enforces wall-clock timeout, output byte quota, and POSIX resource limits where supported.
- If the host OS cannot enforce process limits, `external_adapters_allowed` reports False
  while pure-JSON `indexed_v1` continues working normally.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .sdk import compute_adapter_digest


def isolation_supported() -> dict[str, Any]:
    """Report honest OS-level isolation capabilities for external adapter workers."""
    system = platform.system()
    has_resource = False
    if system in ("Darwin", "Linux"):
        try:
            import resource  # noqa: F401
            has_resource = True
        except ImportError:
            has_resource = False
    return {
        "os": system,
        "subprocess_isolation": True,
        "posix_rlimit": has_resource,
        "network_sandbox": "env_only",
        "external_adapters_allowed": bool(has_resource),
        "json_specs_always_allowed": True,
    }


def _confine_path(target: Path, allowed_root: Path, label: str) -> Path:
    resolved_root = allowed_root.resolve(strict=True)
    resolved_target = target.resolve(strict=False)
    if not resolved_target.is_relative_to(resolved_root):
        raise ValueError(f"PATH_OUTSIDE_WORKSPACE: {label} escapes allowed root {resolved_root}")
    return resolved_target


def _dir_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    total = 0
    for p in directory.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


_WORKER_BOOTSTRAP = r"""
import importlib.util, json, os, sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
max_mem = payload.get("max_memory_bytes")
max_out = payload.get("max_output_bytes")
if os.name == "posix":
    import resource
    if isinstance(max_mem, int) and max_mem > 0:
        try:
            resource.setrlimit(resource.RLIMIT_AS, (max_mem, max_mem))
        except (ValueError, OSError):
            pass
    if isinstance(max_out, int) and max_out > 0:
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_out, max_out))
        except (ValueError, OSError):
            pass

adapter_path = Path(payload["adapter_path"])
spec = importlib.util.spec_from_file_location("df_isolated_adapter", adapter_path)
if spec is None or spec.loader is None:
    print(json.dumps({"ok": False, "error_code": "ADAPTER_LOAD_FAILED", "message": "Cannot load adapter module"}))
    sys.exit(2)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
adapter = mod.build_adapter()

action = payload["action"]
staging = Path(payload["staging_dir"])
source = Path(payload["source_path"])

if action == "probe":
    print(json.dumps({
        "ok": True,
        "format_ref": str(adapter.ref),
        "codecs": list(adapter.codecs),
        "runtimes": list(adapter.runtimes),
    }))
elif action == "conformance":
    # Inline check without exposing parent host globals
    out_file = staging / "conformance.bin"
    w = adapter.writer(out_file)
    w.begin({"worker": "isolated"})
    from dataforge_workbench.converter.formats.api import TensorInfo
    info = TensorInfo("t0", (4,), "F32", 16)
    data = b"\x00\x00\x80\x3f" * 4
    w.append(info, 0, data)
    w.finalize()
    r = adapter.reader(out_file)
    got = r.read_range("t0", 0, 16)
    ok = (got == data)
    print(json.dumps({"ok": ok, "format_ref": str(adapter.ref), "output_bytes": out_file.stat().st_size}))
    if not ok:
        sys.exit(3)
elif action == "inspect":
    r = adapter.reader(source)
    tensors = list(r.iter_tensors())
    print(json.dumps({
        "ok": True,
        "format_ref": str(adapter.ref),
        "tensor_count": len(tensors),
        "metadata": dict(r.inspect()),
    }))
else:
    print(json.dumps({"ok": False, "error_code": "UNSUPPORTED_ACTION", "message": f"Unknown action: {action}"}))
    sys.exit(2)
"""


def run_isolated_adapter(
    adapter_path: str | Path,
    expected_digest: str,
    *,
    source_path: str | Path | None = None,
    staging_dir: str | Path | None = None,
    allowed_root: str | Path | None = None,
    action: str = "probe",
    timeout_seconds: float = 15.0,
    max_memory_bytes: int = 512 * 1024 * 1024,
    max_output_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Execute a digest-pinned adapter in an isolated subprocess with strict bounds."""
    caps = isolation_supported()
    if not caps["external_adapters_allowed"]:
        return {
            "ok": False,
            "error_code": "ISOLATION_UNAVAILABLE",
            "message": "OS isolation primitives unavailable; external adapters disabled for safety.",
            "isolation": caps,
        }

    ap = Path(adapter_path).resolve(strict=True)
    actual_digest = compute_adapter_digest(ap)
    if actual_digest != expected_digest.strip().lower():
        return {
            "ok": False,
            "error_code": "ADAPTER_DIGEST_MISMATCH",
            "message": f"Adapter digest changed after approval: expected={expected_digest}, actual={actual_digest}",
            "actual_digest": actual_digest,
        }

    temp_ctx = None
    try:
        if staging_dir is None:
            temp_ctx = tempfile.TemporaryDirectory(prefix="df_worker_")
            stage = Path(temp_ctx.name)
        else:
            stage = Path(staging_dir)
            stage.mkdir(parents=True, exist_ok=True)

        if allowed_root is not None:
            root = Path(allowed_root)
            if source_path is not None:
                _confine_path(Path(source_path), root, "source_path")
            _confine_path(stage, root, "staging_dir")

        src_str = str(Path(source_path).resolve()) if source_path is not None else str(stage)
        stage_str = str(stage.resolve())

        src_root = str(Path(__file__).resolve().parents[3])
        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": src_root,
            "PYTHONDONTWRITEBYTECODE": "1",
            "DATAFORGE_ISOLATED_WORKER": "1",
            "NO_PROXY": "*",
            "http_proxy": "",
            "https_proxy": "",
        }
        payload = json.dumps({
            "adapter_path": str(ap),
            "source_path": src_str,
            "staging_dir": stage_str,
            "action": action,
            "max_memory_bytes": int(max_memory_bytes),
            "max_output_bytes": int(max_output_bytes),
        })

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _WORKER_BOOTSTRAP],
                input=payload,
                text=True,
                capture_output=True,
                env=clean_env,
                cwd=stage_str,
                timeout=max(0.1, float(timeout_seconds)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error_code": "WORKER_TIMEOUT",
                "message": f"External adapter worker exceeded timeout ({timeout_seconds}s).",
            }

        produced = _dir_size_bytes(stage)
        if produced > max_output_bytes:
            return {
                "ok": False,
                "error_code": "QUOTA_EXCEEDED",
                "message": f"Worker staging output ({produced} bytes) exceeded quota ({max_output_bytes} bytes).",
            }

        stdout = (proc.stdout or "").strip()
        if proc.returncode != 0:
            try:
                parsed_err = json.loads(stdout.splitlines()[-1]) if stdout else {}
            except Exception:
                parsed_err = {}
            return {
                "ok": False,
                "error_code": parsed_err.get("error_code", "WORKER_FAILED"),
                "message": parsed_err.get("message") or (proc.stderr or "").strip()[:400] or f"exit={proc.returncode}",
                "returncode": proc.returncode,
            }

        last_line = stdout.splitlines()[-1] if stdout else "{}"
        parsed = json.loads(last_line)
        parsed["adapter_digest"] = actual_digest
        parsed["staging_bytes"] = produced
        return parsed
    except ValueError as exc:
        msg = str(exc)
        code = "PATH_OUTSIDE_WORKSPACE" if "PATH_OUTSIDE_WORKSPACE" in msg else "WORKER_ERROR"
        return {"ok": False, "error_code": code, "message": msg}
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
