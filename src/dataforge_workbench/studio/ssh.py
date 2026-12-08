"""Pure-stdlib SSH Remote GPU execution backend and Keychain RPC payload helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from dataforge_workbench.security import secrets as security_secrets
from dataforge_workbench.security.paths import (
    contained_destination,
    destination_key,
    external_relative_path,
)
from dataforge_workbench.security.sandbox import sanitized_subprocess_env
from dataforge_workbench.security.secrets import (
    STANDARD_SECRET_SLOTS,
    WINDOWS_CREDENTIAL_MAX_BYTES,
    WorkspaceSecretVault,
    check_windows_keychain_compatibility,
    redact_secret_text,
    secure_wipe_file,
    ssh_key_slot,
    validate_secret_slot,
)

from .compute import ComputeLaunchRequest, ComputeRunHandle
from .local import StudioRunCancelled, terminate_local_process_tree
from .models import SshHostConfig, SshHostKeyPolicy, StudioError, require_text
from .telemetry import (
    append_telemetry_event,
    consume_dataforge_event_lines,
    extract_emitted_artifact_targets,
)

_REMOTE_PYTHON_RE = re.compile(r"^[A-Za-z0-9_.:/\\~+-]{1,512}$")
_UNSAFE_REMOTE_DIR_RE = re.compile(r"[\x00\r\n;|&$`'\"\\]")
_MAX_STDIO_TAIL_CHARS = 64 * 1024
_REMOTE_LOG_TAIL_BYTES = 16 * 1024
_SHA256_STREAM_CHUNK_BYTES = 1024 * 1024

# Shared by the remote runner and fresh SSH connections that recover its status.
_DURABLE_STATUS_SOURCE = r'''
import errno
import json
import os
import subprocess
from pathlib import Path


def read_int(path):
    try:
        with path.open(encoding="ascii") as source:
            return int(source.read(32))
    except (OSError, ValueError):
        return None


def lock_metadata(metadata):
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(metadata.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(metadata, fcntl.LOCK_EX | fcntl.LOCK_NB)


def worker_running(root):
    try:
        with (root / ".df_job_meta.json").open("r+b") as metadata:
            try:
                lock_metadata(metadata)
            except OSError as error:
                return error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK)
    except OSError:
        pass
    return False


def remote_status(root, tail_bytes):
    pid = None
    code = None
    tail = ""
    if (root / ".df_job_meta.json").is_file():
        pid = read_int(root / ".df_pid")
        code = read_int(root / ".df_exit_code")
        try:
            with (root / ".df_stdout.log").open("rb") as log:
                log.seek(max(0, log.seek(0, os.SEEK_END) - tail_bytes))
                tail = log.read(tail_bytes).decode("utf-8", "replace")
        except OSError:
            pass
    if code is None and pid is not None and worker_running(root):
        state = "running"
    else:
        # Completion may race with the process liveness check.
        if code is None and pid is not None:
            code = read_int(root / ".df_exit_code")
        state = "unknown" if code is None else ("completed" if code == 0 else "failed")
    artifacts_present = False
    for line in tail.splitlines():
        if not line.startswith("DATAFORGE_EVENT:"):
            continue
        try:
            event = json.loads(line.split(":", 1)[1])
            for key in ("adapter_dir", "adapter_zip_path", "artifact_path"):
                path = event.get(key)
                if isinstance(path, str):
                    candidate = (root / path).resolve()
                    if candidate.is_relative_to(root) and candidate.exists():
                        artifacts_present = True
        except (ValueError, OSError, RuntimeError, AttributeError):
            continue
    return {"state": state, "pid": pid, "exit_code": code, "log_tail": tail, "artifacts_present": artifacts_present}
'''

_DURABLE_RUNNER_SOURCE = _DURABLE_STATUS_SOURCE + r'''
import sys
import time


def write_status_file(name, value):
    pending = Path(name + ".tmp")
    pending.write_text(str(value), encoding="ascii")
    pending.replace(name)


def worker(script, timeout_s):
    with open(".df_job_meta.json", "r+b") as metadata:
        lock_metadata(metadata)
        write_status_file(".df_pid", os.getpid())
        try:
            code = subprocess.run([sys.executable, "-u", "-X", "utf8", script], timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            print(f"Training timed out after {timeout_s:g}s", flush=True)
            code = 124
        except OSError as exc:
            print(f"Could not start training: {exc}", flush=True)
            code = 1
        write_status_file(".df_exit_code", code)


def follow(child):
    with open(".df_stdout.log", "rb") as log:
        while True:
            chunk = log.read(65536)
            if chunk:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                continue
            code = read_int(Path(".df_exit_code"))
            if code is not None:
                for chunk in iter(lambda: log.read(65536), b""):
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                return code if 0 <= code < 255 else 1
            if child.poll() is not None:
                # The child may have published the exit code since the preceding read.
                code = read_int(Path(".df_exit_code"))
                if code is None:
                    return 1
                continue
            time.sleep(0.5)


if __name__ == "__main__":
    action, script, timeout_arg = sys.argv[1:]
    timeout_s = float(timeout_arg)
    if action == "worker":
        worker(script, timeout_s)
        sys.exit(0)

    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_BREAKAWAY_FROM_JOB
        detach_options = {"creationflags": flags}
    else:
        detach_options = {"start_new_session": True}
    try:
        with open(".df_stdout.log", "ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-u", "-X", "utf8", __file__, "worker", script, timeout_arg],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **detach_options,
            )
    except OSError:
        write_status_file(".df_exit_code", 1)
        raise
    if action == "detach":
        print(json.dumps({"pid": child.pid}), flush=True)
    else:
        sys.exit(follow(child))
'''

_REMOTE_PROBE_SCRIPT = (
    "import importlib.metadata, importlib.util, json, platform, shutil, sys; "
    "pkgs = {}; "
    "names = ('torch', 'transformers', 'peft', 'trl', 'datasets', 'accelerate', 'safetensors', 'bitsandbytes', 'unsloth')\n"
    "for n in names:\n"
    "    v = None\n"
    "    try:\n"
    "        v = importlib.metadata.version(n)\n"
    "    except Exception:\n"
    "        v = n if importlib.util.find_spec(n) is not None else None\n"
    "    pkgs[n] = v\n"
    "cuda = False; gpu_name = None; gpu_vram = 0.0\n"
    "if pkgs.get('torch') is not None:\n"
    "    try:\n"
    "        import torch\n"
    "        cuda = bool(torch.cuda.is_available())\n"
    "        if cuda:\n"
    "            gpu_name = str(torch.cuda.get_device_name(0))\n"
    "            gpu_vram = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024**3), 2)\n"
    "    except Exception:\n"
    "        pass\n"
    "disk_gb = round(shutil.disk_usage('.').free / (1024**3), 2)\n"
    "print(json.dumps({'remote_os': platform.system(), 'python_version': sys.version.split()[0], "
    "'cuda_available': cuda, 'gpu_name': gpu_name, 'gpu_vram_gb': gpu_vram, "
    "'disk_free_gb': disk_gb, 'packages': pkgs}))"
)


_LOGGER = logging.getLogger(__name__)


def _extract_private_key_text(raw: str) -> str:
    text = str(raw or "").strip()
    if text.startswith("{"):
        with contextlib.suppress(ValueError, json.JSONDecodeError):
            parsed = json.loads(text)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("private_key"), str):
                text = parsed["private_key"].strip()
    if not text or "\x00" in text:
        raise StudioError("DF618", "SSH private key in Keychain is empty or invalid")
    return text + "\n"


@contextlib.contextmanager
def materialize_ephemeral_ssh_key(
    vault: WorkspaceSecretVault,
    host_id: str,
) -> Iterator[Path]:
    """Write Keychain SSH key to an isolated 0700/0600 temp file and zero-wipe it on exit."""
    try:
        slot = ssh_key_slot(host_id)
    except ValueError as exc:
        raise StudioError("DF618", str(exc)) from None
    secret = vault.get_secret(slot)
    if secret is None:
        raise StudioError(
            "DF618",
            f"No SSH private key stored in Keychain for '{host_id}'. Save a key via secrets.set ({slot}).",
        )
    with secret:
        key_text = _extract_private_key_text(secret.reveal_str())
    raw_buf = bytearray(key_text.encode("utf-8"))
    del key_text

    tmp_dir = Path(tempfile.mkdtemp(prefix="df_ssh_"))
    if os.name == "nt":
        security_secrets._restrict_windows_secret_acl(tmp_dir, directory=True)
    else:
        os.chmod(tmp_dir, 0o700)
    key_path = tmp_dir / "id_key"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(key_path), flags, 0o600)
        try:
            if os.name == "nt":
                security_secrets._restrict_windows_secret_acl(key_path, directory=False)
            with memoryview(raw_buf) as view:
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("Short write writing ephemeral SSH key")
                    written += n
            os.fsync(fd)
        finally:
            os.close(fd)
        if os.name != "nt":
            os.chmod(key_path, 0o600)
        for i in range(len(raw_buf)):
            raw_buf[i] = 0
        raw_buf.clear()
        yield key_path
    finally:
        for i in range(len(raw_buf)):
            raw_buf[i] = 0
        raw_buf.clear()
        last_wipe_err: OSError | None = None
        for attempt in range(3):
            try:
                secure_wipe_file(key_path)
                last_wipe_err = None
                break
            except FileNotFoundError:
                last_wipe_err = None
                break
            except OSError as exc:
                last_wipe_err = exc
                if attempt < 2:
                    time.sleep(0.02)
        if last_wipe_err is not None:
            _LOGGER.warning("Failed to zero-wipe ephemeral SSH key file (%s)", type(last_wipe_err).__name__)
        try:
            shutil.rmtree(tmp_dir)
        except FileNotFoundError:
            pass
        except OSError as exc:
            _LOGGER.warning("Failed to remove ephemeral SSH temp directory (%s)", type(exc).__name__)


def _strict_host_key_option(policy: SshHostKeyPolicy) -> str:
    return "yes" if policy == "strict" else "accept-new"


def _format_known_hosts_option(known_hosts_path: str) -> str:
    if any(ch.isspace() for ch in known_hosts_path):
        return f'UserKnownHostsFile="{known_hosts_path}"'
    return f"UserKnownHostsFile={known_hosts_path}"


def build_ssh_base_args(
    host: SshHostConfig,
    *,
    key_path: Path,
    ssh_bin: str = "ssh",
    connect_timeout: int | None = None,
) -> list[str]:
    """Build hardened non-interactive OpenSSH ``ssh`` arguments."""
    if not host.is_configured():
        raise StudioError("DF618", "SSH host is not configured (hostname is required)")
    effective_timeout = host.connect_timeout_s if connect_timeout is None else connect_timeout
    args = [
        ssh_bin,
        "-i",
        str(key_path),
        "-p",
        str(host.port),
        "-o",
        "BatchMode=yes",
        "-o",
        f"StrictHostKeyChecking={_strict_host_key_option(host.host_key_policy)}",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        f"ConnectTimeout={max(1, int(effective_timeout))}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
    ]
    if host.known_hosts_path:
        args.extend(["-o", _format_known_hosts_option(host.known_hosts_path)])
    args.extend(["--", f"{host.username}@{host.hostname}"])
    return args


def build_scp_base_args(
    host: SshHostConfig,
    *,
    key_path: Path,
    scp_bin: str = "scp",
    recursive: bool = False,
    connect_timeout: int | None = None,
) -> list[str]:
    """Build hardened non-interactive OpenSSH ``scp`` arguments (uses uppercase ``-P``)."""
    if not host.is_configured():
        raise StudioError("DF618", "SSH host is not configured (hostname is required)")
    effective_timeout = host.connect_timeout_s if connect_timeout is None else connect_timeout
    args = [
        scp_bin,
        "-i",
        str(key_path),
        "-P",
        str(host.port),
        "-s",  # Require SFTP even on clients whose default uses a remote shell.
        "-o",
        "BatchMode=yes",
        "-o",
        f"StrictHostKeyChecking={_strict_host_key_option(host.host_key_policy)}",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        f"ConnectTimeout={max(1, int(effective_timeout))}",
    ]
    if host.known_hosts_path:
        args.extend(["-o", _format_known_hosts_option(host.known_hosts_path)])
    if recursive:
        args.append("-r")
    args.append("--")
    return args


def _safe_job_tag(job_tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(job_tag or "ssh_job")).strip("._") or "ssh_job"


def _remote_run_directory(host: SshHostConfig, job_tag: str) -> str:
    return f"{_normalize_remote_base(host.remote_work_dir).rstrip('/')}/{_safe_job_tag(job_tag)}"


def _safe_remote_rel_path(raw_name: str) -> str:
    try:
        return external_relative_path(str(raw_name or "")).as_posix()
    except ValueError:
        raise StudioError("DF618", f"Unsafe upload filename for SSH stage: {raw_name!r}") from None


def _normalize_remote_base(remote_work_dir: str) -> str:
    clean = remote_work_dir.strip()
    if clean == "~":
        return "~"
    if clean.startswith("~/"):
        tail = posixpath.normpath(clean[2:])
        if tail in {".", ".."} or tail.startswith("../"):
            raise StudioError("DF618", "Invalid remote_work_dir traversal")
        return "~" if tail == "." else f"~/{tail}"
    norm = posixpath.normpath(clean)
    if ".." in norm.split("/"):
        raise StudioError("DF618", "Invalid remote_work_dir traversal")
    return norm


def _remote_shell_expr(remote_path: str) -> str:
    if remote_path == "~":
        return '"$HOME"'
    if remote_path.startswith("~/"):
        return f'"$HOME"/{shlex.quote(remote_path[2:])}'
    return shlex.quote(remote_path)


def _remote_python_expr(remote_python: str) -> str:
    if remote_python.startswith("~/"):
        return f'"$HOME"/{shlex.quote(remote_python[2:])}'
    if _REMOTE_PYTHON_RE.fullmatch(remote_python) and not remote_python.startswith("~"):
        return remote_python
    return shlex.quote(remote_python)


def _is_under_posix_dir(candidate: str, root: str) -> bool:
    norm_cand = posixpath.normpath(candidate)
    norm_root = posixpath.normpath(root)
    return norm_cand == norm_root or norm_cand.startswith(norm_root.rstrip("/") + "/")


def _is_windows_drive_path(path: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[/\\]", path))


def _resolve_remote_artifact_path(
    remote_job_dir: str,
    emitted_path: str,
    *,
    resolved_remote_job_dir: str | None = None,
) -> str:
    raw = str(emitted_path or "").strip()
    is_win = _is_windows_drive_path(raw) or (
        resolved_remote_job_dir is not None and _is_windows_drive_path(resolved_remote_job_dir)
    )
    if is_win and "\\" in raw:
        raw = raw.replace("\\", "/")
    if not raw or "\x00" in raw or "\r" in raw or "\n" in raw or "\\" in raw:
        raise StudioError("DF099", f"Invalid emitted remote artifact path: {emitted_path!r}")
    raw_parts = raw.split("/")
    if ".." in raw_parts:
        raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")

    if raw.startswith("~/"):
        norm_rel = posixpath.normpath(raw[2:])
        if norm_rel in {".", ".."} or norm_rel.startswith("../"):
            raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")
        norm_raw = f"~/{norm_rel}"
        if remote_job_dir.startswith("~/"):
            if not _is_under_posix_dir(norm_raw, remote_job_dir):
                raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")
            return norm_raw
        raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")

    if _is_windows_drive_path(raw):
        norm_raw = posixpath.normpath(raw)
        if resolved_remote_job_dir and _is_windows_drive_path(resolved_remote_job_dir):
            norm_root = posixpath.normpath(resolved_remote_job_dir.replace("\\", "/"))
            if not _is_under_posix_dir(norm_raw.lower(), norm_root.lower()):
                raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")
            return norm_raw
        raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")

    if raw.startswith("/"):
        norm_raw = posixpath.normpath(raw)
        if resolved_remote_job_dir and resolved_remote_job_dir.startswith("/"):
            if not _is_under_posix_dir(norm_raw, resolved_remote_job_dir):
                raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")
            return norm_raw
        if remote_job_dir.startswith("/"):
            if not _is_under_posix_dir(norm_raw, remote_job_dir):
                raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")
            return norm_raw
        # When mkdir mock didn't return pwd and remote_job_dir uses ~/, verify suffix containment.
        tail = remote_job_dir.removeprefix("~/").strip("/")
        marker = f"/{tail}/"
        if marker not in norm_raw:
            raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")
        return norm_raw

    norm_rel = posixpath.normpath(raw)
    if norm_rel in {".", ".."} or norm_rel.startswith("../"):
        raise StudioError("DF099", f"Emitted artifact path outside remote job dir: {emitted_path!r}")
    if resolved_remote_job_dir and (resolved_remote_job_dir.startswith("/") or _is_windows_drive_path(resolved_remote_job_dir)):
        base = resolved_remote_job_dir.replace("\\", "/")
    else:
        base = remote_job_dir
    return posixpath.join(base.rstrip("/"), norm_rel)


def _sha256_file_stream(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_SHA256_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _resolve_binary(explicit: str | None, default_name: str) -> str | None:
    if explicit is not None:
        return explicit.strip() or None
    return shutil.which(default_name)


def probe_ssh_remote(
    host: SshHostConfig,
    *,
    vault: WorkspaceSecretVault,
    ssh_bin: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Probe remote SSH GPU host readiness and Python ML packages without leaking secrets."""
    key_slot = ssh_key_slot(host.host_id)
    secret = vault.get_secret(key_slot)
    key_present = secret is not None
    if secret is not None:
        secret.zeroize()

    base_report: dict[str, Any] = {
        "backend": "ssh_remote",
        "configured": host.is_configured(),
        "reachable": False,
        "host": host.to_dict(),
        "target": host.display_target(),
        "key_slot": key_slot,
        "key_present": key_present,
        "key_backend": vault.backend_name,
        "remote_os": "",
        "python_version": "",
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": 0.0,
        "disk_free_gb": 0.0,
        "packages": {},
        "finetune_ready": False,
        "steering_ready": False,
        "probe_error": None,
    }
    if not host.is_configured():
        base_report["probe_error"] = "SSH hostname is not configured"
        return base_report
    if not key_present:
        base_report["probe_error"] = f"No SSH private key stored in Keychain slot '{key_slot}'"
        return base_report

    resolved_ssh = _resolve_binary(ssh_bin, "ssh")
    if not resolved_ssh:
        base_report["probe_error"] = "OpenSSH client binary 'ssh' not found on PATH"
        return base_report

    env = sanitized_subprocess_env(allow_hf_cache=False)
    try:
        with materialize_ephemeral_ssh_key(vault, host.host_id) as key_path:
            cmd = build_ssh_base_args(
                host,
                key_path=key_path,
                ssh_bin=resolved_ssh,
                connect_timeout=max(2, int(min(timeout_s, 30))),
            )
            remote_cmd = f"{_remote_python_expr(host.remote_python)} -"
            cmd.append(remote_cmd)
            proc = runner(
                cmd,
                input=_REMOTE_PROBE_SCRIPT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=timeout_s,
                check=False,
            )
    except subprocess.TimeoutExpired:
        base_report["probe_error"] = f"SSH probe timed out after {int(timeout_s)}s"
        return base_report
    except OSError as exc:
        base_report["probe_error"] = redact_secret_text(str(exc))
        return base_report

    if proc.returncode != 0:
        err_text = redact_secret_text((proc.stderr or proc.stdout or "").strip())
        base_report["probe_error"] = (
            err_text[:400] if err_text else f"SSH probe failed with exit code {proc.returncode}"
        )
        return base_report

    parsed: dict[str, Any] | None = None
    for line in reversed((proc.stdout or "").splitlines()):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        with contextlib.suppress(json.JSONDecodeError):
            candidate = json.loads(stripped)
            if isinstance(candidate, dict):
                parsed = candidate
                break
    if parsed is None:
        base_report["probe_error"] = "SSH remote Python probe did not return valid JSON"
        return base_report

    pkgs = parsed.get("packages") if isinstance(parsed.get("packages"), Mapping) else {}
    has_torch = pkgs.get("torch") is not None
    finetune_ready = all(
        pkgs.get(name) is not None for name in ("torch", "transformers", "peft", "trl", "safetensors")
    )
    steering_ready = all(pkgs.get(name) is not None for name in ("torch", "transformers", "safetensors"))
    base_report.update(
        {
            "reachable": True,
            "remote_os": str(parsed.get("remote_os") or ""),
            "python_version": str(parsed.get("python_version") or ""),
            "cuda_available": bool(parsed.get("cuda_available")) and has_torch,
            "gpu_name": parsed.get("gpu_name"),
            "gpu_vram_gb": float(parsed.get("gpu_vram_gb") or 0.0),
            "disk_free_gb": float(parsed.get("disk_free_gb") or 0.0),
            "packages": dict(pkgs),
            "finetune_ready": finetune_ready,
            "steering_ready": steering_ready,
            "probe_error": None,
        }
    )
    return base_report


def _best_effort_remote_kill(
    host: SshHostConfig,
    *,
    key_path: Path,
    ssh_bin: str,
    remote_job_dir: str,
    env: Mapping[str, str],
    run_cmd: Callable[..., subprocess.CompletedProcess[str]],
    remote_os: str = "",
    durable: bool = False,
) -> None:
    cmd = build_ssh_base_args(host, key_path=key_path, ssh_bin=ssh_bin, connect_timeout=5)
    run_input: str | None = None
    if durable:
        cmd.append(f"{_remote_python_expr(host.remote_python)} -")
        run_input = _DURABLE_STATUS_SOURCE + (
            "import signal\n"
            f"root = Path({remote_job_dir!r}).expanduser()\n"
            "pid = read_int(root / '.df_pid')\n"
            "if pid is not None and pid > 0 and not (root / '.df_exit_code').exists() and worker_running(root):\n"
            "    if os.name == 'nt':\n"
            "        subprocess.run(['taskkill', '/T', '/F', '/PID', str(pid)], check=False)\n"
            "    else:\n"
            "        os.killpg(pid, signal.SIGTERM)\n"
        )
    elif remote_os == "Windows":
        cmd.append(f"{_remote_python_expr(host.remote_python)} -")
        run_input = (
            "import os, pathlib, subprocess\n"
            f"p = pathlib.Path(os.path.expanduser({remote_job_dir!r})) / '.df_pid'\n"
            "if p.is_file():\n"
            "    pid = p.read_text(encoding='utf-8', errors='ignore').strip()\n"
            "    if pid.isdigit():\n"
            "        subprocess.run(['taskkill', '/T', '/F', '/PID', pid], capture_output=True, check=False)\n"
        )
    else:
        pid_expr = f"{_remote_shell_expr(remote_job_dir)}/.df_pid"
        cmd.append(f"if [ -f {pid_expr} ]; then kill -TERM $(cat {pid_expr}) 2>/dev/null || true; fi")
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        run_cmd(
            cmd,
            **({"input": run_input} if run_input is not None else {"stdin": subprocess.DEVNULL}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=dict(env),
            timeout=8,
            check=False,
        )


def run_ssh_script(
    *,
    host: SshHostConfig,
    vault: WorkspaceSecretVault,
    script: str,
    uploads: Sequence[tuple[str, bytes | Path]],
    job_tag: str = "ssh_job",
    download_dir: Path | None = None,
    on_stage: Callable[[str], None] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    timeout_s: float = 14400.0,
    cancel_event: threading.Event | None = None,
    on_process_start: Callable[[subprocess.Popen[Any]], None] | None = None,
    durable: bool = False,
    detach: bool = False,
    ssh_bin: str | None = None,
    scp_bin: str | None = None,
    run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    popen_factory: Callable[..., subprocess.Popen[Any]] = subprocess.Popen,
) -> dict[str, Any]:
    """Run over SSH, optionally using a durable worker or returning after detached launch."""
    if cancel_event is not None and cancel_event.is_set():
        raise StudioRunCancelled("Cancelled by user")
    if not host.is_configured():
        raise StudioError("DF618", "SSH host is not configured")
    require_text(script, "script", max_chars=2_000_000)

    resolved_ssh = _resolve_binary(ssh_bin, "ssh")
    resolved_scp = _resolve_binary(scp_bin, "scp")
    if not resolved_ssh or not resolved_scp:
        raise StudioError("DF611", "OpenSSH client binaries ('ssh' and 'scp') are required")

    safe_tag = _safe_job_tag(job_tag)
    script_filename = f"{safe_tag}.py"
    remote_job_dir = _remote_run_directory(host, job_tag)
    durable = durable or detach
    if durable and not (0 < timeout_s <= threading.TIMEOUT_MAX):
        raise StudioError("DF618", "Invalid durable SSH run timeout")
    env = sanitized_subprocess_env(allow_hf_cache=False)

    if on_stage is not None:
        on_stage("connecting_ssh")

    with materialize_ephemeral_ssh_key(vault, host.host_id) as key_path:
        if cancel_event is not None and cancel_event.is_set():
            raise StudioRunCancelled("Cancelled by user")

        dir_expr = _remote_shell_expr(remote_job_dir)
        mkdir_script = (
            "import json, os, pathlib, platform, time\n"
            f"p = pathlib.Path(os.path.expanduser({remote_job_dir!r})).resolve()\n"
            "p.mkdir(parents=True, exist_ok=True)\n"
            "claimed = True\n"
            f"if {durable!r}:\n"
            "    try:\n"
            "        with (p / '.df_job_meta.json').open('x', encoding='utf-8') as metadata:\n"
            f"            json.dump({{'version': 1, 'script': {script_filename!r}, 'created_at': time.time()}}, metadata)\n"
            "    except FileExistsError:\n"
            "        claimed = False\n"
            'print(json.dumps({"cwd": p.as_posix(), "os": platform.system(), "claimed": claimed}))\n'
        )
        mkdir_cmd = build_ssh_base_args(host, key_path=key_path, ssh_bin=resolved_ssh)
        mkdir_cmd.append(f"{_remote_python_expr(host.remote_python)} -")
        mkdir_proc = run_cmd(
            mkdir_cmd,
            input=mkdir_script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
            check=False,
        )
        if mkdir_proc.returncode != 0:
            err_msg = redact_secret_text((mkdir_proc.stderr or mkdir_proc.stdout or "").strip())
            raise StudioError("DF099", err_msg[:400] or f"SSH mkdir failed (rc={mkdir_proc.returncode})")
        resolved_remote_job_dir: str | None = None
        remote_os = ""
        for line in reversed((mkdir_proc.stdout or "").splitlines()):
            sline = line.strip()
            if sline.startswith("{"):
                with contextlib.suppress(json.JSONDecodeError):
                    meta = json.loads(sline)
                    if isinstance(meta, Mapping) and meta.get("cwd"):
                        if durable and meta.get("claimed") is not True:
                            raise StudioError("DF618", "Durable SSH run already exists; reattach using its job tag")
                        resolved_remote_job_dir = str(meta["cwd"])
                        remote_os = str(meta.get("os") or "")
                        break
        if resolved_remote_job_dir is None:
            if durable:
                raise StudioError("DF099", "Could not confirm the remote durable job directory")
            pwd_lines = [line.strip() for line in (mkdir_proc.stdout or "").splitlines() if line.strip().startswith("/")]
            resolved_remote_job_dir = posixpath.normpath(pwd_lines[-1]) if pwd_lines else None

        if on_stage is not None:
            on_stage("uploading_dataset")

        with tempfile.TemporaryDirectory(prefix="df_ssh_stage_") as stage_raw:
            stage_dir = Path(stage_raw)
            staged_items: list[tuple[Path, str]] = []
            destinations = {destination_key(script_filename)}
            if durable:
                destinations.update(destination_key(name) for name in (
                    ".df_runner.py", ".df_job_meta.json", ".df_pid", ".df_stdout.log", ".df_exit_code",
                    ".df_pid.tmp", ".df_exit_code.tmp",
                ))
            for remote_name, content in uploads:
                rel = _safe_remote_rel_path(remote_name)
                key = destination_key(rel)
                if key in destinations:
                    raise StudioError("DF618", "Duplicate normalized SSH upload destination")
                destinations.add(key)
                local_file = contained_destination(stage_dir, rel)
                local_file.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, Path):
                    shutil.copyfile(content, local_file)
                else:
                    local_file.write_bytes(content)
                staged_items.append((local_file, rel))

            local_script = stage_dir / script_filename
            local_script.write_text(script, encoding="utf-8")
            staged_items.append((local_script, script_filename))
            if durable:
                runner_script = stage_dir / ".df_runner.py"
                runner_script.write_text(_DURABLE_RUNNER_SOURCE, encoding="utf-8")
                staged_items.append((runner_script, runner_script.name))

            subdirs = sorted({posixpath.dirname(rel) for _lf, rel in staged_items if "/" in rel})
            if subdirs:
                sub_targets = [f"{remote_job_dir}/{sub}" for sub in subdirs]
                sub_script = (
                    "import os, pathlib\n"
                    f"for d in {sub_targets!r}:\n"
                    "    pathlib.Path(os.path.expanduser(d)).mkdir(parents=True, exist_ok=True)\n"
                )
                sub_cmd = build_ssh_base_args(host, key_path=key_path, ssh_bin=resolved_ssh)
                sub_cmd.append(f"{_remote_python_expr(host.remote_python)} -")
                sub_proc = run_cmd(
                    sub_cmd,
                    input=sub_script,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    timeout=30,
                    check=False,
                )
                if sub_proc.returncode != 0:
                    err_msg = redact_secret_text((sub_proc.stderr or sub_proc.stdout or "").strip())
                    raise StudioError("DF099", err_msg[:400] or "SSH upload directory setup failed")

            scp_base_dir = remote_job_dir[2:] if (remote_os == "Windows" and remote_job_dir.startswith("~/")) else remote_job_dir
            for local_file, rel in staged_items:
                scp_cmd = build_scp_base_args(host, key_path=key_path, scp_bin=resolved_scp)
                scp_cmd.extend([str(local_file), f"{host.username}@{host.hostname}:{scp_base_dir}/{rel}"])
                up_proc = run_cmd(
                    scp_cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    timeout=300,
                    check=False,
                )
                if up_proc.returncode != 0:
                    err_msg = redact_secret_text((up_proc.stderr or up_proc.stdout or "").strip())
                    raise StudioError("DF099", err_msg[:400] or f"SCP upload failed for {rel}")

        if cancel_event is not None and cancel_event.is_set():
            raise StudioRunCancelled("Cancelled by user")

        if on_stage is not None:
            on_stage("running_training")

        if durable:
            action = "detach" if detach else "start"
            command = (
                f"{_remote_python_expr(host.remote_python)} -u -X utf8 "
                f".df_runner.py {action} {script_filename} {float(timeout_s)}"
            )
            if remote_os == "Windows" and resolved_remote_job_dir:
                win_job_dir = resolved_remote_job_dir.replace("/", "\\")
                remote_exec_cmd = f'cd /d "{win_job_dir}" && {command}'
            else:
                remote_exec_cmd = f"cd {dir_expr} && {command}"
        elif remote_os == "Windows" and resolved_remote_job_dir:
            win_job_dir = resolved_remote_job_dir.replace("/", "\\")
            remote_exec_cmd = (
                f'cd /d "{win_job_dir}" && '
                f'{_remote_python_expr(host.remote_python)} -u -X utf8 -c '
                f'"import os,runpy;open(\'.df_pid\',\'w\').write(str(os.getpid())+\'\\n\');'
                f'runpy.run_path({script_filename!r},run_name=\'__main__\')"'
            )
        else:
            remote_exec_cmd = (
                f"cd {dir_expr} && printf '%s\\n' \"$$\" > .df_pid && "
                f"PYTHONUNBUFFERED=1 exec {_remote_python_expr(host.remote_python)} {shlex.quote(script_filename)}"
            )
        ssh_exec_cmd = build_ssh_base_args(host, key_path=key_path, ssh_bin=resolved_ssh)
        ssh_exec_cmd.append(remote_exec_cmd)

        if detach:
            started = run_cmd(
                ssh_exec_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                encoding="utf-8", errors="replace", env=env, timeout=30, check=False,
            )
            if started.returncode != 0:
                raise StudioError("DF099", "SSH detached launch could not be confirmed; check remote run status")
            try:
                pid = json.loads(started.stdout.splitlines()[-1])["pid"]
                if type(pid) is not int or pid <= 0:
                    raise ValueError("invalid pid")
            except (IndexError, KeyError, TypeError, ValueError):
                raise StudioError("DF099", "Invalid detached SSH launch response; check remote run status") from None
            return {
                "ok": True, "state": "running", "pid": pid, "job_tag": safe_tag,
                "ssh_remote": True, "resolved_runtime_spec": f"ssh:{host.host_id}",
                "remote_job_dir": resolved_remote_job_dir or remote_job_dir,
            }

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": env,
            "start_new_session": (os.name != "nt"),
        }
        proc = popen_factory(ssh_exec_cmd, **popen_kwargs)
        timed_out = threading.Event()

        def _on_timeout() -> None:
            timed_out.set()
            terminate_local_process_tree(proc)

        timer = threading.Timer(float(timeout_s), _on_timeout)
        timer.daemon = True

        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            total_len = 0
            try:
                for line in iter(proc.stderr.readline, ""):
                    stderr_chunks.append(line)
                    total_len += len(line)
                    while total_len > _MAX_STDIO_TAIL_CHARS and len(stderr_chunks) > 1:
                        removed = stderr_chunks.pop(0)
                        total_len -= len(removed)
            finally:
                with contextlib.suppress(OSError):
                    proc.stderr.close()

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)

        events: list[dict[str, Any]] = []
        tail_buf = ""
        line_buf = ""
        returncode = None
        try:
            if on_process_start is not None:
                on_process_start(proc)
            timer.start()
            stderr_thread.start()
            assert proc.stdout is not None
            for chunk in iter(proc.stdout.readline, ""):
                if cancel_event is not None and cancel_event.is_set():
                    terminate_local_process_tree(proc)
                    break
                tail_buf = (tail_buf + chunk)[-_MAX_STDIO_TAIL_CHARS:]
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
            with contextlib.suppress(OSError):
                proc.stdout.close()
            returncode = proc.wait()
        finally:
            timer.cancel()
            if returncode is None or returncode != 0:
                try:
                    if not durable:
                        with contextlib.suppress(Exception):  # Preserve the worker/callback error.
                            _best_effort_remote_kill(
                                host, key_path=key_path, ssh_bin=resolved_ssh,
                                remote_job_dir=remote_job_dir, env=env, run_cmd=run_cmd,
                                remote_os=remote_os,
                            )
                finally:
                    terminate_local_process_tree(proc)
            if proc.stdout is not None:
                with contextlib.suppress(OSError):
                    proc.stdout.close()
            proc.wait()
            if stderr_thread.ident is not None:
                stderr_thread.join(timeout=2.0)
            if proc.stderr is not None:
                with contextlib.suppress(OSError):
                    proc.stderr.close()

        stderr_text = redact_secret_text("".join(stderr_chunks)[-_MAX_STDIO_TAIL_CHARS:])

        if cancel_event is not None and cancel_event.is_set():
            _best_effort_remote_kill(
                host,
                key_path=key_path,
                ssh_bin=resolved_ssh,
                remote_job_dir=remote_job_dir,
                env=env,
                run_cmd=run_cmd,
                remote_os=remote_os,
                durable=durable,
            )
            raise StudioRunCancelled("Cancelled by user")
        if timed_out.is_set():
            _best_effort_remote_kill(
                host,
                key_path=key_path,
                ssh_bin=resolved_ssh,
                remote_job_dir=remote_job_dir,
                env=env,
                run_cmd=run_cmd,
                remote_os=remote_os,
                durable=durable,
            )
            raise StudioError("DF626", f"SSH remote compute run timed out after {int(timeout_s)}s")
        if returncode != 0:
            if durable and returncode == 255:
                raise StudioError("DF099", "SSH connection lost; reattach using the existing run ID")
            err_detail = stderr_text.strip() or " ".join(tail_buf.splitlines()[-6:]).strip()
            clean_err = redact_secret_text(err_detail)[-400:]
            suffix = f": {clean_err}" if clean_err else ""
            raise StudioError("DF099", f"SSH remote compute exited with code {returncode}{suffix}")

        downloaded: dict[str, str] = {}
        download_metadata: dict[str, dict[str, Any]] = {}
        if download_dir is not None:
            targets, target_meta = extract_emitted_artifact_targets(events)
            artifact_meta_map = target_meta.get("artifact_metadata") or {}
            if targets:
                if on_stage is not None:
                    on_stage("downloading_adapter" if target_meta.get("has_training_completed") else "downloading_artifacts")
                download_dir.mkdir(parents=True, exist_ok=True)
                for local_key, raw_remote in targets:
                    resolved_remote = _resolve_remote_artifact_path(
                        remote_job_dir,
                        raw_remote,
                        resolved_remote_job_dir=resolved_remote_job_dir,
                    )
                    safe_name = Path(resolved_remote).name
                    _safe_remote_rel_path(safe_name)
                    if not safe_name or safe_name in {".", ".."}:
                        raise StudioError("DF618", f"Invalid emitted artifact filename: {raw_remote}")
                    local_path = download_dir / safe_name
                    ameta = artifact_meta_map.get(local_key) if isinstance(artifact_meta_map, Mapping) else None
                    expected_sha = ameta.get("sha256") if isinstance(ameta, Mapping) else None

                    tmp_file = download_dir / f".{safe_name}.{os.getpid()}.{threading.get_ident()}.tmp"
                    with contextlib.suppress(OSError):
                        tmp_file.unlink()
                    tmp_dir = download_dir / f".{safe_name}.{os.getpid()}.{threading.get_ident()}.dir.tmp"
                    try:
                        scp_dl = build_scp_base_args(host, key_path=key_path, scp_bin=resolved_scp)
                        scp_dl.extend([f"{host.username}@{host.hostname}:{resolved_remote}", str(tmp_file)])
                        dl_proc = run_cmd(
                            scp_dl,
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            env=env,
                            timeout=1800,
                            check=False,
                        )
                        if dl_proc.returncode == 0 and tmp_file.is_file():
                            actual_sha, actual_size = _sha256_file_stream(tmp_file)
                            if expected_sha is not None and actual_sha != expected_sha:
                                raise StudioError(
                                    "DF099",
                                    f"Downloaded SSH artifact SHA-256 mismatch for {safe_name}",
                                )
                            tmp_file.replace(local_path)
                            downloaded[local_key] = str(local_path)
                            download_metadata[local_key] = {
                                "path": str(local_path),
                                "size_bytes": actual_size,
                                "sha256": actual_sha,
                                "verified_sha256": expected_sha is not None,
                            }
                        else:
                            with contextlib.suppress(OSError):
                                tmp_file.unlink()
                            if tmp_dir.exists():
                                shutil.rmtree(tmp_dir, ignore_errors=True)
                            scp_dir = build_scp_base_args(
                                host,
                                key_path=key_path,
                                scp_bin=resolved_scp,
                                recursive=True,
                            )
                            scp_dir.extend([f"{host.username}@{host.hostname}:{resolved_remote}", str(tmp_dir)])
                            dir_proc = run_cmd(
                                scp_dir,
                                stdin=subprocess.DEVNULL,
                                capture_output=True,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                                env=env,
                                timeout=1800,
                                check=False,
                            )
                            if dir_proc.returncode != 0 or not tmp_dir.is_dir():
                                err_msg = redact_secret_text(
                                    (dir_proc.stderr or dl_proc.stderr or dl_proc.stdout or "").strip()
                                )
                                raise StudioError(
                                    "DF099",
                                    err_msg[:400] or f"Failed to download SSH artifact {safe_name}",
                                )
                            if local_path.is_dir():
                                shutil.rmtree(local_path)
                            elif local_path.exists() or local_path.is_symlink():
                                local_path.unlink()
                            tmp_dir.replace(local_path)
                            downloaded[local_key] = str(local_path)
                    finally:
                        for partial in (tmp_file, tmp_dir):
                            with contextlib.suppress(OSError):
                                if partial.is_dir() and not partial.is_symlink():
                                    shutil.rmtree(partial)
                                else:
                                    partial.unlink(missing_ok=True)

    return {
        "ok": True,
        "stdout": redact_secret_text(tail_buf),
        "stderr": stderr_text,
        "events": events,
        "downloaded_artifacts": downloaded,
        "download_metadata": download_metadata,
        "resolved_runtime_spec": f"ssh:{host.host_id}",
        "ssh_remote": True,
        "local_compute": False,
        "gpu_auto_shutdown": False,
        "ssh_target": host.display_target(),
        "remote_job_dir": resolved_remote_job_dir or remote_job_dir,
    }


def exec_ssh_cell(
    *,
    host: SshHostConfig,
    vault: WorkspaceSecretVault,
    code: str,
    timeout_s: int = 120,
    runner: Callable[..., dict[str, Any]] = run_ssh_script,
) -> dict[str, Any]:
    """Execute an interactive Python scratchpad cell on the configured SSH remote GPU host."""
    require_text(code, "code", max_chars=65536)
    return runner(
        host=host,
        vault=vault,
        script=code,
        uploads=(),
        job_tag="scratchpad_cell",
        download_dir=None,
        timeout_s=float(timeout_s),
    )


class SshComputeBackend:
    """ComputeBackend implementation executing Studio scripts on a remote GPU over OpenSSH."""

    name: str = "ssh_remote"

    def __init__(
        self,
        *,
        get_host_config: Callable[[], SshHostConfig],
        secret_vault: WorkspaceSecretVault,
        runner_getter: Callable[[], Callable[..., dict[str, Any]]] | None = None,
        probe_getter: Callable[[], Callable[..., dict[str, Any]]] | None = None,
    ) -> None:
        self._get_host_config = get_host_config
        self._secret_vault = secret_vault
        self._runner_getter = runner_getter or (lambda: run_ssh_script)
        self._probe_getter = probe_getter or (lambda: probe_ssh_remote)

    def probe(self, *, host_id: str = "") -> dict[str, Any]:
        host = self._get_host_config()
        if host_id.strip():
            host = SshHostConfig(
                host_id=host_id.strip(),
                hostname=host.hostname,
                port=host.port,
                username=host.username,
                remote_work_dir=host.remote_work_dir,
                remote_python=host.remote_python,
                host_key_policy=host.host_key_policy,
                known_hosts_path=host.known_hosts_path,
                connect_timeout_s=host.connect_timeout_s,
            )
        prober = self._probe_getter()
        return prober(host, vault=self._secret_vault, timeout_s=float(host.connect_timeout_s))

    def launch(self, request: ComputeLaunchRequest) -> dict[str, Any]:
        host = self._get_host_config()
        runner = self._runner_getter()
        raw_timeout = request.extra.get("timeout_s", 14400.0)
        timeout_s = float(raw_timeout) if isinstance(raw_timeout, (int, float)) else 14400.0
        runner_options = {}
        if runner is run_ssh_script:
            runner_options["durable"] = True
        if request.extra.get("detach") is True:
            runner_options["detach"] = True
        return runner(
            host=host,
            vault=self._secret_vault,
            script=request.script,
            uploads=request.uploads,
            job_tag=request.job_tag,
            download_dir=request.download_dir,
            on_stage=request.on_stage,
            on_event=request.on_event,
            timeout_s=timeout_s,
            cancel_event=request.cancel_event,
            on_process_start=request.on_process_start,
            **runner_options,
        )

    def poll_remote_run(
        self,
        job_tag: str,
        *,
        ssh_bin: str | None = None,
        run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> dict[str, Any]:
        """Query a durable run using a fresh SSH connection."""
        status = {"state": "unknown", "pid": None, "exit_code": None, "log_tail": "", "artifacts_present": False}
        host = self._get_host_config()
        require_text(job_tag, "job_tag", max_chars=128)
        if not host.is_configured():
            raise StudioError("DF618", "SSH host is not configured")
        resolved_ssh = _resolve_binary(ssh_bin, "ssh")
        if not resolved_ssh:
            raise StudioError("DF611", "OpenSSH client binary ('ssh') is required")
        remote_dir = _remote_run_directory(host, job_tag)
        probe = _DURABLE_STATUS_SOURCE + (
            f"root = Path({remote_dir!r}).expanduser().resolve()\n"
            f"print(json.dumps(remote_status(root, {_REMOTE_LOG_TAIL_BYTES})))\n"
        )
        with materialize_ephemeral_ssh_key(self._secret_vault, host.host_id) as key_path:
            command = build_ssh_base_args(host, key_path=key_path, ssh_bin=resolved_ssh)
            command.append(f"{_remote_python_expr(host.remote_python)} -")
            try:
                result = run_cmd(
                    command, input=probe, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", env=sanitized_subprocess_env(allow_hf_cache=False),
                    timeout=host.connect_timeout_s + 10, check=False,
                )
                if result.returncode != 0:
                    return status
                record = json.loads((result.stdout or "").splitlines()[-1])
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                return status
        if not isinstance(record, dict) or record.get("state") not in ("running", "completed", "failed", "unknown"):
            return status
        tail = record.get("log_tail")
        tail = redact_secret_text(tail) if isinstance(tail, str) else ""
        return {
            "state": record["state"],
            "pid": record.get("pid") if type(record.get("pid")) is int else None,
            "exit_code": record.get("exit_code") if type(record.get("exit_code")) is int else None,
            "log_tail": tail.encode("utf-8", "replace")[-_REMOTE_LOG_TAIL_BYTES:].decode("utf-8", "ignore"),
            "artifacts_present": record.get("artifacts_present") is True,
        }

    def reattach_remote_run(
        self,
        job_tag: str,
        *,
        ssh_bin: str | None = None,
        run_cmd: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> dict[str, Any]:
        """Recover the existing run's state and latest log without relaunching it."""
        return self.poll_remote_run(job_tag, ssh_bin=ssh_bin, run_cmd=run_cmd)

    def cancel(self, handle: ComputeRunHandle) -> bool:
        handle.cancel_event.set()
        if handle.proc is not None:
            terminate_local_process_tree(handle.proc)
        if handle.cancel_callback is not None:
            handle.cancel_callback()
        return True


def secrets_status_payload(
    vault: WorkspaceSecretVault,
    *,
    slot: str = "",
    configured_ssh_host_id: str = "default",
) -> dict[str, Any]:
    """Return Keychain slot presence metadata without exposing secret values."""
    clean_slot = str(slot or "").strip()
    if clean_slot:
        try:
            validated = validate_secret_slot(clean_slot)
        except ValueError as exc:
            raise StudioError("DF618", str(exc)) from None
        slots_to_check = [validated]
    else:
        slots_to_check = list(STANDARD_SECRET_SLOTS)
        try:
            ssh_slot = ssh_key_slot(configured_ssh_host_id or "default")
        except ValueError:
            ssh_slot = ssh_key_slot("default")
        if ssh_slot not in slots_to_check:
            slots_to_check.append(ssh_slot)

    statuses: list[dict[str, Any]] = []
    for item_slot in slots_to_check:
        sec = vault.get_secret(item_slot)
        present = sec is not None
        if sec is not None:
            with sec:
                pass
        statuses.append(
            {
                "slot": item_slot,
                "present": present,
                "backend": vault.backend_name,
            }
        )
    return {
        "backend": vault.backend_name,
        "windows_max_blob_bytes": WINDOWS_CREDENTIAL_MAX_BYTES,
        "slots": statuses,
    }


def secrets_set_payload(
    vault: WorkspaceSecretVault,
    *,
    slot: str,
    value: str,
) -> dict[str, Any]:
    """Store a secret in Keychain and return Windows compatibility metadata without echoing value."""
    try:
        validated = validate_secret_slot(slot)
    except ValueError as exc:
        raise StudioError("DF618", str(exc)) from None
    if not isinstance(value, str) or not value or "\x00" in value or len(value) > 16384:
        raise StudioError("DF618", "secret value must be 1..=16384 chars without NUL")
    encoded_bytes, windows_compatible, warning = check_windows_keychain_compatibility(validated, value)
    try:
        vault.set_text(validated, value)
    except (OSError, ValueError) as exc:
        raise StudioError("DF099", redact_secret_text(str(exc))) from None
    return {
        "slot": validated,
        "present": True,
        "backend": vault.backend_name,
        "encoded_bytes": encoded_bytes,
        "windows_compatible": windows_compatible,
        "warning": warning,
    }


def secrets_delete_payload(
    vault: WorkspaceSecretVault,
    *,
    slot: str,
) -> dict[str, Any]:
    """Delete a secret slot from Keychain."""
    try:
        validated = validate_secret_slot(slot)
    except ValueError as exc:
        raise StudioError("DF618", str(exc)) from None
    deleted = vault.delete(validated)
    return {
        "slot": validated,
        "deleted": deleted,
        "present": False,
        "backend": vault.backend_name,
    }


def stage_bundle_over_ssh(
    host: SshHostConfig,
    *,
    vault: WorkspaceSecretVault,
    bundle_store: Any,
    bundle_id: str,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[Any], None] | None = None,
    ssh_bin: str | None = None,
    run_cmd: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
):
    """Stream a verified multimodal bundle into remote staging using resumable SHA-256 chunks."""
    from .transport import SshResumableChunkSink, transfer_bundle_resumable

    resolved_ssh = _resolve_binary(ssh_bin, "ssh")
    if not resolved_ssh:
        raise StudioError("DF611", "OpenSSH client 'ssh' was not found on PATH")
    env = sanitized_subprocess_env()
    with materialize_ephemeral_ssh_key(vault, host.host_id) as key_path:
        sink = SshResumableChunkSink(
            host,
            key_path=key_path,
            remote_base_dir=host.remote_work_dir,
            ssh_bin=resolved_ssh,
            env=env,
            run_cmd=run_cmd,
        )
        return transfer_bundle_resumable(
            bundle_store,
            bundle_id,
            sink,
            cancel_event=cancel_event,
            on_progress=on_progress,
        )


__all__ = [
    "SshComputeBackend",
    "SshHostConfig",
    "SshHostKeyPolicy",
    "build_scp_base_args",
    "build_ssh_base_args",
    "exec_ssh_cell",
    "materialize_ephemeral_ssh_key",
    "probe_ssh_remote",
    "run_ssh_script",
    "secrets_delete_payload",
    "secrets_set_payload",
    "secrets_status_payload",
    "stage_bundle_over_ssh",
]
