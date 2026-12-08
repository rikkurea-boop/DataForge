"""OS kernel subprocess sandboxing (macOS Seatbelt, Linux Landlock, and env isolation)."""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import os
import platform
import re
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DENIED_HOME_SUBPATHS: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    ".netrc",
    ".docker",
)

_SAFE_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "PYTHONPATH",
    "PYTHONUNBUFFERED",
    "PYTHONDONTWRITEBYTECODE",
    "HF_HOME",
    "HUGGINGFACE_HUB_CACHE",
    "TORCH_HOME",
    "XDG_CACHE_HOME",
    "CUDA_VISIBLE_DEVICES",
    "PYTORCH_ENABLE_MPS_FALLBACK",
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
    "OMP_NUM_THREADS",
    "SYSTEMROOT",
    "WINDIR",
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "COMSPEC",
    "PATHEXT",
)
_SECRET_ENV_KEY_RE = re.compile(
    r"(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|PRIVATE_KEY|AWS_|GCP_|GOOGLE_APPLICATION_CREDENTIALS|SSH_AUTH_SOCK)",
    re.IGNORECASE,
)

# Linux Landlock constants (Linux 5.13+ ABI v1/v2/v3, x86_64 & aarch64 syscall numbers 444..446)
_PR_SET_NO_NEW_PRIVS = 38
_CLONE_NEWUSER = 0x10000000
_CLONE_NEWNET = 0x40000000
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1
_LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
_LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
_LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
_LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
_LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
_LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
_LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
_LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
_LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
_LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
_LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
_LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
_LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
_LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14
_LANDLOCK_FILE_READ_MASK = _LANDLOCK_ACCESS_FS_EXECUTE | _LANDLOCK_ACCESS_FS_READ_FILE
_LANDLOCK_FILE_WRITE_MASK = _LANDLOCK_FILE_READ_MASK | _LANDLOCK_ACCESS_FS_WRITE_FILE
_LANDLOCK_READ_MASK = (
    _LANDLOCK_ACCESS_FS_EXECUTE
    | _LANDLOCK_ACCESS_FS_READ_FILE
    | _LANDLOCK_ACCESS_FS_READ_DIR
)
_LANDLOCK_WRITE_MASK = (
    _LANDLOCK_READ_MASK
    | _LANDLOCK_ACCESS_FS_WRITE_FILE
    | _LANDLOCK_ACCESS_FS_REMOVE_DIR
    | _LANDLOCK_ACCESS_FS_REMOVE_FILE
    | _LANDLOCK_ACCESS_FS_MAKE_DIR
    | _LANDLOCK_ACCESS_FS_MAKE_REG
    | _LANDLOCK_ACCESS_FS_MAKE_SYM
)
_LANDLOCK_HANDLED_FS_V1 = (
    _LANDLOCK_WRITE_MASK
    | _LANDLOCK_ACCESS_FS_MAKE_CHAR
    | _LANDLOCK_ACCESS_FS_MAKE_FIFO
    | _LANDLOCK_ACCESS_FS_MAKE_SOCK
    | _LANDLOCK_ACCESS_FS_MAKE_BLOCK
)


class _LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


def sanitized_subprocess_env(
    base_env: Mapping[str, str] | None = None,
    *,
    extra_env: Mapping[str, str] | None = None,
    allow_hf_cache: bool = True,
) -> dict[str, str]:
    """Build a minimal allowlisted subprocess environment free of credential variables."""
    src = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}
    hf_keys = {"HF_HOME", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME", "XDG_CACHE_HOME"}
    for key in _SAFE_ENV_KEYS:
        if not allow_hf_cache and key in hf_keys:
            continue
        if key in src and not _SECRET_ENV_KEY_RE.search(key):
            clean[key] = str(src[key])
    if extra_env:
        for key, value in extra_env.items():
            if not _SECRET_ENV_KEY_RE.search(key):
                clean[str(key)] = str(value)
    return clean


@dataclass(frozen=True)
class SandboxPolicy:
    """Declarative OS-kernel containment policy for a DataForge child process."""

    workspace_dir: Path
    writable_dirs: tuple[Path, ...] = ()
    readable_dirs: tuple[Path, ...] = ()
    denied_paths: tuple[Path, ...] = ()
    allow_network: bool = False
    mode: str = "auto"  # auto | enforce | off
    read_workspace: bool = True

    def effective_denied_paths(self) -> tuple[Path, ...]:
        home = Path.home()
        items: list[Path] = [home / sub for sub in DEFAULT_DENIED_HOME_SUBPATHS]
        items.append(self.workspace_dir / ".secrets")
        hf_home = Path(os.environ.get("HF_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache") / "huggingface")
        items.extend((hf_home / "token", hf_home / "stored_tokens", home / ".huggingface"))
        token_path = os.environ.get("HF_TOKEN_PATH")
        if token_path:
            items.append(Path(token_path))
        items.extend(self.denied_paths)
        return _expand_unique_paths(items)


@dataclass
class SandboxedLaunch:
    """Prepared command, platform launch hooks, cleanup callback, and telemetry."""

    argv: list[str]
    preexec_fn: Callable[[], None] | None = None
    cleanup: Callable[[], None] = field(default=lambda: None)
    status: dict[str, Any] = field(default_factory=dict)
    launcher: Callable[..., Any] | None = None


def spawn_sandboxed_process(launch: SandboxedLaunch, **popen_kwargs: Any) -> Any:
    """Start a prepared command through its platform-specific launcher."""
    if launch.launcher is not None:
        return launch.launcher(**popen_kwargs)
    return subprocess.Popen(
        launch.argv,
        preexec_fn=launch.preexec_fn,  # noqa: PLW1509 - intentional sandbox preexec hook
        **popen_kwargs,
    )


def _expand_unique_paths(paths: Sequence[Path]) -> tuple[Path, ...]:
    seen: set[str] = set()
    out: list[Path] = []
    for raw in paths:
        for cand in (Path(raw),):
            candidates = [cand]
            try:
                resolved = cand.resolve()
                if str(resolved) != str(cand):
                    candidates.append(resolved)
            except OSError:
                pass
            for item in candidates:
                key = str(item)
                if key and key not in seen:
                    seen.add(key)
                    out.append(item)
    return tuple(out)


def _sbpl_literal(path: Path) -> str:
    s = str(path)
    if any(ch in s for ch in ('"', "\\", "\n", "\r", "\x00")):
        raise ValueError(f"Unsafe path character for Seatbelt profile: {s!r}")
    return f'"{s}"'


def _python_prefix_roots(executable_paths: Sequence[Path]) -> list[Path]:
    roots: list[Path] = [
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(__file__).resolve().parents[2],
    ]
    for exe in executable_paths:
        p = Path(exe)
        roots.append(p.parent.parent if len(p.parts) >= 2 else p.parent)
        try:
            rp = p.resolve()
            roots.append(rp.parent.parent if len(rp.parts) >= 2 else rp.parent)
        except OSError:
            pass
    return roots


def build_macos_seatbelt_profile(
    policy: SandboxPolicy,
    *,
    executable_paths: Sequence[Path] = (),
) -> str:
    """Render an Apple Seatbelt SBPL profile enforcing workspace/cache isolation."""
    system_read_roots = (
        Path("/System"),
        Path("/usr"),
        Path("/bin"),
        Path("/sbin"),
        Path("/Library"),
        Path("/opt"),
        Path("/private/var/db"),
        Path("/private/var/run"),
        Path("/private/etc"),
        Path("/dev"),
        Path("/AppleInternal"),
    )
    read_paths = _expand_unique_paths(
        [
            *system_read_roots,
            *([policy.workspace_dir] if policy.read_workspace else []),
            *policy.readable_dirs,
            *policy.writable_dirs,
            *_python_prefix_roots(executable_paths),
        ]
    )
    write_paths = _expand_unique_paths(list(policy.writable_dirs))
    denied = policy.effective_denied_paths()

    lines = [
        "(version 1)",
        "(deny default)",
        '(import "bsd.sb")',
        "(allow process-exec process-fork signal sysctl-read mach-lookup ipc-posix-shm* iokit-open)",
        "(allow file-read-metadata)",
        "(allow file-read*",
        *[f"  (subpath {_sbpl_literal(p)})" for p in read_paths],
        ")",
        "(allow file-write*",
        '  (literal "/dev/null")',
        '  (literal "/dev/zero")',
        '  (literal "/dev/tty")',
        '  (literal "/dev/dtracehelper")',
        *[f"  (subpath {_sbpl_literal(p)})" for p in write_paths],
        ")",
        "(allow network*)" if policy.allow_network else "(deny network*)",
    ]
    if denied:
        # Place deny rules AFTER allow rules and target explicit subpaths so `.secrets` inside workspace is blocked.
        lines.append("(deny file-read* file-write*")
        for p in denied:
            lines.append(f"  (subpath {_sbpl_literal(p)})")
        lines.append(")")
    return "\n".join(lines) + "\n"


def _linux_allowed_paths(paths: Sequence[Path], denied_paths: Sequence[Path]) -> tuple[Path, ...]:
    """Split ancestor grants; new output files require a subdirectory without denied children."""
    denied = tuple(path.resolve() for path in denied_paths)
    allowed: list[Path] = []
    visited: set[Path] = set()

    def visit(path: Path) -> None:
        path = path.resolve()
        if path in visited or any(path.is_relative_to(item) for item in denied):
            return
        visited.add(path)
        if any(item.is_relative_to(path) for item in denied):
            if path.is_dir():
                for child in path.iterdir():
                    visit(child)
        else:
            allowed.append(path)

    for path in paths:
        visit(path)
    return tuple(allowed)


def _isolate_linux_network() -> bool:
    """Enter an empty network namespace, falling back to userns+netns when unprivileged."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        if int(libc.unshare(ctypes.c_int(_CLONE_NEWNET))) == 0:
            return True
        return int(libc.unshare(ctypes.c_int(_CLONE_NEWUSER | _CLONE_NEWNET))) == 0
    except (OSError, AttributeError):
        return False


def apply_linux_landlock(
    policy: SandboxPolicy,
    *,
    executable_paths: Sequence[Path] = (),
    libc: Any | None = None,
    _force_linux: bool = False,
) -> bool:
    """Apply Linux Landlock filesystem restrictions inside the child preexec hook."""
    if not _force_linux:
        if not sys.platform.startswith("linux"):
            return False
        arch = platform.machine().lower()
        if arch not in {"x86_64", "amd64", "aarch64", "arm64"}:
            return False

    if libc is None:
        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        try:
            libc = ctypes.CDLL(libc_name, use_errno=True)
        except OSError:
            return False

    if hasattr(libc, "prctl") and hasattr(libc.prctl, "restype"):
        libc.prctl.restype = ctypes.c_int
    if hasattr(libc, "syscall") and hasattr(libc.syscall, "restype"):
        libc.syscall.restype = ctypes.c_long

    if (
        int(
            libc.prctl(
                ctypes.c_int(_PR_SET_NO_NEW_PRIVS),
                ctypes.c_ulong(1),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
            )
        )
        != 0
    ):
        return False

    abi = int(
        libc.syscall(
            ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET),
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION),
        )
    )
    if abi < 3:
        return False

    truncate_bit = _LANDLOCK_ACCESS_FS_TRUNCATE
    handled_fs = _LANDLOCK_HANDLED_FS_V1 | truncate_bit
    write_dir_mask = _LANDLOCK_WRITE_MASK | truncate_bit
    write_file_mask = _LANDLOCK_FILE_WRITE_MASK | truncate_bit

    ruleset_attr = _LandlockRulesetAttr(handled_access_fs=handled_fs)
    ruleset_fd = int(
        libc.syscall(
            ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET),
            ctypes.byref(ruleset_attr),
            ctypes.c_size_t(ctypes.sizeof(ruleset_attr)),
            ctypes.c_uint32(0),
        )
    )
    if ruleset_fd < 0:
        return False

    o_path = getattr(os, "O_PATH", os.O_RDONLY) | getattr(os, "O_CLOEXEC", 0)
    read_roots = _expand_unique_paths(
        [
            Path("/usr"),
            Path("/lib"),
            Path("/lib64"),
            Path("/bin"),
            Path("/sbin"),
            Path("/etc"),
            Path("/opt"),
            Path("/dev"),
            Path("/proc"),
            *_python_prefix_roots(executable_paths),
            *([policy.workspace_dir] if policy.read_workspace else []),
            *policy.readable_dirs,
        ]
    )
    write_roots = _expand_unique_paths(list(policy.writable_dirs))
    dev_rw = (Path("/dev/null"), Path("/dev/zero"), Path("/dev/tty"))

    def _add_path_rule(target: Path, dir_mask: int, file_mask: int) -> bool:
        if not target.exists():
            return True
        try:
            fd = os.open(str(target), o_path)
        except OSError:
            return True  # Omitting an inaccessible allow rule only reduces access.
        try:
            is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
            access_mask = dir_mask if is_dir else file_mask
            path_attr = _LandlockPathBeneathAttr(
                allowed_access=access_mask,
                parent_fd=fd,
            )
            return int(
                libc.syscall(
                    ctypes.c_long(_SYS_LANDLOCK_ADD_RULE),
                    ctypes.c_int(ruleset_fd),
                    ctypes.c_uint32(_LANDLOCK_RULE_PATH_BENEATH),
                    ctypes.byref(path_attr),
                    ctypes.c_uint32(0),
                )
            ) == 0
        finally:
            os.close(fd)

    try:
        denied = policy.effective_denied_paths()
        for rp in _linux_allowed_paths(read_roots, denied):
            if not _add_path_rule(rp, _LANDLOCK_READ_MASK, _LANDLOCK_FILE_READ_MASK):
                return False
        for wp in _linux_allowed_paths((*write_roots, *dev_rw), denied):
            if not _add_path_rule(wp, write_dir_mask, write_file_mask):
                return False
        rc = int(
            libc.syscall(
                ctypes.c_long(_SYS_LANDLOCK_RESTRICT_SELF),
                ctypes.c_int(ruleset_fd),
                ctypes.c_uint32(0),
            )
        )
        return rc == 0
    except (OSError, RuntimeError):
        return False
    finally:
        if isinstance(libc, ctypes.CDLL):
            with contextlib.suppress(OSError):
                os.close(ruleset_fd)


def prepare_sandboxed_command(
    command: Sequence[str],
    policy: SandboxPolicy,
    *,
    extra_executable_paths: Sequence[Path] = (),
) -> SandboxedLaunch:
    """Wrap a subprocess argv/preexec with the host OS kernel sandbox when enabled."""
    argv = [str(part) for part in command]
    mode = str(os.environ.get("DATAFORGE_SANDBOX_MODE") or policy.mode or "auto").strip().lower()
    if policy.mode == "enforce":
        mode = "enforce"
    writable_strs = [str(p) for p in _expand_unique_paths(list(policy.writable_dirs))]
    exe_paths = [Path(argv[0])] if argv else []
    exe_paths.extend(extra_executable_paths)

    if mode == "off":
        return SandboxedLaunch(
            argv=argv,
            status={
                "engine": "disabled",
                "enforced": False,
                "allow_network": policy.allow_network,
                "writable_roots": writable_strs,
            },
        )

    if sys.platform == "win32":
        from .windows_appcontainer import WindowsSandbox

        sandbox = WindowsSandbox(argv, policy, exe_paths)
        return SandboxedLaunch(
            # Windows isolation is applied at process creation, so plain Popen must fail.
            argv=[],
            cleanup=sandbox.cleanup,
            status={
                "engine": "windows_appcontainer",
                "enforced": True,
                "network_isolated": not policy.allow_network,
                "allow_network": policy.allow_network,
                "job_object": True,
                "writable_roots": writable_strs,
            },
            launcher=sandbox.launch,
        )

    if sys.platform == "darwin":
        sandbox_exec = "/usr/bin/sandbox-exec"
        if os.path.isfile(sandbox_exec):
            profile_text = build_macos_seatbelt_profile(
                policy,
                executable_paths=exe_paths,
            )
            if len(profile_text) < 65_536:
                return SandboxedLaunch(
                    argv=[sandbox_exec, "-p", profile_text, *argv],
                    status={
                        "engine": "macos_seatbelt",
                        "enforced": True,
                        "allow_network": policy.allow_network,
                        "writable_roots": writable_strs,
                    },
                )
            fd, sb_path_str = tempfile.mkstemp(prefix="dataforge-sb-", suffix=".sb")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(profile_text)

            def _cleanup() -> None:
                try:
                    os.unlink(sb_path_str)
                except OSError:
                    pass

            return SandboxedLaunch(
                argv=[sandbox_exec, "-f", sb_path_str, *argv],
                cleanup=_cleanup,
                status={
                    "engine": "macos_seatbelt",
                    "enforced": True,
                    "allow_network": policy.allow_network,
                    "writable_roots": writable_strs,
                },
            )
        if mode == "enforce":
            raise RuntimeError("DATAFORGE_SANDBOX_MODE=enforce: /usr/bin/sandbox-exec not found")

    if sys.platform.startswith("linux"):
        status = {
            "engine": "linux_landlock",
            "enforced": False,
            "network_isolated": policy.allow_network,
            "allow_network": policy.allow_network,
            "writable_roots": writable_strs,
        }

        def _linux_preexec() -> None:
            if not policy.allow_network:
                net_ok = _isolate_linux_network()
                status["network_isolated"] = net_ok
                if not net_ok:
                    raise RuntimeError("Linux network isolation enforcement failed")
            ok = apply_linux_landlock(policy, executable_paths=exe_paths)
            if not ok:
                raise RuntimeError("Linux Landlock enforcement failed")
            status["enforced"] = True

        return SandboxedLaunch(
            argv=argv,
            preexec_fn=_linux_preexec,
            status=status,
        )

    if mode == "enforce" or not policy.allow_network:
        raise RuntimeError(
            "Required OS kernel filesystem/network sandbox is unavailable on this platform"
        )

    return SandboxedLaunch(
        argv=argv,
        status={
            "engine": "env_only",
            "enforced": False,
            "allow_network": policy.allow_network,
            "writable_roots": writable_strs,
        },
    )
