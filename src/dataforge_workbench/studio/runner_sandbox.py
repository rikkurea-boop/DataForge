"""Pure-stdlib OS sandbox launch descriptors (Phase 3).

NOTE: This module only constructs declarative ``SandboxLaunchSpec`` descriptors and does NOT
spawn or enforce OS isolation itself. Active subprocess sandboxing in Studio runs through
``dataforge_workbench.security.sandbox`` (called by ``studio.local``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .models import StudioError

SANDBOX_PROFILE_SCHEMA = "dataforge.runner_sandbox.v1"


@dataclass(frozen=True)
class SandboxLaunchSpec:
    """Platform-specific launch wrapper descriptor (not proof of runtime enforcement)."""

    schema_version: str
    platform: str
    mechanism: str
    allow_network: bool
    workspace_dir: str
    venv_dir: str
    argv: tuple[str, ...]
    profile_text: str
    teardown_flags: tuple[str, ...]
    enforced: bool = False
    descriptor_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sbpl_quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')


def render_macos_seatbelt_profile(
    workspace_dir: Path,
    venv_dir: Path,
    *,
    allow_network: bool = False,
) -> str:
    """Render a minimal macOS Seatbelt (SBPL) profile confining writes to workspace_dir."""
    ws = _sbpl_quote(Path(workspace_dir))
    venv = _sbpl_quote(Path(venv_dir))
    network_rule = "(allow network*)" if allow_network else "(deny network*)"
    return "\n".join(
        [
            "(version 1)",
            "(deny default)",
            '(import "system.sb")',
            "(allow process-exec)",
            "(allow process-fork)",
            "(allow signal (target self))",
            "(allow sysctl-read)",
            "(allow file-read-metadata)",
            '(allow file-read* (subpath "/usr") (subpath "/bin") (subpath "/sbin") (subpath "/System") (subpath "/Library") (subpath "/opt/homebrew") (subpath "/dev"))',
            f'(allow file-read* (subpath "{venv}"))',
            f'(allow file-read* file-write* (subpath "{ws}"))',
            network_rule,
            "",
        ]
    )


def build_sandbox_launch_spec(
    platform_name: str,
    *,
    workspace_dir: Path,
    venv_dir: Path,
    command: Sequence[str],
    allow_network: bool = False,
) -> SandboxLaunchSpec:
    """Build a fail-closed OS sandbox descriptor for darwin, linux, or win32."""
    cmd = tuple(str(part) for part in command)
    if not cmd:
        raise StudioError("DF618", "Sandbox launch command must be non-empty")
    ws = Path(workspace_dir)
    venv = Path(venv_dir)
    plat = platform_name.strip().lower()

    if plat == "darwin":
        profile = render_macos_seatbelt_profile(ws, venv, allow_network=allow_network)
        return SandboxLaunchSpec(
            schema_version=SANDBOX_PROFILE_SCHEMA,
            platform="darwin",
            mechanism="seatbelt",
            allow_network=allow_network,
            workspace_dir=str(ws),
            venv_dir=str(venv),
            argv=("sandbox-exec", "-p", profile, *cmd),
            profile_text=profile,
            teardown_flags=("PROCESS_GROUP_SIGTERM_THEN_SIGKILL",),
        )

    if plat == "linux":
        net_flag = () if allow_network else ("--net",)
        profile = f"landlock+unshare(allow_network={allow_network}, rw={ws}, ro={venv})"
        return SandboxLaunchSpec(
            schema_version=SANDBOX_PROFILE_SCHEMA,
            platform="linux",
            mechanism="landlock_unshare",
            allow_network=allow_network,
            workspace_dir=str(ws),
            venv_dir=str(venv),
            argv=("unshare", *net_flag, "--", *cmd),
            profile_text=profile,
            teardown_flags=("PR_SET_PDEATHSIG", "PROCESS_GROUP_SIGTERM_THEN_SIGKILL"),
        )

    if plat == "win32":
        profile = f"job_object(KILL_ON_JOB_CLOSE, allow_network={allow_network}, rw={ws}, ro={venv})"
        return SandboxLaunchSpec(
            schema_version=SANDBOX_PROFILE_SCHEMA,
            platform="win32",
            mechanism="job_object",
            allow_network=allow_network,
            workspace_dir=str(ws),
            venv_dir=str(venv),
            argv=cmd,
            profile_text=profile,
            teardown_flags=("JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE",),
        )

    raise StudioError("DF618", f"Unsupported sandbox platform: {platform_name!r}")
