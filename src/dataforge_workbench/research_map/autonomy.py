"""Human-granted, broker-signed workspace autonomy policy for Paper2Exec offline sandbox."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text
from .receipt_broker import sign_broker_receipt, verify_broker_receipt
from .schema import workspace_path
from .schema_v2 import check_id

AUTONOMY_SCHEMA_VERSION = "dataforge.paper2exec.autonomy_policy.v1"
AUTONOMY_MODES = ("manual", "sandbox_auto")
DEFAULT_MAX_TIMEOUT_S = 30.0
MIN_TIMEOUT_S = 1.0
MAX_TIMEOUT_S_CAP = 120.0
DEFAULT_MAX_OUTPUT_BYTES = 131_072
MIN_OUTPUT_BYTES = 4096
MAX_OUTPUT_BYTES_CAP = 1_048_576

DISALLOWED_ACTORS = frozenset({"mcp", "agent", "bot", "system", "auto"})


def is_valid_human_actor(human_actor: str) -> bool:
    """Reject empty strings and agent/system/MCP identifiers."""
    if not isinstance(human_actor, str):
        return False
    cleaned = human_actor.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered in DISALLOWED_ACTORS:
        return False
    return not lowered.startswith(("mcp:", "agent:", "bot:", "system:", "auto:"))


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _validate_timeout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("max_timeout_s must be a finite number")
    out = float(value)
    if not math.isfinite(out) or out < MIN_TIMEOUT_S or out > MAX_TIMEOUT_S_CAP:
        raise ValueError(
            f"max_timeout_s must be between {MIN_TIMEOUT_S} and {MAX_TIMEOUT_S_CAP}"
        )
    return out


def _validate_output_bytes(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("max_output_bytes must be an integer")
    if value < MIN_OUTPUT_BYTES or value > MAX_OUTPUT_BYTES_CAP:
        raise ValueError(
            f"max_output_bytes must be between {MIN_OUTPUT_BYTES} and {MAX_OUTPUT_BYTES_CAP}"
        )
    return value


def _validate_project_ids(raw: list[str] | tuple[str, ...] | None) -> list[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise TypeError("allowed_project_ids must be a list of project IDs or None")
    cleaned = sorted({check_id(str(item)) for item in raw if str(item).strip()})
    return cleaned or None


def _policy_path(workspace_root: Path | str) -> Path:
    root = Path(workspace_root).resolve()
    parent = workspace_path(Path("research_map"), root)
    path = workspace_path(parent / "_autonomy_policy.json", root)
    if root.is_symlink() or parent.is_symlink() or path.is_symlink():
        raise ValueError("Unsafe autonomy policy path")
    return path


@contextmanager
def _policy_lock(workspace_root: Path | str):
    root = Path(workspace_root).resolve()
    parent = workspace_path(Path("research_map"), root)
    if root.is_symlink() or parent.is_symlink():
        raise ValueError("Unsafe autonomy policy directory")
    parent.mkdir(parents=True, exist_ok=True)
    lock_path = workspace_path(parent / "_autonomy_policy.lock", root)
    if lock_path.is_symlink():
        raise ValueError("Unsafe autonomy policy lock path")
    with LocalFileLock(lock_path, timeout=10):
        yield


@dataclass(frozen=True)
class Paper2ExecAutonomyPolicy:
    policy_id: str
    mode: str
    granted_by: str
    granted_at: str
    allow_network: bool = False
    max_timeout_s: float = DEFAULT_MAX_TIMEOUT_S
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    allowed_project_ids: list[str] | None = None
    schema: str = AUTONOMY_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_manual_response(reason_code: str) -> dict[str, Any]:
    return {
        "schema": AUTONOMY_SCHEMA_VERSION,
        "policy_id": None,
        "mode": "manual",
        "granted_by": None,
        "granted_at": None,
        "allow_network": False,
        "max_timeout_s": DEFAULT_MAX_TIMEOUT_S,
        "max_output_bytes": DEFAULT_MAX_OUTPUT_BYTES,
        "allowed_project_ids": None,
        "active": False,
        "signature_valid": False,
        "reason_code": reason_code,
    }


def _strip_signature(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k != "broker_signature"}


def set_autonomy_policy(
    workspace_root: Path | str,
    mode: str,
    actor: str,
    *,
    max_timeout_s: float = DEFAULT_MAX_TIMEOUT_S,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    allowed_project_ids: list[str] | tuple[str, ...] | None = None,
    allow_network: bool = False,
    via_mcp: bool = False,
) -> dict[str, Any]:
    """Host/UI/CLI-only grant or revocation of workspace offline sandbox autonomy."""
    if via_mcp:
        raise PermissionError("Autonomy policy cannot be modified via MCP")
    if mode not in AUTONOMY_MODES:
        raise ValueError(f"Unsupported autonomy mode: {mode!r}")
    if allow_network is not False:
        raise PermissionError("Network access cannot be granted in sandbox_auto policy")
    if not is_valid_human_actor(actor):
        raise PermissionError("A non-agent human actor is required to change autonomy policy")

    clean_timeout = _validate_timeout(max_timeout_s)
    clean_output_bytes = _validate_output_bytes(max_output_bytes)
    clean_projects = _validate_project_ids(allowed_project_ids)
    policy = Paper2ExecAutonomyPolicy(
        policy_id=f"pol-{uuid4().hex[:12]}",
        mode=mode,
        granted_by=actor.strip(),
        granted_at=_now_iso(),
        allow_network=False,
        max_timeout_s=clean_timeout,
        max_output_bytes=clean_output_bytes,
        allowed_project_ids=clean_projects,
    )
    signed = sign_broker_receipt(workspace_root, policy.to_dict())
    with _policy_lock(workspace_root):
        path = _policy_path(workspace_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            path,
            json.dumps(signed, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True),
        )
    return {
        **_strip_signature(signed),
        "active": mode == "sandbox_auto",
        "signature_valid": True,
        "reason_code": "policy_active" if mode == "sandbox_auto" else "policy_manual",
    }


def load_autonomy_policy(workspace_root: Path | str) -> dict[str, Any]:
    """Fail-closed read of workspace autonomy policy. Never exposes broker_signature."""
    try:
        path = _policy_path(workspace_root)
    except ValueError:
        return _default_manual_response("invalid_or_tampered_policy")
    if not path.exists():
        return _default_manual_response("default_manual")
    if not path.is_file():
        return _default_manual_response("invalid_or_tampered_policy")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _default_manual_response("invalid_or_tampered_policy")
    if not isinstance(data, dict) or data.get("schema") != AUTONOMY_SCHEMA_VERSION:
        return _default_manual_response("invalid_or_tampered_policy")
    if not verify_broker_receipt(workspace_root, data):
        return _default_manual_response("invalid_or_tampered_policy")
    mode = data.get("mode")
    if mode not in AUTONOMY_MODES:
        return _default_manual_response("invalid_or_tampered_policy")
    if data.get("allow_network") is not False:
        return _default_manual_response("invalid_or_tampered_policy")
    if not is_valid_human_actor(str(data.get("granted_by") or "")):
        return _default_manual_response("invalid_or_tampered_policy")
    try:
        _validate_timeout(data.get("max_timeout_s"))  # type: ignore[arg-type]
        _validate_output_bytes(data.get("max_output_bytes"))  # type: ignore[arg-type]
        _validate_project_ids(data.get("allowed_project_ids"))
    except (TypeError, ValueError):
        return _default_manual_response("invalid_or_tampered_policy")
    active = mode == "sandbox_auto"
    return {
        **_strip_signature(data),
        "active": active,
        "signature_valid": True,
        "reason_code": "policy_active" if active else "policy_manual",
    }


def verify_sandbox_auto_policy(
    workspace_root: Path | str,
    project_id: str,
    *,
    timeout_s: float | None = None,
    max_output_bytes: int | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Check whether workspace sandbox_auto execution is currently authorized."""
    policy = load_autonomy_policy(workspace_root)
    if not policy.get("signature_valid"):
        return False, str(policy.get("reason_code") or "default_manual"), None
    if policy.get("mode") != "sandbox_auto":
        return False, "policy_manual", None
    if policy.get("allow_network") is not False:
        return False, "network_forbidden", None
    allowed = policy.get("allowed_project_ids")
    if isinstance(allowed, list) and allowed and project_id not in allowed:
        return False, "project_not_allowed", None
    if timeout_s is not None and (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(float(timeout_s))
        or float(timeout_s) <= 0
        or float(timeout_s) > float(policy["max_timeout_s"])
    ):
        return False, "timeout_exceeds_policy", None
    if max_output_bytes is not None and (
        isinstance(max_output_bytes, bool)
        or not isinstance(max_output_bytes, int)
        or max_output_bytes <= 0
        or max_output_bytes > int(policy["max_output_bytes"])
    ):
        return False, "output_limit_exceeds_policy", None
    return True, "ok", policy
