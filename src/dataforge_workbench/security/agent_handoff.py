"""Fenced agent-to-agent and account handoff with idempotent resume (DF-130).

Provides an explicit, pure-stdlib state machine persisted atomically at
``<workspace>/security/handoff_ledger.json`` with:
- Destination-time cross-project gating via ``verify_project_target``.
- Symlink-free ancestor and pinned file reads via ``reject_link_ancestors`` and
  ``open_artifact_file``.
- Atomic persistence via ``atomic_write_text`` under ``LocalFileLock``.
- Strictly monotonic fencing tokens per ``(project_id, run_id)``.
- Fail-closed re-authentication and permission-version validation on handoff.
- Idempotent command replay keyed by ``(run_id, idempotency_key)`` with zero
  duplicate execution or double-charging.
- Read-only session enforcement, cloud account expiration pausing, and
  reference-only handoff summaries built from ``project_memory``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

from dataforge_workbench.memory.project import project_memory
from dataforge_workbench.security.paths import (
    is_link_metadata,
    open_artifact_file,
    reject_link_ancestors,
)
from dataforge_workbench.security.project_gate import (
    ProjectGateError,
    verify_project_target,
)
from dataforge_workbench.security.secrets import redact_secret_text
from dataforge_workbench.state.locks import LocalFileLock
from dataforge_workbench.studio.models import atomic_write_text

LEDGER_SCHEMA_VERSION = 1
LEDGER_RELATIVE_PATH = Path("security") / "handoff_ledger.json"
LEDGER_LOCK_RELATIVE_PATH = Path("security") / "handoff_ledger.lock"

CapabilityScope = Literal["read_only", "read_write"]
CostUnits = int | float

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_MAX_TEXT_REF_LEN = 256
_MAX_MEMORY_LIMIT = 100
_MAX_ITEMS_LIMIT = 100
_ALLOWED_RESULT_REF_KEYS = frozenset(
    {
        "artifact_id",
        "case_id",
        "checkpoint_ref",
        "count",
        "eval_id",
        "run_id",
        "status",
    }
)
_BLOCKED_METADATA_SUBSTRINGS = (
    "secret",
    "token",
    "password",
    "api_key",
    "apikey",
    "auth",
    "credential",
    "prompt",
    "transcript",
    "message",
    "chat",
    "holdout",
    "correction",
    "corrected_output",
)


class HandoffState(StrEnum):
    """Explicit lifecycle states for a fenced agent run."""

    ACTIVE = "active"
    HANDING_OFF = "handing_off"
    TRANSFERRED = "transferred"
    PAUSED_AUTH_EXPIRED = "paused_auth_expired"
    CANCELLED = "cancelled"


_ALLOWED_TRANSITIONS: dict[HandoffState, frozenset[HandoffState]] = {
    HandoffState.ACTIVE: frozenset(
        {
            HandoffState.HANDING_OFF,
            HandoffState.PAUSED_AUTH_EXPIRED,
            HandoffState.CANCELLED,
        }
    ),
    HandoffState.HANDING_OFF: frozenset(
        {
            HandoffState.TRANSFERRED,
            HandoffState.PAUSED_AUTH_EXPIRED,
            HandoffState.CANCELLED,
        }
    ),
    HandoffState.TRANSFERRED: frozenset(
        {
            HandoffState.HANDING_OFF,
            HandoffState.PAUSED_AUTH_EXPIRED,
            HandoffState.CANCELLED,
        }
    ),
    HandoffState.PAUSED_AUTH_EXPIRED: frozenset(
        {
            HandoffState.HANDING_OFF,
            HandoffState.CANCELLED,
        }
    ),
    HandoffState.CANCELLED: frozenset(),
}

_DISPATCHABLE_STATES: frozenset[HandoffState] = frozenset(
    {HandoffState.ACTIVE, HandoffState.TRANSFERRED}
)


class HandoffError(ValueError):
    """Base structured fail-closed error for DF-130 handoff operations."""

    code: str = "handoff_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        project_id: str | None = None,
        run_id: str | None = None,
        fencing_token: int | None = None,
        permission_version: int | None = None,
    ) -> None:
        if code is not None:
            self.code = code
        self.project_id = project_id
        self.run_id = run_id
        self.fencing_token = fencing_token
        self.permission_version = permission_version
        super().__init__(redact_secret_text(message))

    def to_wire_dict(self) -> dict[str, Any]:
        """Return a safe structured payload without filesystem paths or secrets."""
        payload: dict[str, Any] = {
            "code": self.code,
            "message": str(self),
        }
        if self.project_id is not None:
            payload["project_id"] = self.project_id
        if self.run_id is not None:
            payload["run_id"] = self.run_id
        if self.fencing_token is not None:
            payload["fencing_token"] = self.fencing_token
        if self.permission_version is not None:
            payload["permission_version"] = self.permission_version
        return payload


class StaleFencingTokenError(HandoffError):
    """Raised when a stale token, revoked agent, or older permission version acts."""

    code = "stale_fencing_token"


class ReadOnlySessionError(HandoffError):
    """Raised when a read-only session attempts a mutating command."""

    code = "read_only_session"


class AuthExpiredError(HandoffError):
    """Raised when an expired account dispatches or resumes without fresh re-auth."""

    code = "auth_expired"


class HandoffAuthError(HandoffError):
    """Raised when session authentication or verifier checks fail."""

    code = "auth_failed"


class InvalidHandoffStateError(HandoffError):
    """Raised on disallowed state transitions or commands against cancelled runs."""

    code = "invalid_state"


class IdempotencyConflictError(HandoffError):
    """Raised when an idempotency key is reused for a different command."""

    code = "idempotency_conflict"


class RunNotFoundError(HandoffError):
    """Raised when no ledger entry exists for ``(project_id, run_id)``."""

    code = "run_not_found"


class RunAlreadyExistsError(HandoffError):
    """Raised when starting a run_id that already exists in the project ledger."""

    code = "run_already_exists"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _validate_identifier(value: str, label: str, *, pattern: re.Pattern[str] = _SAFE_ID_RE) -> str:
    if not isinstance(value, str):
        raise HandoffError(f"Invalid {label}: expected string", code="invalid_input")
    cleaned = value.strip()
    if not cleaned or ".." in cleaned or not pattern.fullmatch(cleaned):
        raise HandoffError(f"Invalid {label} identifier", code="invalid_input")
    return cleaned


def _validate_positive_int(value: int, label: str) -> int:
    if type(value) is not int or value < 1:
        raise HandoffError(f"Invalid {label}: expected positive integer", code="invalid_input")
    return value


def _validate_limit(value: int, label: str, *, maximum: int = _MAX_ITEMS_LIMIT) -> int:
    if type(value) is not int or not (1 <= value <= maximum):
        raise HandoffError(f"Invalid {label}: expected int in 1..{maximum}", code="invalid_input")
    return value


def _validate_cost_units(value: CostUnits) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HandoffError("Invalid cost_units: expected non-negative number", code="invalid_input")
    if isinstance(value, float) and not math.isfinite(value):
        raise HandoffError("Invalid cost_units: must be finite", code="invalid_input")
    dec = Decimal(str(value))
    if dec < 0:
        raise HandoffError("Invalid cost_units: must be non-negative", code="invalid_input")
    return dec


def _format_cost(dec: Decimal) -> CostUnits:
    if dec == dec.to_integral_value():
        return int(dec)
    return float(dec)


def _sanitize_text_ref(value: str | None, *, label: str = "reference") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise HandoffError(f"Invalid {label}: expected string or None", code="invalid_input")
    cleaned = redact_secret_text(value.strip())
    if not cleaned:
        return None
    if "\x00" in cleaned or "\r" in cleaned or "\n" in cleaned:
        raise HandoffError(f"Invalid {label}: contains control characters", code="invalid_input")
    return cleaned[:_MAX_TEXT_REF_LEN]


def _sanitize_result_ref(raw: Any) -> str | None:
    """Keep only safe, secret-redacted reference metadata from executor output."""
    if raw is None:
        return None
    if isinstance(raw, str):
        return _sanitize_text_ref(raw, label="result_ref")
    if isinstance(raw, Mapping):
        safe: dict[str, Any] = {}
        for key, val in sorted(raw.items()):
            if not isinstance(key, str):
                continue
            low = key.casefold()
            if any(part in low for part in _BLOCKED_METADATA_SUBSTRINGS):
                continue
            if key not in _ALLOWED_RESULT_REF_KEYS:
                continue
            if isinstance(val, str):
                safe[key] = _sanitize_text_ref(val, label=key)
            elif type(val) in (int, bool) or (isinstance(val, float) and math.isfinite(val)):
                safe[key] = val
        if not safe:
            return None
        return _sanitize_text_ref(
            json.dumps(safe, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            label="result_ref",
        )
    return _sanitize_text_ref(str(raw), label="result_ref")


def _assert_transition(current: HandoffState, target: HandoffState, *, run_id: str, project_id: str) -> None:
    allowed = _ALLOWED_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise InvalidHandoffStateError(
            f"Illegal state transition from {current.value} to {target.value}.",
            project_id=project_id,
            run_id=run_id,
        )


@dataclass(frozen=True)
class AgentSession:
    """Immutable authenticated agent/account session descriptor."""

    agent_id: str
    account_id: str
    project_id: str
    capability_scope: CapabilityScope = "read_write"
    permission_version: int = 1
    authenticated: bool = True
    account_expired: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "agent_id", _validate_identifier(self.agent_id, "agent_id"))
        object.__setattr__(self, "account_id", _validate_identifier(self.account_id, "account_id"))
        object.__setattr__(self, "project_id", _validate_identifier(self.project_id, "project_id"))
        if self.capability_scope not in ("read_only", "read_write"):
            raise HandoffError(
                f"Invalid capability_scope: {self.capability_scope!r}",
                code="invalid_input",
            )
        _validate_positive_int(self.permission_version, "permission_version")
        if type(self.authenticated) is not bool:
            raise HandoffError("Invalid authenticated flag: expected bool", code="invalid_input")
        if type(self.account_expired) is not bool:
            raise HandoffError("Invalid account_expired flag: expected bool", code="invalid_input")


class AuthVerifier(Protocol):
    """Protocol for verifying re-authentication of an agent/account session."""

    def verify(self, session: AgentSession, *, expected_project_id: str) -> bool:
        """Return ``True`` only when ``session`` passes re-authentication."""


class DefaultAuthVerifier:
    """Fail-closed default verifier checking session flags, project, and version."""

    def verify(self, session: AgentSession, *, expected_project_id: str) -> bool:
        return (
            session.authenticated is True
            and session.account_expired is False
            and session.project_id == expected_project_id
            and type(session.permission_version) is int
            and session.permission_version >= 1
        )


@dataclass(frozen=True)
class CommandOutcome:
    """Result of executing or idempotently replaying a fenced command."""

    project_id: str
    run_id: str
    idempotency_key: str
    command_name: str
    fencing_token: int
    original_fencing_token: int
    cost_units: CostUnits
    total_cost_units: CostUnits
    replayed: bool
    executed_by_agent_id: str
    executed_by_account_id: str
    permission_version: int
    checkpoint_ref: str | None
    result_ref: str | None
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "run_id": self.run_id,
            "idempotency_key": self.idempotency_key,
            "command_name": self.command_name,
            "fencing_token": self.fencing_token,
            "original_fencing_token": self.original_fencing_token,
            "cost_units": self.cost_units,
            "total_cost_units": self.total_cost_units,
            "replayed": self.replayed,
            "executed_by_agent_id": self.executed_by_agent_id,
            "executed_by_account_id": self.executed_by_account_id,
            "permission_version": self.permission_version,
            "checkpoint_ref": self.checkpoint_ref,
            "result_ref": self.result_ref,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class HandoffEvent:
    """Immutable audit record for a run lifecycle transition."""

    event_type: str
    from_state: HandoffState | None
    to_state: HandoffState
    fencing_token: int
    from_agent_id: str | None
    to_agent_id: str
    from_account_id: str | None
    to_account_id: str
    permission_version: int
    reason: str | None
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "from_state": self.from_state.value if self.from_state is not None else None,
            "to_state": self.to_state.value,
            "fencing_token": self.fencing_token,
            "from_agent_id": self.from_agent_id,
            "to_agent_id": self.to_agent_id,
            "from_account_id": self.from_account_id,
            "to_account_id": self.to_account_id,
            "permission_version": self.permission_version,
            "reason": self.reason,
            "recorded_at": self.recorded_at,
        }


@dataclass(frozen=True)
class HandoffSnapshot:
    """Reference-only handoff/status snapshot with explicit truncation metadata."""

    project_id: str
    run_id: str
    state: HandoffState
    fencing_token: int
    active_agent_id: str
    active_account_id: str
    permission_version: int
    checkpoint_ref: str | None
    total_cost_units: CostUnits
    command_count: int
    commands: tuple[dict[str, Any], ...]
    history: tuple[dict[str, Any], ...]
    truncated: bool
    truncation_reason: str | None
    skipped_items: int
    memory_refs: dict[str, Any]
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "run_id": self.run_id,
            "state": self.state.value,
            "fencing_token": self.fencing_token,
            "active_agent_id": self.active_agent_id,
            "active_account_id": self.active_account_id,
            "permission_version": self.permission_version,
            "checkpoint_ref": self.checkpoint_ref,
            "total_cost_units": self.total_cost_units,
            "command_count": self.command_count,
            "commands": list(self.commands),
            "history": list(self.history),
            "truncated": self.truncated,
            "truncation_reason": self.truncation_reason,
            "skipped_items": self.skipped_items,
            "memory_refs": dict(self.memory_refs),
            "updated_at": self.updated_at,
        }


def _ledger_paths(workspace: Path) -> tuple[Path, Path]:
    return workspace / LEDGER_RELATIVE_PATH, workspace / LEDGER_LOCK_RELATIVE_PATH


def _ensure_safe_security_dir(workspace: Path) -> tuple[Path, Path]:
    reject_link_ancestors(workspace)
    ledger_path, lock_path = _ledger_paths(workspace)
    sec_dir = ledger_path.parent
    if sec_dir.exists() or sec_dir.is_symlink():
        meta = sec_dir.lstat()
        if is_link_metadata(meta) or not sec_dir.is_dir():
            raise HandoffError("Security ledger directory is not a regular directory.", code="unsafe_path")
        reject_link_ancestors(sec_dir)
    else:
        sec_dir.mkdir(parents=True, exist_ok=True)
        reject_link_ancestors(sec_dir)
    if ledger_path.exists() or ledger_path.is_symlink():
        meta = ledger_path.lstat()
        if is_link_metadata(meta) or not ledger_path.is_file():
            raise HandoffError("Handoff ledger path is not a regular file.", code="unsafe_path")
    if lock_path.exists() or lock_path.is_symlink():
        meta = lock_path.lstat()
        if is_link_metadata(meta) or not lock_path.is_file():
            raise HandoffError("Handoff lock path is not a regular file.", code="unsafe_path")
    return ledger_path, lock_path


def _empty_ledger(project_id: str) -> dict[str, Any]:
    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "project_id": project_id,
        "runs": {},
    }


def _read_ledger_unlocked(ledger_path: Path, expected_project_id: str) -> dict[str, Any]:
    if not ledger_path.exists() and not ledger_path.is_symlink():
        return _empty_ledger(expected_project_id)
    reject_link_ancestors(ledger_path)
    try:
        with open_artifact_file(ledger_path) as stream:
            raw = json.load(stream)
    except (OSError, ValueError, TypeError) as exc:
        raise HandoffError(f"Handoff ledger could not be loaded: {exc}", code="corrupt_ledger") from None
    if not isinstance(raw, dict) or raw.get("schema_version") != LEDGER_SCHEMA_VERSION:
        raise HandoffError("Handoff ledger schema is invalid.", code="corrupt_ledger")
    ledger_pid = raw.get("project_id")
    if ledger_pid != expected_project_id:
        raise ProjectGateError(
            "project_mismatch",
            "Handoff ledger project_id does not match the verified workspace project.",
            expected_project_id=expected_project_id,
            actual_project_id=ledger_pid if isinstance(ledger_pid, str) else None,
        )
    runs = raw.get("runs")
    if not isinstance(runs, dict):
        raise HandoffError("Handoff ledger runs index is malformed.", code="corrupt_ledger")
    return raw


def _write_ledger_unlocked(ledger_path: Path, ledger: dict[str, Any]) -> None:
    reject_link_ancestors(ledger_path.parent)
    if ledger_path.exists() or ledger_path.is_symlink():
        meta = ledger_path.lstat()
        if is_link_metadata(meta) or not ledger_path.is_file():
            raise HandoffError("Handoff ledger path is not a regular file.", code="unsafe_path")
    serialized = json.dumps(
        ledger,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    atomic_write_text(ledger_path, serialized)


def _get_run_record(ledger: dict[str, Any], project_id: str, run_id: str) -> dict[str, Any]:
    runs = ledger["runs"]
    record = runs.get(run_id)
    if not isinstance(record, dict):
        raise RunNotFoundError(
            f"Run {run_id!r} was not found in project ledger.",
            project_id=project_id,
            run_id=run_id,
        )
    if record.get("project_id") != project_id:
        raise ProjectGateError(
            "project_mismatch",
            "Run record project_id does not match the verified workspace project.",
            expected_project_id=project_id,
            actual_project_id=record.get("project_id") if isinstance(record.get("project_id"), str) else None,
        )
    return record


def _safe_memory_projection(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean reference-only subset of ``project_memory`` output."""
    reviews_out: list[dict[str, str]] = []
    for item in raw.get("reviews", ()):
        if isinstance(item, Mapping):
            case_id = item.get("case_id")
            decision = item.get("decision")
            if isinstance(case_id, str) and isinstance(decision, str):
                reviews_out.append({"case_id": case_id, "decision": decision})
    runs_out: list[dict[str, Any]] = []
    for item in raw.get("runs", ()):
        if isinstance(item, Mapping):
            rid = item.get("run_id")
            status = item.get("status")
            evals = [e for e in item.get("evaluations", ()) if isinstance(e, str)]
            if isinstance(rid, str) and isinstance(status, str):
                runs_out.append(
                    {
                        "run_id": rid,
                        "status": status,
                        "evaluations": evals,
                        "more_evaluations": bool(item.get("more_evaluations", False)),
                    }
                )
    return {
        "project_id": raw.get("project_id"),
        "reviews": reviews_out,
        "runs": runs_out,
        "skipped_runs": int(raw.get("skipped_runs", 0) or 0),
        "truncated": bool(raw.get("truncated", False)),
    }


class AgentHandoffManager:
    """Fenced handoff coordinator backed by an atomic workspace ledger."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        auth_verifier: AuthVerifier | None = None,
        default_memory_limit: int = 20,
        max_items: int = 50,
    ) -> None:
        self.workspace = Path(workspace)
        self.auth_verifier: AuthVerifier = auth_verifier if auth_verifier is not None else DefaultAuthVerifier()
        self.default_memory_limit = _validate_limit(
            default_memory_limit,
            "default_memory_limit",
            maximum=_MAX_MEMORY_LIMIT,
        )
        self.max_items = _validate_limit(max_items, "max_items", maximum=_MAX_ITEMS_LIMIT)

    def _verify_project(self, expected_project_id: str) -> Path:
        verify_project_target(
            self.workspace,
            expected_project_id=expected_project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        return self.workspace.resolve(strict=True)

    def _verify_session_project(self, session: AgentSession, expected_project_id: str) -> None:
        if session.project_id != expected_project_id:
            raise ProjectGateError(
                "project_mismatch",
                "Session project_id does not match the authorized workspace project.",
                expected_project_id=expected_project_id,
                actual_project_id=session.project_id,
            )

    def _verify_auth(
        self,
        session: AgentSession,
        *,
        expected_project_id: str,
        run_id: str,
        fencing_token: int | None = None,
    ) -> None:
        if session.account_expired:
            raise AuthExpiredError(
                "Cloud account is expired; fresh re-authentication is required.",
                project_id=expected_project_id,
                run_id=run_id,
                fencing_token=fencing_token,
                permission_version=session.permission_version,
            )
        if not session.authenticated:
            raise HandoffAuthError(
                "Session is not authenticated.",
                project_id=expected_project_id,
                run_id=run_id,
                fencing_token=fencing_token,
                permission_version=session.permission_version,
            )
        try:
            ok = bool(self.auth_verifier.verify(session, expected_project_id=expected_project_id))
        except (HandoffError, ValueError, RuntimeError, OSError, LookupError, TimeoutError) as exc:
            raise HandoffAuthError(
                f"Authentication verifier rejected session: {exc}",
                project_id=expected_project_id,
                run_id=run_id,
                fencing_token=fencing_token,
                permission_version=session.permission_version,
            ) from None
        if not ok:
            raise HandoffAuthError(
                "Re-authentication failed for target agent session.",
                project_id=expected_project_id,
                run_id=run_id,
                fencing_token=fencing_token,
                permission_version=session.permission_version,
            )

    def _assert_active_owner(
        self,
        record: dict[str, Any],
        session: AgentSession,
        fencing_token: int,
    ) -> None:
        project_id = record["project_id"]
        run_id = record["run_id"]
        active_token = record["fencing_token"]
        active_agent = record["active_agent_id"]
        active_account = record["active_account_id"]
        current_perm = record["permission_version"]
        revoked_agents = set(record.get("revoked_agent_ids", ()))

        if fencing_token != active_token:
            raise StaleFencingTokenError(
                f"Stale or invalid fencing token {fencing_token}; current token is {active_token}.",
                project_id=project_id,
                run_id=run_id,
                fencing_token=fencing_token,
                permission_version=session.permission_version,
            )
        if session.agent_id != active_agent or session.account_id != active_account:
            raise StaleFencingTokenError(
                "Session does not own the active fencing lease for this run.",
                project_id=project_id,
                run_id=run_id,
                fencing_token=fencing_token,
                permission_version=session.permission_version,
            )
        if session.agent_id in revoked_agents:
            raise StaleFencingTokenError(
                "Agent session has been revoked by a newer handoff.",
                project_id=project_id,
                run_id=run_id,
                fencing_token=fencing_token,
                permission_version=session.permission_version,
            )
        if session.permission_version < current_perm:
            raise StaleFencingTokenError(
                f"Stale permission_version {session.permission_version}; minimum is {current_perm}.",
                project_id=project_id,
                run_id=run_id,
                fencing_token=fencing_token,
                permission_version=session.permission_version,
            )

    def _append_event(
        self,
        record: dict[str, Any],
        *,
        event_type: str,
        from_state: HandoffState | None,
        to_state: HandoffState,
        fencing_token: int,
        from_agent_id: str | None,
        to_agent_id: str,
        from_account_id: str | None,
        to_account_id: str,
        permission_version: int,
        reason: str | None,
    ) -> str:
        ts = _utc_now_iso()
        event = HandoffEvent(
            event_type=event_type,
            from_state=from_state,
            to_state=to_state,
            fencing_token=fencing_token,
            from_agent_id=from_agent_id,
            to_agent_id=to_agent_id,
            from_account_id=from_account_id,
            to_account_id=to_account_id,
            permission_version=permission_version,
            reason=_sanitize_text_ref(reason, label="reason"),
            recorded_at=ts,
        )
        record.setdefault("history", []).append(event.to_dict())
        record["state"] = to_state.value
        record["updated_at"] = ts
        return ts

    def _build_snapshot(
        self,
        root: Path,
        record: dict[str, Any],
        *,
        query: str = "",
        memory_limit: int | None = None,
        max_items: int | None = None,
    ) -> HandoffSnapshot:
        mem_limit = self.default_memory_limit if memory_limit is None else _validate_limit(
            memory_limit,
            "memory_limit",
            maximum=_MAX_MEMORY_LIMIT,
        )
        item_limit = self.max_items if max_items is None else _validate_limit(
            max_items,
            "max_items",
            maximum=_MAX_ITEMS_LIMIT,
        )
        raw_memory = project_memory(root, record["project_id"], query=query, limit=mem_limit)
        memory_refs = _safe_memory_projection(raw_memory)

        all_commands = list(record.get("commands", {}).values())
        all_commands.sort(key=lambda item: (item.get("recorded_at", ""), item.get("idempotency_key", "")))
        all_history = list(record.get("history", []))

        reasons: list[str] = []
        skipped_items = int(memory_refs.get("skipped_runs", 0))

        if len(all_commands) > item_limit:
            skipped_items += len(all_commands) - item_limit
            commands_slice = all_commands[-item_limit:]
            reasons.append("commands_limit_exceeded")
        else:
            commands_slice = all_commands

        if len(all_history) > item_limit:
            skipped_items += len(all_history) - item_limit
            history_slice = all_history[-item_limit:]
            reasons.append("history_limit_exceeded")
        else:
            history_slice = all_history

        if memory_refs["truncated"]:
            reasons.append("project_memory_truncated")

        truncated = bool(reasons)
        truncation_reason = ",".join(reasons) if reasons else None

        return HandoffSnapshot(
            project_id=record["project_id"],
            run_id=record["run_id"],
            state=HandoffState(record["state"]),
            fencing_token=record["fencing_token"],
            active_agent_id=record["active_agent_id"],
            active_account_id=record["active_account_id"],
            permission_version=record["permission_version"],
            checkpoint_ref=record.get("checkpoint_ref"),
            total_cost_units=_format_cost(Decimal(str(record.get("total_cost_units", "0")))),
            command_count=len(all_commands),
            commands=tuple(dict(item) for item in commands_slice),
            history=tuple(dict(item) for item in history_slice),
            truncated=truncated,
            truncation_reason=truncation_reason,
            skipped_items=skipped_items,
            memory_refs=memory_refs,
            updated_at=record["updated_at"],
        )

    def start_run(
        self,
        *,
        run_id: str,
        session: AgentSession,
        checkpoint_ref: str | None = None,
        memory_limit: int | None = None,
        max_items: int | None = None,
    ) -> HandoffSnapshot:
        """Register a new fenced run owned by ``session`` with fencing token ``1``."""
        clean_run_id = _validate_identifier(run_id, "run_id")
        clean_ckpt = _sanitize_text_ref(checkpoint_ref, label="checkpoint_ref")
        root = self._verify_project(session.project_id)
        if session.capability_scope == "read_only":
            raise ReadOnlySessionError(
                "Read-only session cannot start a mutating run.",
                project_id=session.project_id,
                run_id=clean_run_id,
                permission_version=session.permission_version,
            )
        self._verify_auth(session, expected_project_id=session.project_id, run_id=clean_run_id)

        ledger_path, lock_path = _ensure_safe_security_dir(root)
        with LocalFileLock(lock_path, timeout=10):
            ledger = _read_ledger_unlocked(ledger_path, session.project_id)
            if clean_run_id in ledger["runs"]:
                raise RunAlreadyExistsError(
                    f"Run {clean_run_id!r} already exists in project ledger.",
                    project_id=session.project_id,
                    run_id=clean_run_id,
                )
            ts = _utc_now_iso()
            record: dict[str, Any] = {
                "project_id": session.project_id,
                "run_id": clean_run_id,
                "state": HandoffState.ACTIVE.value,
                "fencing_token": 1,
                "active_agent_id": session.agent_id,
                "active_account_id": session.account_id,
                "permission_version": session.permission_version,
                "revoked_agent_ids": [],
                "checkpoint_ref": clean_ckpt,
                "total_cost_units": "0",
                "commands": {},
                "history": [],
                "created_at": ts,
                "updated_at": ts,
            }
            self._append_event(
                record,
                event_type="run_started",
                from_state=None,
                to_state=HandoffState.ACTIVE,
                fencing_token=1,
                from_agent_id=None,
                to_agent_id=session.agent_id,
                from_account_id=None,
                to_account_id=session.account_id,
                permission_version=session.permission_version,
                reason="initial_lease",
            )
            ledger["runs"][clean_run_id] = record
            _write_ledger_unlocked(ledger_path, ledger)
            return self._build_snapshot(root, record, memory_limit=memory_limit, max_items=max_items)

    def dispatch_command(
        self,
        *,
        run_id: str,
        session: AgentSession,
        idempotency_key: str,
        command_name: str,
        fencing_token: int,
        cost_units: CostUnits = 0,
        checkpoint_ref: str | None = None,
        executor: Callable[[], Any] | None = None,
    ) -> CommandOutcome:
        """Execute or idempotently replay a fenced command with zero double-charging."""
        clean_run_id = _validate_identifier(run_id, "run_id")
        clean_key = _validate_identifier(idempotency_key, "idempotency_key", pattern=_SAFE_KEY_RE)
        clean_cmd = _validate_identifier(command_name, "command_name", pattern=_SAFE_KEY_RE)
        clean_token = _validate_positive_int(fencing_token, "fencing_token")
        cost_dec = _validate_cost_units(cost_units)
        clean_ckpt = _sanitize_text_ref(checkpoint_ref, label="checkpoint_ref")

        root = self._verify_project(session.project_id)
        ledger_path, lock_path = _ensure_safe_security_dir(root)
        with LocalFileLock(lock_path, timeout=10):
            ledger = _read_ledger_unlocked(ledger_path, session.project_id)
            record = _get_run_record(ledger, session.project_id, clean_run_id)
            current_state = HandoffState(record["state"])

            if current_state is HandoffState.CANCELLED:
                raise InvalidHandoffStateError(
                    "Cannot dispatch commands to a cancelled run.",
                    project_id=session.project_id,
                    run_id=clean_run_id,
                    fencing_token=clean_token,
                )

            # Check fencing ownership before any state mutation (including auth-expired pause).
            self._assert_active_owner(record, session, clean_token)

            if session.capability_scope == "read_only":
                raise ReadOnlySessionError(
                    "Read-only session cannot dispatch mutating commands.",
                    project_id=session.project_id,
                    run_id=clean_run_id,
                    fencing_token=clean_token,
                    permission_version=session.permission_version,
                )

            if session.account_expired:
                if current_state is not HandoffState.PAUSED_AUTH_EXPIRED:
                    _assert_transition(
                        current_state,
                        HandoffState.PAUSED_AUTH_EXPIRED,
                        run_id=clean_run_id,
                        project_id=session.project_id,
                    )
                    if clean_ckpt is not None:
                        record["checkpoint_ref"] = clean_ckpt
                    self._append_event(
                        record,
                        event_type="auth_expired",
                        from_state=current_state,
                        to_state=HandoffState.PAUSED_AUTH_EXPIRED,
                        fencing_token=record["fencing_token"],
                        from_agent_id=record["active_agent_id"],
                        to_agent_id=record["active_agent_id"],
                        from_account_id=record["active_account_id"],
                        to_account_id=record["active_account_id"],
                        permission_version=record["permission_version"],
                        reason="account_expired",
                    )
                    _write_ledger_unlocked(ledger_path, ledger)
                raise AuthExpiredError(
                    "Cloud account expired; run transitioned to paused_auth_expired until re-auth.",
                    project_id=session.project_id,
                    run_id=clean_run_id,
                    fencing_token=record["fencing_token"],
                    permission_version=record["permission_version"],
                )

            if current_state is HandoffState.PAUSED_AUTH_EXPIRED:
                raise AuthExpiredError(
                    "Run is paused pending fresh re-authentication.",
                    project_id=session.project_id,
                    run_id=clean_run_id,
                    fencing_token=record["fencing_token"],
                    permission_version=record["permission_version"],
                )

            if current_state not in _DISPATCHABLE_STATES:
                raise InvalidHandoffStateError(
                    f"Cannot dispatch command while run is in state {current_state.value}.",
                    project_id=session.project_id,
                    run_id=clean_run_id,
                    fencing_token=clean_token,
                )

            self._verify_auth(
                session,
                expected_project_id=session.project_id,
                run_id=clean_run_id,
                fencing_token=clean_token,
            )

            commands: dict[str, dict[str, Any]] = record.setdefault("commands", {})
            existing = commands.get(clean_key)
            if existing is not None:
                if existing.get("command_name") != clean_cmd:
                    raise IdempotencyConflictError(
                        f"Idempotency key {clean_key!r} already committed for a different command.",
                        project_id=session.project_id,
                        run_id=clean_run_id,
                        fencing_token=clean_token,
                        permission_version=session.permission_version,
                    )
                return CommandOutcome(
                    project_id=session.project_id,
                    run_id=clean_run_id,
                    idempotency_key=clean_key,
                    command_name=existing["command_name"],
                    fencing_token=clean_token,
                    original_fencing_token=existing["original_fencing_token"],
                    cost_units=_format_cost(Decimal(str(existing["cost_units"]))),
                    total_cost_units=_format_cost(Decimal(str(record["total_cost_units"]))),
                    replayed=True,
                    executed_by_agent_id=existing["executed_by_agent_id"],
                    executed_by_account_id=existing["executed_by_account_id"],
                    permission_version=existing["permission_version"],
                    checkpoint_ref=existing.get("checkpoint_ref"),
                    result_ref=existing.get("result_ref"),
                    recorded_at=existing["recorded_at"],
                )

            raw_result = executor() if executor is not None else None
            result_ref = _sanitize_result_ref(raw_result)
            new_total = Decimal(str(record.get("total_cost_units", "0"))) + cost_dec
            ts = _utc_now_iso()
            stored_ckpt = clean_ckpt if clean_ckpt is not None else record.get("checkpoint_ref")

            entry = {
                "idempotency_key": clean_key,
                "command_name": clean_cmd,
                "original_fencing_token": clean_token,
                "cost_units": str(cost_dec),
                "executed_by_agent_id": session.agent_id,
                "executed_by_account_id": session.account_id,
                "permission_version": session.permission_version,
                "checkpoint_ref": stored_ckpt,
                "result_ref": result_ref,
                "recorded_at": ts,
            }
            commands[clean_key] = entry
            record["total_cost_units"] = str(new_total)
            record["permission_version"] = max(record["permission_version"], session.permission_version)
            if clean_ckpt is not None:
                record["checkpoint_ref"] = clean_ckpt
            record["updated_at"] = ts
            _write_ledger_unlocked(ledger_path, ledger)

            return CommandOutcome(
                project_id=session.project_id,
                run_id=clean_run_id,
                idempotency_key=clean_key,
                command_name=clean_cmd,
                fencing_token=clean_token,
                original_fencing_token=clean_token,
                cost_units=_format_cost(cost_dec),
                total_cost_units=_format_cost(new_total),
                replayed=False,
                executed_by_agent_id=session.agent_id,
                executed_by_account_id=session.account_id,
                permission_version=session.permission_version,
                checkpoint_ref=stored_ckpt,
                result_ref=result_ref,
                recorded_at=ts,
            )

    def handoff_run(
        self,
        *,
        run_id: str,
        to_session: AgentSession,
        expected_project_id: str,
        reason: str = "agent_handoff",
        checkpoint_ref: str | None = None,
        expected_fencing_token: int | None = None,
        memory_limit: int | None = None,
        max_items: int | None = None,
    ) -> HandoffSnapshot:
        """Atomically transfer a run to ``to_session`` only after re-authentication."""
        clean_run_id = _validate_identifier(run_id, "run_id")
        clean_project_id = _validate_identifier(expected_project_id, "expected_project_id")
        clean_ckpt = _sanitize_text_ref(checkpoint_ref, label="checkpoint_ref")
        if expected_fencing_token is not None:
            _validate_positive_int(expected_fencing_token, "expected_fencing_token")

        root = self._verify_project(clean_project_id)
        self._verify_session_project(to_session, clean_project_id)

        ledger_path, lock_path = _ensure_safe_security_dir(root)
        with LocalFileLock(lock_path, timeout=10):
            ledger = _read_ledger_unlocked(ledger_path, clean_project_id)
            record = _get_run_record(ledger, clean_project_id, clean_run_id)
            current_state = HandoffState(record["state"])
            current_token = record["fencing_token"]
            current_perm = record["permission_version"]

            if expected_fencing_token is not None and expected_fencing_token != current_token:
                raise StaleFencingTokenError(
                    f"Expected fencing token {expected_fencing_token} does not match current {current_token}.",
                    project_id=clean_project_id,
                    run_id=clean_run_id,
                    fencing_token=expected_fencing_token,
                    permission_version=to_session.permission_version,
                )

            _assert_transition(
                current_state,
                HandoffState.HANDING_OFF,
                run_id=clean_run_id,
                project_id=clean_project_id,
            )

            if to_session.permission_version < current_perm:
                raise StaleFencingTokenError(
                    f"Target permission_version {to_session.permission_version} is older than {current_perm}.",
                    project_id=clean_project_id,
                    run_id=clean_run_id,
                    fencing_token=current_token,
                    permission_version=to_session.permission_version,
                )

            # Fail closed before any ledger mutation if target re-authentication fails.
            self._verify_auth(
                to_session,
                expected_project_id=clean_project_id,
                run_id=clean_run_id,
                fencing_token=current_token,
            )

            prev_agent = record["active_agent_id"]
            prev_account = record["active_account_id"]
            next_token = current_token + 1
            next_perm = max(current_perm, to_session.permission_version)

            self._append_event(
                record,
                event_type="handoff_initiated",
                from_state=current_state,
                to_state=HandoffState.HANDING_OFF,
                fencing_token=current_token,
                from_agent_id=prev_agent,
                to_agent_id=to_session.agent_id,
                from_account_id=prev_account,
                to_account_id=to_session.account_id,
                permission_version=next_perm,
                reason=reason,
            )

            revoked = set(record.get("revoked_agent_ids", ()))
            if prev_agent != to_session.agent_id:
                revoked.add(prev_agent)
            revoked.discard(to_session.agent_id)

            record["fencing_token"] = next_token
            record["active_agent_id"] = to_session.agent_id
            record["active_account_id"] = to_session.account_id
            record["permission_version"] = next_perm
            record["revoked_agent_ids"] = sorted(revoked)
            if clean_ckpt is not None:
                record["checkpoint_ref"] = clean_ckpt

            self._append_event(
                record,
                event_type="handoff_completed",
                from_state=HandoffState.HANDING_OFF,
                to_state=HandoffState.TRANSFERRED,
                fencing_token=next_token,
                from_agent_id=prev_agent,
                to_agent_id=to_session.agent_id,
                from_account_id=prev_account,
                to_account_id=to_session.account_id,
                permission_version=next_perm,
                reason=reason,
            )

            _write_ledger_unlocked(ledger_path, ledger)
            return self._build_snapshot(root, record, memory_limit=memory_limit, max_items=max_items)

    def pause_for_auth_expired(
        self,
        *,
        run_id: str,
        session: AgentSession,
        fencing_token: int,
        reason: str = "account_expired",
        checkpoint_ref: str | None = None,
        memory_limit: int | None = None,
        max_items: int | None = None,
    ) -> HandoffSnapshot:
        """Explicitly pause an active run due to cloud account expiration."""
        clean_run_id = _validate_identifier(run_id, "run_id")
        clean_token = _validate_positive_int(fencing_token, "fencing_token")
        clean_ckpt = _sanitize_text_ref(checkpoint_ref, label="checkpoint_ref")

        root = self._verify_project(session.project_id)
        ledger_path, lock_path = _ensure_safe_security_dir(root)
        with LocalFileLock(lock_path, timeout=10):
            ledger = _read_ledger_unlocked(ledger_path, session.project_id)
            record = _get_run_record(ledger, session.project_id, clean_run_id)
            self._assert_active_owner(record, session, clean_token)
            if session.capability_scope == "read_only":
                raise ReadOnlySessionError(
                    "Read-only session cannot mutate run state.",
                    project_id=session.project_id,
                    run_id=clean_run_id,
                    fencing_token=clean_token,
                    permission_version=session.permission_version,
                )
            current_state = HandoffState(record["state"])
            _assert_transition(
                current_state,
                HandoffState.PAUSED_AUTH_EXPIRED,
                run_id=clean_run_id,
                project_id=session.project_id,
            )
            if clean_ckpt is not None:
                record["checkpoint_ref"] = clean_ckpt
            self._append_event(
                record,
                event_type="auth_expired",
                from_state=current_state,
                to_state=HandoffState.PAUSED_AUTH_EXPIRED,
                fencing_token=record["fencing_token"],
                from_agent_id=record["active_agent_id"],
                to_agent_id=record["active_agent_id"],
                from_account_id=record["active_account_id"],
                to_account_id=record["active_account_id"],
                permission_version=record["permission_version"],
                reason=reason,
            )
            _write_ledger_unlocked(ledger_path, ledger)
            return self._build_snapshot(root, record, memory_limit=memory_limit, max_items=max_items)

    def cancel_run(
        self,
        *,
        run_id: str,
        session: AgentSession,
        fencing_token: int,
        reason: str = "cancelled",
        memory_limit: int | None = None,
        max_items: int | None = None,
    ) -> HandoffSnapshot:
        """Cancel a run and invalidate further dispatches or handoffs."""
        clean_run_id = _validate_identifier(run_id, "run_id")
        clean_token = _validate_positive_int(fencing_token, "fencing_token")

        root = self._verify_project(session.project_id)
        ledger_path, lock_path = _ensure_safe_security_dir(root)
        with LocalFileLock(lock_path, timeout=10):
            ledger = _read_ledger_unlocked(ledger_path, session.project_id)
            record = _get_run_record(ledger, session.project_id, clean_run_id)
            self._assert_active_owner(record, session, clean_token)
            if session.capability_scope == "read_only":
                raise ReadOnlySessionError(
                    "Read-only session cannot cancel a run.",
                    project_id=session.project_id,
                    run_id=clean_run_id,
                    fencing_token=clean_token,
                    permission_version=session.permission_version,
                )
            self._verify_auth(
                session,
                expected_project_id=session.project_id,
                run_id=clean_run_id,
                fencing_token=clean_token,
            )
            current_state = HandoffState(record["state"])
            _assert_transition(
                current_state,
                HandoffState.CANCELLED,
                run_id=clean_run_id,
                project_id=session.project_id,
            )
            next_token = record["fencing_token"] + 1
            record["fencing_token"] = next_token
            revoked = set(record.get("revoked_agent_ids", ()))
            revoked.add(session.agent_id)
            record["revoked_agent_ids"] = sorted(revoked)
            self._append_event(
                record,
                event_type="run_cancelled",
                from_state=current_state,
                to_state=HandoffState.CANCELLED,
                fencing_token=next_token,
                from_agent_id=session.agent_id,
                to_agent_id=session.agent_id,
                from_account_id=session.account_id,
                to_account_id=session.account_id,
                permission_version=record["permission_version"],
                reason=reason,
            )
            _write_ledger_unlocked(ledger_path, ledger)
            return self._build_snapshot(root, record, memory_limit=memory_limit, max_items=max_items)

    def get_snapshot(
        self,
        *,
        run_id: str,
        session: AgentSession,
        query: str = "",
        memory_limit: int | None = None,
        max_items: int | None = None,
    ) -> HandoffSnapshot:
        """Read-only snapshot allowed for both ``read_only`` and ``read_write`` sessions."""
        clean_run_id = _validate_identifier(run_id, "run_id")
        root = self._verify_project(session.project_id)
        self._verify_auth(session, expected_project_id=session.project_id, run_id=clean_run_id)
        ledger_path, lock_path = _ensure_safe_security_dir(root)
        with LocalFileLock(lock_path, timeout=10):
            ledger = _read_ledger_unlocked(ledger_path, session.project_id)
            record = _get_run_record(ledger, session.project_id, clean_run_id)
            return self._build_snapshot(
                root,
                record,
                query=query,
                memory_limit=memory_limit,
                max_items=max_items,
            )

    def get_handoff_summary(
        self,
        *,
        run_id: str,
        session: AgentSession,
        query: str = "",
        memory_limit: int | None = None,
        max_items: int | None = None,
    ) -> HandoffSnapshot:
        """Return a reference-only handoff summary suitable for read-only inspection."""
        return self.get_snapshot(
            run_id=run_id,
            session=session,
            query=query,
            memory_limit=memory_limit,
            max_items=max_items,
        )


def start_run(
    workspace: str | Path,
    *,
    run_id: str,
    session: AgentSession,
    checkpoint_ref: str | None = None,
    auth_verifier: AuthVerifier | None = None,
    memory_limit: int = 20,
    max_items: int = 50,
) -> HandoffSnapshot:
    return AgentHandoffManager(
        workspace,
        auth_verifier=auth_verifier,
        default_memory_limit=memory_limit,
        max_items=max_items,
    ).start_run(run_id=run_id, session=session, checkpoint_ref=checkpoint_ref)


def dispatch_command(
    workspace: str | Path,
    *,
    run_id: str,
    session: AgentSession,
    idempotency_key: str,
    command_name: str,
    fencing_token: int,
    cost_units: CostUnits = 0,
    checkpoint_ref: str | None = None,
    executor: Callable[[], Any] | None = None,
    auth_verifier: AuthVerifier | None = None,
) -> CommandOutcome:
    return AgentHandoffManager(workspace, auth_verifier=auth_verifier).dispatch_command(
        run_id=run_id,
        session=session,
        idempotency_key=idempotency_key,
        command_name=command_name,
        fencing_token=fencing_token,
        cost_units=cost_units,
        checkpoint_ref=checkpoint_ref,
        executor=executor,
    )


def handoff_run(
    workspace: str | Path,
    *,
    run_id: str,
    to_session: AgentSession,
    expected_project_id: str,
    reason: str = "agent_handoff",
    checkpoint_ref: str | None = None,
    expected_fencing_token: int | None = None,
    auth_verifier: AuthVerifier | None = None,
    memory_limit: int = 20,
    max_items: int = 50,
) -> HandoffSnapshot:
    return AgentHandoffManager(
        workspace,
        auth_verifier=auth_verifier,
        default_memory_limit=memory_limit,
        max_items=max_items,
    ).handoff_run(
        run_id=run_id,
        to_session=to_session,
        expected_project_id=expected_project_id,
        reason=reason,
        checkpoint_ref=checkpoint_ref,
        expected_fencing_token=expected_fencing_token,
    )


def get_handoff_summary(
    workspace: str | Path,
    *,
    run_id: str,
    session: AgentSession,
    query: str = "",
    auth_verifier: AuthVerifier | None = None,
    memory_limit: int = 20,
    max_items: int = 50,
) -> HandoffSnapshot:
    return AgentHandoffManager(
        workspace,
        auth_verifier=auth_verifier,
        default_memory_limit=memory_limit,
        max_items=max_items,
    ).get_handoff_summary(
        run_id=run_id,
        session=session,
        query=query,
    )
