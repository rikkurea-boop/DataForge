"""Opt-in idle research scheduler with fail-closed GPU yield (DF-137).

Guarantees:
- Default OFF (fail-closed): fresh install, legacy/missing-field config migration,
  corrupted config recovery, and restart with ``enabled=False`` create zero
  background jobs (``jobs_created == 0``).
- Enabling requires explicit human opt-in (``actor_kind == "human"``,
  ``require_confirm=True``, non-empty ``approver_id``).
- Pre-flight eligibility fails closed on any missing, stale, or non-finite telemetry
  field, non-preemptible jobs, low battery, battery power when AC is required,
  active user, or busy GPU.
- Manual user jobs are never blocked, delayed, or modified by scheduler state.
- Active preemptible jobs yield cooperatively on user return, mid-session disable,
  low battery, battery power, missing/stale telemetry, busy GPU, or wall-time
  exceedance, with measured ``yield_latency_ms`` via ``time.perf_counter()``.
- A preemption failure or timeout sets ``yield_timed_out=True`` and blocks further
  idle scheduling until an explicit human reset.
- Project-scoped persistence at ``<workspace>/studio/idle_research/<project_id>.json``
  guarded by ``verify_project_target``, ``reject_link_ancestors``,
  ``open_artifact_file``, ``LocalFileLock``, and ``atomic_write_text``.

Pure stdlib plus existing DataForge security/state primitives; zero new dependencies.
"""

from __future__ import annotations

import copy
import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import (
    is_link_metadata,
    open_artifact_file,
    reject_link_ancestors,
)
from dataforge_workbench.security.project_gate import (
    ProjectGateError,
    verify_project_target,
)
from dataforge_workbench.state import LocalFileLock

from .models import atomic_write_text, utc_now_iso

IDLE_RESEARCH_SCHEMA_VERSION = "dataforge.studio.idle_research.v1"
IDLE_RESEARCH_CONFIG_VERSION = 1
IDLE_RESEARCH_DIR_PARTS: tuple[str, ...] = ("studio", "idle_research")
DEFAULT_ALLOWED_JOB_KINDS: tuple[str, ...] = (
    "adapter_eval",
    "eval_sweep",
    "prompt_ablation",
)

_LOCK_TIMEOUT_SECONDS = 10.0
_MAX_FUTURE_SKEW_SECONDS = 5.0
_MAX_ERROR_CHARS = 1024
_MAX_METADATA_JSON_CHARS = 65536
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_KIND_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")

_NON_HUMAN_ACTOR_KINDS: frozenset[str] = frozenset({
    "agent",
    "auto",
    "bot",
    "llm",
    "mcp",
    "retry_loop",
    "scheduler",
    "subagent",
    "system",
    "tool",
})


class SchedulerState(StrEnum):
    """Explicit lifecycle states for the opt-in idle research scheduler."""

    DISABLED = "DISABLED"
    IDLE_WAITING = "IDLE_WAITING"
    RUNNING_PREEMPTIBLE = "RUNNING_PREEMPTIBLE"
    YIELDING = "YIELDING"
    PAUSED_YIELDED = "PAUSED_YIELDED"
    STOPPED_BY_USER = "STOPPED_BY_USER"


class YieldReason(StrEnum):
    """Fail-closed eligibility rejection and preemption reasons."""

    USER_ACTIVE = "USER_ACTIVE"
    USER_RETURNED = "USER_RETURNED"
    DISABLED_MID_SESSION = "DISABLED_MID_SESSION"
    LOW_BATTERY = "LOW_BATTERY"
    ON_BATTERY = "ON_BATTERY"
    MISSING_TELEMETRY = "MISSING_TELEMETRY"
    GPU_BUSY = "GPU_BUSY"
    NON_PREEMPTIBLE_JOB = "NON_PREEMPTIBLE_JOB"
    WALL_TIME_EXCEEDED = "WALL_TIME_EXCEEDED"


_ALLOWED_TRANSITIONS: dict[SchedulerState, frozenset[SchedulerState]] = {
    SchedulerState.DISABLED: frozenset({
        SchedulerState.DISABLED,
        SchedulerState.IDLE_WAITING,
        SchedulerState.STOPPED_BY_USER,
    }),
    SchedulerState.IDLE_WAITING: frozenset({
        SchedulerState.IDLE_WAITING,
        SchedulerState.RUNNING_PREEMPTIBLE,
        SchedulerState.DISABLED,
        SchedulerState.STOPPED_BY_USER,
    }),
    SchedulerState.RUNNING_PREEMPTIBLE: frozenset({
        SchedulerState.YIELDING,
        SchedulerState.IDLE_WAITING,
        SchedulerState.DISABLED,
    }),
    SchedulerState.YIELDING: frozenset({
        SchedulerState.PAUSED_YIELDED,
        SchedulerState.STOPPED_BY_USER,
        SchedulerState.DISABLED,
    }),
    SchedulerState.PAUSED_YIELDED: frozenset({
        SchedulerState.PAUSED_YIELDED,
        SchedulerState.IDLE_WAITING,
        SchedulerState.DISABLED,
        SchedulerState.STOPPED_BY_USER,
    }),
    SchedulerState.STOPPED_BY_USER: frozenset({
        SchedulerState.STOPPED_BY_USER,
        SchedulerState.IDLE_WAITING,
        SchedulerState.DISABLED,
    }),
}


class IdleResearchError(RuntimeError):
    """Base structured error for idle research scheduler violations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class OptInRequiredError(IdleResearchError):
    """Raised when enabling or resetting requires explicit confirmed human approval."""

    def __init__(self, message: str) -> None:
        super().__init__("opt_in_required", message)


class IdleJobNotAllowedError(IdleResearchError):
    """Raised when a job kind is outside the scheduler allowlist."""

    def __init__(self, message: str, *, job_kind: str | None = None) -> None:
        super().__init__("idle_job_not_allowed", message)
        self.job_kind = job_kind


class YieldTimeoutError(IdleResearchError):
    """Raised when scheduling is blocked after a preemption failure or timeout."""

    def __init__(self, message: str) -> None:
        super().__init__("yield_timeout_locked", message)


class InvalidSchedulerTransitionError(IdleResearchError):
    """Raised when an operation violates the explicit scheduler state machine."""

    def __init__(self, message: str) -> None:
        super().__init__("invalid_state_transition", message)


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {value}")


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _validate_safe_token(value: Any, name: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    cleaned = value.strip()
    if (
        not cleaned
        or ".." in cleaned
        or "\x00" in cleaned
        or not pattern.fullmatch(cleaned)
    ):
        raise ValueError(f"{name} contains unsupported characters or is empty")
    return cleaned


def _validate_non_empty_text(value: Any, name: str, *, max_chars: int = 512) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a non-empty string")
    cleaned = value.strip()
    if (
        not cleaned
        or len(cleaned) > max_chars
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise ValueError(f"{name} must be a bounded non-empty string without control characters")
    return cleaned


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive finite number (bool rejected)")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _validate_percent(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite percentage in [0, 100]")
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or result > 100.0:
        raise ValueError(f"{name} must be a finite percentage in [0, 100]")
    return result


def _validate_non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (bool rejected)")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer (bool rejected)")
    return value


def _is_valid_finite_non_negative(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    parsed = float(value)
    return math.isfinite(parsed) and parsed >= 0.0


def _is_valid_percent(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    parsed = float(value)
    return math.isfinite(parsed) and 0.0 <= parsed <= 100.0


def _normalize_job_kinds(values: Sequence[str] | frozenset[str] | set[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("allowed_job_kinds must be a sequence of job kind identifiers")
    ordered: dict[str, None] = {}
    for item in values:
        ordered[_validate_safe_token(item, "allowed_job_kinds", _SAFE_KIND_RE)] = None
    if not ordered:
        raise ValueError("allowed_job_kinds must contain at least one job kind")
    return tuple(ordered)


def _sanitize_metadata(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError("metadata must be a mapping")
    copied = copy.deepcopy(dict(raw))
    encoded = _canonical_json(copied)
    if len(encoded) > _MAX_METADATA_JSON_CHARS:
        raise ValueError("metadata exceeds maximum serialized size")
    return copied


def _truncate_error(text: str) -> str:
    cleaned = text.replace("\x00", " ").strip()
    if len(cleaned) > _MAX_ERROR_CHARS:
        return f"{cleaned[: _MAX_ERROR_CHARS - 3]}..."
    return cleaned


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def _resolve_now_utc(now: datetime | str | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if isinstance(now, datetime):
        if now.tzinfo is None:
            raise ValueError("now datetime must be timezone-aware")
        return now.astimezone(UTC)
    parsed = _parse_iso_utc(now)
    if parsed is None:
        raise ValueError("now timestamp must be a valid timezone-aware ISO-8601 string")
    return parsed


def _check_no_link_path(path: Path) -> None:
    try:
        meta = path.lstat()
    except FileNotFoundError:
        return
    if is_link_metadata(meta):
        raise ValueError("Symlinks and reparse points are forbidden in idle research paths")


def _safe_dir_and_paths(
    workspace: Path,
    project_id: str,
    *,
    create_dir: bool,
) -> tuple[Path, Path, Path]:
    base_dir = workspace.joinpath(*IDLE_RESEARCH_DIR_PARTS)
    current = base_dir
    while True:
        _check_no_link_path(current)
        if current == workspace or current == current.parent:
            break
        current = current.parent
    if create_dir:
        base_dir.mkdir(parents=True, exist_ok=True)
        reject_link_ancestors(base_dir)
    elif base_dir.exists():
        reject_link_ancestors(base_dir)
    state_path = base_dir / f"{project_id}.json"
    lock_path = base_dir / f"{project_id}.lock"
    _check_no_link_path(state_path)
    _check_no_link_path(lock_path)
    return base_dir, state_path, lock_path


@dataclass(frozen=True)
class HumanOptInApproval:
    """Explicit confirmed human opt-in required to enable or unlock scheduling."""

    actor_kind: str
    approver_id: str
    require_confirm: bool = False
    reason: str = "explicit human opt-in"
    approved_at: str = field(default_factory=utc_now_iso)

    def validate(self) -> None:
        if not isinstance(self.actor_kind, str):
            raise OptInRequiredError("actor_kind must be a string identifying a human approver")
        normalized_actor = self.actor_kind.strip().lower()
        if (
            not normalized_actor
            or normalized_actor in _NON_HUMAN_ACTOR_KINDS
            or normalized_actor != "human"
        ):
            raise OptInRequiredError(
                f"Idle research opt-in is forbidden for actor_kind={self.actor_kind!r}; explicit human approval required"
            )
        if self.require_confirm is not True:
            raise OptInRequiredError(
                "require_confirm must be explicitly True to enable or unlock idle research"
            )
        try:
            _validate_non_empty_text(self.approver_id, "approver_id", max_chars=128)
            _validate_non_empty_text(self.reason, "reason", max_chars=512)
        except (TypeError, ValueError) as exc:
            raise OptInRequiredError(str(exc)) from exc


@dataclass(frozen=True)
class IdleResearchConfig:
    """Fail-closed configuration for opt-in idle research scheduling (default OFF)."""

    enabled: bool = False
    min_idle_seconds: float = 300.0
    max_gpu_utilization_pct: float = 15.0
    min_gpu_vram_free_mb: int = 2048
    require_ac_power: bool = True
    min_battery_pct: float = 30.0
    max_telemetry_age_seconds: float = 30.0
    max_job_wall_seconds: float = 1800.0
    preempt_budget_ms: float = 2000.0
    allowed_job_kinds: tuple[str, ...] = DEFAULT_ALLOWED_JOB_KINDS
    config_version: int = IDLE_RESEARCH_CONFIG_VERSION

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("enabled must be a bool")
        if type(self.require_ac_power) is not bool:
            raise TypeError("require_ac_power must be a bool")
        object.__setattr__(
            self,
            "min_idle_seconds",
            _validate_positive_finite(self.min_idle_seconds, "min_idle_seconds"),
        )
        object.__setattr__(
            self,
            "max_gpu_utilization_pct",
            _validate_percent(self.max_gpu_utilization_pct, "max_gpu_utilization_pct"),
        )
        object.__setattr__(
            self,
            "min_gpu_vram_free_mb",
            _validate_non_negative_int(self.min_gpu_vram_free_mb, "min_gpu_vram_free_mb"),
        )
        object.__setattr__(
            self,
            "min_battery_pct",
            _validate_percent(self.min_battery_pct, "min_battery_pct"),
        )
        object.__setattr__(
            self,
            "max_telemetry_age_seconds",
            _validate_positive_finite(self.max_telemetry_age_seconds, "max_telemetry_age_seconds"),
        )
        object.__setattr__(
            self,
            "max_job_wall_seconds",
            _validate_positive_finite(self.max_job_wall_seconds, "max_job_wall_seconds"),
        )
        object.__setattr__(
            self,
            "preempt_budget_ms",
            _validate_positive_finite(self.preempt_budget_ms, "preempt_budget_ms"),
        )
        object.__setattr__(
            self,
            "allowed_job_kinds",
            _normalize_job_kinds(self.allowed_job_kinds),
        )
        object.__setattr__(
            self,
            "config_version",
            _validate_positive_int(self.config_version, "config_version"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "min_idle_seconds": self.min_idle_seconds,
            "max_gpu_utilization_pct": self.max_gpu_utilization_pct,
            "min_gpu_vram_free_mb": self.min_gpu_vram_free_mb,
            "require_ac_power": self.require_ac_power,
            "min_battery_pct": self.min_battery_pct,
            "max_telemetry_age_seconds": self.max_telemetry_age_seconds,
            "max_job_wall_seconds": self.max_job_wall_seconds,
            "preempt_budget_ms": self.preempt_budget_ms,
            "allowed_job_kinds": list(self.allowed_job_kinds),
            "config_version": self.config_version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> IdleResearchConfig:
        if not isinstance(raw, Mapping):
            raise TypeError("config must be a mapping")
        raw_enabled = raw.get("enabled", False)
        enabled = raw_enabled if type(raw_enabled) is bool else False
        raw_kinds = raw.get("allowed_job_kinds", DEFAULT_ALLOWED_JOB_KINDS)
        return cls(
            enabled=enabled,
            min_idle_seconds=raw.get("min_idle_seconds", 300.0),
            max_gpu_utilization_pct=raw.get("max_gpu_utilization_pct", 15.0),
            min_gpu_vram_free_mb=raw.get("min_gpu_vram_free_mb", 2048),
            require_ac_power=raw.get("require_ac_power", True),
            min_battery_pct=raw.get("min_battery_pct", 30.0),
            max_telemetry_age_seconds=raw.get("max_telemetry_age_seconds", 30.0),
            max_job_wall_seconds=raw.get("max_job_wall_seconds", 1800.0),
            preempt_budget_ms=raw.get("preempt_budget_ms", 2000.0),
            allowed_job_kinds=tuple(raw_kinds) if isinstance(raw_kinds, list) else raw_kinds,
            config_version=raw.get("config_version", IDLE_RESEARCH_CONFIG_VERSION),
        )


@dataclass(frozen=True)
class SystemTelemetry:
    """Host and GPU telemetry snapshot required before starting or continuing idle jobs."""

    user_idle_seconds: float | None = None
    gpu_utilization_pct: float | None = None
    gpu_vram_free_mb: int | None = None
    on_ac_power: bool | None = None
    battery_pct: float | None = None
    observed_at: str | None = None
    supports_preemption: bool = False


@dataclass(frozen=True)
class IdleJobSpec:
    """Allowlisted preemptible idle job submission."""

    job_id: str
    job_kind: str
    supports_preemption: bool = False
    max_wall_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_id", _validate_safe_token(self.job_id, "job_id", _SAFE_ID_RE))
        object.__setattr__(self, "job_kind", _validate_safe_token(self.job_kind, "job_kind", _SAFE_KIND_RE))
        if type(self.supports_preemption) is not bool:
            raise TypeError("supports_preemption must be a bool")
        if self.max_wall_seconds is not None:
            object.__setattr__(
                self,
                "max_wall_seconds",
                _validate_positive_finite(self.max_wall_seconds, "max_wall_seconds"),
            )
        object.__setattr__(self, "metadata", _sanitize_metadata(self.metadata))


@dataclass(frozen=True)
class ActiveIdleJob:
    """Persisted descriptor of the currently running preemptible idle job."""

    job_id: str
    job_kind: str
    started_at: str
    max_wall_seconds: float
    supports_preemption: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_kind": self.job_kind,
            "started_at": self.started_at,
            "max_wall_seconds": self.max_wall_seconds,
            "supports_preemption": self.supports_preemption,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ActiveIdleJob:
        if not isinstance(raw, Mapping):
            raise TypeError("active_job must be an object")
        supports_preemption = raw["supports_preemption"]
        if type(supports_preemption) is not bool:
            raise TypeError("supports_preemption must be a bool")
        return cls(
            job_id=_validate_safe_token(raw["job_id"], "job_id", _SAFE_ID_RE),
            job_kind=_validate_safe_token(raw["job_kind"], "job_kind", _SAFE_KIND_RE),
            started_at=_validate_non_empty_text(raw["started_at"], "started_at", max_chars=64),
            max_wall_seconds=_validate_positive_finite(raw["max_wall_seconds"], "max_wall_seconds"),
            supports_preemption=supports_preemption,
            metadata=_sanitize_metadata(raw.get("metadata")),
        )


@dataclass(frozen=True)
class YieldEvent:
    """Immutable audit record of a cooperative yield / preemption event."""

    event_id: str
    job_id: str
    reason: YieldReason
    previous_state: SchedulerState
    next_state: SchedulerState
    yield_latency_ms: float
    preempt_succeeded: bool
    yield_timed_out: bool
    error: str | None = None
    observed_at: str | None = None
    recorded_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "job_id": self.job_id,
            "reason": self.reason.value,
            "previous_state": self.previous_state.value,
            "next_state": self.next_state.value,
            "yield_latency_ms": self.yield_latency_ms,
            "preempt_succeeded": self.preempt_succeeded,
            "yield_timed_out": self.yield_timed_out,
            "error": self.error,
            "observed_at": self.observed_at,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> YieldEvent:
        if not isinstance(raw, Mapping):
            raise TypeError("yield event must be an object")
        latency = raw["yield_latency_ms"]
        if not _is_valid_finite_non_negative(latency):
            raise ValueError("yield_latency_ms must be a non-negative finite number")
        preempt_ok = raw["preempt_succeeded"]
        timed_out = raw["yield_timed_out"]
        if type(preempt_ok) is not bool or type(timed_out) is not bool:
            raise TypeError("preempt_succeeded and yield_timed_out must be bool")
        error_raw = raw.get("error")
        if error_raw is not None and not isinstance(error_raw, str):
            raise TypeError("error must be a string or null")
        obs_raw = raw.get("observed_at")
        if obs_raw is not None and not isinstance(obs_raw, str):
            raise TypeError("observed_at must be a string or null")
        return cls(
            event_id=_validate_safe_token(raw["event_id"], "event_id", _SAFE_ID_RE),
            job_id=_validate_safe_token(raw["job_id"], "job_id", _SAFE_ID_RE),
            reason=YieldReason(raw["reason"]),
            previous_state=SchedulerState(raw["previous_state"]),
            next_state=SchedulerState(raw["next_state"]),
            yield_latency_ms=float(latency),
            preempt_succeeded=preempt_ok,
            yield_timed_out=timed_out,
            error=_truncate_error(error_raw) if error_raw is not None else None,
            observed_at=obs_raw,
            recorded_at=_validate_non_empty_text(raw["recorded_at"], "recorded_at", max_chars=64),
        )


@dataclass(frozen=True)
class MigrationRecord:
    """Audit record documenting config upgrades or fail-closed corruption recovery."""

    from_version: int
    to_version: int
    action: str
    reason: str
    recorded_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "action": self.action,
            "reason": self.reason,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MigrationRecord:
        if not isinstance(raw, Mapping):
            raise TypeError("migration record must be an object")
        return cls(
            from_version=_validate_non_negative_int(raw["from_version"], "from_version"),
            to_version=_validate_positive_int(raw["to_version"], "to_version"),
            action=_validate_non_empty_text(raw["action"], "action", max_chars=128),
            reason=_validate_non_empty_text(raw["reason"], "reason", max_chars=512),
            recorded_at=_validate_non_empty_text(raw["recorded_at"], "recorded_at", max_chars=64),
        )


@dataclass(frozen=True)
class EligibilityResult:
    """Result of the fail-closed pre-flight telemetry and policy check."""

    eligible: bool
    reason: YieldReason | None
    detail: str
    manual_jobs_unaffected: bool = True


@dataclass(frozen=True)
class YieldCheckResult:
    """Outcome of checking a running idle job against live telemetry."""

    yielded: bool
    reason: YieldReason | None
    state: SchedulerState
    yield_event: YieldEvent | None
    yield_timed_out: bool
    detail: str
    manual_jobs_unaffected: bool = True


@dataclass(frozen=True)
class ScheduleResult:
    """Outcome of attempting to dispatch a preemptible idle job."""

    started: bool
    job: ActiveIdleJob | None
    reason: YieldReason | None
    state: SchedulerState
    detail: str
    manual_jobs_unaffected: bool = True


def _migrate_config_dict(
    raw_config: Mapping[str, Any] | None,
    *,
    legacy_version: int,
) -> tuple[IdleResearchConfig, list[MigrationRecord]]:
    """Migrate a persisted config mapping without ever flipping ``enabled`` to True."""
    migrations: list[MigrationRecord] = []
    if not isinstance(raw_config, Mapping):
        migrations.append(
            MigrationRecord(
                from_version=legacy_version,
                to_version=IDLE_RESEARCH_CONFIG_VERSION,
                action="reset_default_off",
                reason="missing or non-object config failed closed to enabled=False",
            )
        )
        return IdleResearchConfig(enabled=False), migrations

    data = dict(raw_config)
    notes: list[str] = []

    if "enabled" not in data:
        data["enabled"] = False
        notes.append("added missing enabled=False")
    elif type(data["enabled"]) is not bool:
        data["enabled"] = False
        notes.append("coerced non-bool enabled to False")

    if legacy_version < IDLE_RESEARCH_CONFIG_VERSION or "config_version" not in data:
        data["config_version"] = IDLE_RESEARCH_CONFIG_VERSION
        notes.append(f"migrated config_version {legacy_version}->{IDLE_RESEARCH_CONFIG_VERSION}")

    defaults = IdleResearchConfig(enabled=False).to_dict()
    for key, default_val in defaults.items():
        if key not in data:
            data[key] = default_val
            notes.append(f"filled missing {key}")

    config = IdleResearchConfig.from_dict(data)
    if notes:
        migrations.append(
            MigrationRecord(
                from_version=legacy_version,
                to_version=IDLE_RESEARCH_CONFIG_VERSION,
                action="migrated_config",
                reason="; ".join(notes),
            )
        )
    return config, migrations


def evaluate_telemetry_eligibility(
    config: IdleResearchConfig,
    telemetry: SystemTelemetry,
    *,
    job_supports_preemption: bool | None = None,
    for_active_job: bool = False,
    now: datetime | str | None = None,
) -> EligibilityResult:
    """Evaluate host/GPU telemetry fail-closed against scheduler policy."""
    now_dt = _resolve_now_utc(now)
    preempt_ok = (
        telemetry.supports_preemption
        if job_supports_preemption is None
        else (telemetry.supports_preemption and job_supports_preemption)
    )

    if not _is_valid_finite_non_negative(telemetry.user_idle_seconds):
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.MISSING_TELEMETRY,
            detail="user_idle_seconds is missing, non-finite, or negative",
        )
    if not _is_valid_percent(telemetry.gpu_utilization_pct):
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.MISSING_TELEMETRY,
            detail="gpu_utilization_pct is missing, non-finite, or outside [0, 100]",
        )
    if type(telemetry.gpu_vram_free_mb) is not int or telemetry.gpu_vram_free_mb < 0:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.MISSING_TELEMETRY,
            detail="gpu_vram_free_mb is missing or not a non-negative integer",
        )
    if type(telemetry.on_ac_power) is not bool:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.MISSING_TELEMETRY,
            detail="on_ac_power is missing or not a boolean",
        )
    if not _is_valid_percent(telemetry.battery_pct):
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.MISSING_TELEMETRY,
            detail="battery_pct is missing, non-finite, or outside [0, 100]",
        )

    observed_dt = _parse_iso_utc(telemetry.observed_at)
    if observed_dt is None:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.MISSING_TELEMETRY,
            detail="observed_at timestamp is missing or not timezone-aware ISO-8601",
        )
    age_seconds = (now_dt - observed_dt).total_seconds()
    if age_seconds < -_MAX_FUTURE_SKEW_SECONDS or age_seconds > config.max_telemetry_age_seconds:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.MISSING_TELEMETRY,
            detail=f"telemetry snapshot is stale or invalid (age={age_seconds:.2f}s)",
        )

    if preempt_ok is not True:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.NON_PREEMPTIBLE_JOB,
            detail="idle jobs must support cooperative preemption",
        )

    if float(telemetry.battery_pct) < config.min_battery_pct:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.LOW_BATTERY,
            detail=f"battery_pct={telemetry.battery_pct} below threshold {config.min_battery_pct}",
        )
    if config.require_ac_power and not telemetry.on_ac_power:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.ON_BATTERY,
            detail="AC power is required for idle research scheduling",
        )

    if float(telemetry.user_idle_seconds) < config.min_idle_seconds:
        reason = YieldReason.USER_RETURNED if for_active_job else YieldReason.USER_ACTIVE
        return EligibilityResult(
            eligible=False,
            reason=reason,
            detail=(
                f"user_idle_seconds={telemetry.user_idle_seconds} below "
                f"min_idle_seconds={config.min_idle_seconds}"
            ),
        )

    if float(telemetry.gpu_utilization_pct) > config.max_gpu_utilization_pct:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.GPU_BUSY,
            detail=(
                f"gpu_utilization_pct={telemetry.gpu_utilization_pct} exceeds "
                f"max_gpu_utilization_pct={config.max_gpu_utilization_pct}"
            ),
        )
    if telemetry.gpu_vram_free_mb < config.min_gpu_vram_free_mb:
        return EligibilityResult(
            eligible=False,
            reason=YieldReason.GPU_BUSY,
            detail=(
                f"gpu_vram_free_mb={telemetry.gpu_vram_free_mb} below "
                f"min_gpu_vram_free_mb={config.min_gpu_vram_free_mb}"
            ),
        )

    return EligibilityResult(
        eligible=True,
        reason=None,
        detail="telemetry satisfies all idle research safety gates",
    )


class IdleResearchScheduler:
    """Project-scoped opt-in idle research scheduler with fail-closed GPU yield."""

    def __init__(
        self,
        *,
        workspace: Path,
        project_id: str,
        config: IdleResearchConfig,
        state: SchedulerState,
        jobs_created: int = 0,
        jobs_completed: int = 0,
        yield_timed_out: bool = False,
        active_job: ActiveIdleJob | None = None,
        yield_events: Sequence[YieldEvent] = (),
        migration_history: Sequence[MigrationRecord] = (),
        job_history: Sequence[dict[str, Any]] = (),
        corrupted_config_detected: bool = False,
        created_at: str | None = None,
        updated_at: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._workspace = workspace
        self._project_id = project_id
        self._config = config
        self._state = state
        self._jobs_created = jobs_created
        self._jobs_completed = jobs_completed
        self._yield_timed_out = yield_timed_out
        self._active_job = active_job
        self._yield_events = list(yield_events)
        self._migration_history = list(migration_history)
        self._job_history = [copy.deepcopy(item) for item in job_history]
        self._corrupted_config_detected = corrupted_config_detected
        self._created_at = created_at or utc_now_iso()
        self._updated_at = updated_at or self._created_at
        self._active_started_monotonic: float | None = None

    @classmethod
    def _verify_project(cls, workspace: str | Path, project_id: str) -> tuple[Path, str]:
        clean_pid = _validate_safe_token(project_id, "project_id", _SAFE_ID_RE)
        verify_project_target(
            workspace,
            expected_project_id=clean_pid,
            require_expected=True,
            require_persisted_identity=True,
        )
        root = Path(workspace).resolve(strict=True)
        return root, clean_pid

    @classmethod
    def create(
        cls,
        workspace: str | Path,
        *,
        project_id: str,
        config: IdleResearchConfig | None = None,
        approval: HumanOptInApproval | None = None,
    ) -> IdleResearchScheduler:
        """Create and persist a project-scoped idle scheduler (defaults to OFF)."""
        root, clean_pid = cls._verify_project(workspace, project_id)
        cfg = config if config is not None else IdleResearchConfig()
        if not isinstance(cfg, IdleResearchConfig):
            raise TypeError("config must be an IdleResearchConfig instance")
        if cfg.enabled:
            if approval is None:
                raise OptInRequiredError(
                    "Creating an enabled idle research scheduler requires explicit HumanOptInApproval"
                )
            approval.validate()
            initial_state = SchedulerState.IDLE_WAITING
        else:
            initial_state = SchedulerState.DISABLED

        _base_dir, state_path, lock_path = _safe_dir_and_paths(root, clean_pid, create_dir=True)
        scheduler = cls(
            workspace=root,
            project_id=clean_pid,
            config=cfg,
            state=initial_state,
            jobs_created=0,
            jobs_completed=0,
        )
        with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
            _check_no_link_path(state_path)
            if state_path.exists():
                raise IdleResearchError(
                    "already_exists",
                    f"Idle research state already exists for project {clean_pid}",
                )
            atomic_write_text(state_path, _canonical_json(scheduler.to_dict()))
        return scheduler

    @classmethod
    def load(
        cls,
        workspace: str | Path,
        *,
        project_id: str,
    ) -> IdleResearchScheduler:
        """Load persisted scheduler state; fails closed to OFF on missing or corrupt config."""
        root, clean_pid = cls._verify_project(workspace, project_id)
        _base_dir, state_path, lock_path = _safe_dir_and_paths(root, clean_pid, create_dir=False)
        if not state_path.exists():
            return cls(
                workspace=root,
                project_id=clean_pid,
                config=IdleResearchConfig(enabled=False),
                state=SchedulerState.DISABLED,
                jobs_created=0,
                jobs_completed=0,
            )

        with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
            _check_no_link_path(state_path)
            try:
                with open_artifact_file(state_path) as handle:
                    raw_text = handle.read().decode("utf-8")
                raw = json.loads(raw_text, parse_constant=_reject_json_constant)
            except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
                return cls._fail_closed_corrupt(
                    root,
                    clean_pid,
                    reason=f"unreadable or invalid JSON state: {_truncate_error(str(exc))}",
                )

        if not isinstance(raw, Mapping):
            return cls._fail_closed_corrupt(
                root,
                clean_pid,
                reason="persisted state root must be a JSON object",
            )

        persisted_pid = raw.get("project_id")
        if persisted_pid is not None and persisted_pid != clean_pid:
            raise ProjectGateError(
                "project_mismatch",
                "Persisted idle research state belongs to a different project.",
                expected_project_id=clean_pid,
                actual_project_id=str(persisted_pid),
            )

        try:
            raw_cfg_version = raw.get("config_version", 0)
            legacy_version = (
                raw_cfg_version
                if type(raw_cfg_version) is int and raw_cfg_version >= 0
                else 0
            )
            config, migrations = _migrate_config_dict(raw.get("config"), legacy_version=legacy_version)

            raw_migrations = raw.get("migration_history", [])
            if not isinstance(raw_migrations, list):
                raise TypeError("migration_history must be a list")
            migration_history = [MigrationRecord.from_dict(item) for item in raw_migrations]
            migration_history.extend(migrations)

            raw_state = raw.get("state")
            if raw_state is None:
                state = SchedulerState.IDLE_WAITING if config.enabled else SchedulerState.DISABLED
            else:
                state = SchedulerState(raw_state)

            if not config.enabled and state in (
                SchedulerState.IDLE_WAITING,
                SchedulerState.RUNNING_PREEMPTIBLE,
                SchedulerState.YIELDING,
            ):
                state = SchedulerState.DISABLED

            jobs_created = _validate_non_negative_int(raw.get("jobs_created", 0), "jobs_created")
            jobs_completed = _validate_non_negative_int(raw.get("jobs_completed", 0), "jobs_completed")
            yield_timed_out = raw.get("yield_timed_out", False)
            if type(yield_timed_out) is not bool:
                raise TypeError("yield_timed_out must be a bool")

            active_raw = raw.get("active_job")
            active_job = None if active_raw is None else ActiveIdleJob.from_dict(active_raw)
            if not config.enabled:
                active_job = None

            events_raw = raw.get("yield_events", [])
            if not isinstance(events_raw, list):
                raise TypeError("yield_events must be a list")
            yield_events = [YieldEvent.from_dict(item) for item in events_raw]

            history_raw = raw.get("job_history", [])
            if not isinstance(history_raw, list) or not all(isinstance(x, Mapping) for x in history_raw):
                raise ValueError("job_history must be a list of objects")
            job_history = [dict(x) for x in history_raw]

            created_at = (
                _validate_non_empty_text(raw["created_at"], "created_at", max_chars=64)
                if "created_at" in raw
                else utc_now_iso()
            )
            updated_at = (
                _validate_non_empty_text(raw["updated_at"], "updated_at", max_chars=64)
                if "updated_at" in raw
                else created_at
            )
        except (KeyError, TypeError, ValueError) as exc:
            return cls._fail_closed_corrupt(
                root,
                clean_pid,
                reason=f"invalid persisted idle research fields: {_truncate_error(str(exc))}",
            )

        return cls(
            workspace=root,
            project_id=clean_pid,
            config=config,
            state=state,
            jobs_created=jobs_created,
            jobs_completed=jobs_completed,
            yield_timed_out=yield_timed_out,
            active_job=active_job,
            yield_events=yield_events,
            migration_history=migration_history,
            job_history=job_history,
            corrupted_config_detected=False,
            created_at=created_at,
            updated_at=updated_at,
        )

    @classmethod
    def _fail_closed_corrupt(
        cls,
        workspace: Path,
        project_id: str,
        *,
        reason: str,
    ) -> IdleResearchScheduler:
        return cls(
            workspace=workspace,
            project_id=project_id,
            config=IdleResearchConfig(enabled=False),
            state=SchedulerState.DISABLED,
            jobs_created=0,
            jobs_completed=0,
            migration_history=[
                MigrationRecord(
                    from_version=0,
                    to_version=IDLE_RESEARCH_CONFIG_VERSION,
                    action="corrupted_config_failed_closed",
                    reason=_truncate_error(reason),
                )
            ],
            corrupted_config_detected=True,
        )

    @property
    def project_id(self) -> str:
        return self._project_id

    @property
    def state_path(self) -> Path:
        return self._workspace.joinpath(*IDLE_RESEARCH_DIR_PARTS, f"{self._project_id}.json")

    @property
    def config(self) -> IdleResearchConfig:
        with self._lock:
            return self._config

    @property
    def state(self) -> SchedulerState:
        with self._lock:
            return self._state

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._config.enabled

    @property
    def jobs_created(self) -> int:
        with self._lock:
            return self._jobs_created

    @property
    def jobs_completed(self) -> int:
        with self._lock:
            return self._jobs_completed

    @property
    def yield_timed_out(self) -> bool:
        with self._lock:
            return self._yield_timed_out

    @property
    def corrupted_config_detected(self) -> bool:
        with self._lock:
            return self._corrupted_config_detected

    @property
    def active_job(self) -> ActiveIdleJob | None:
        with self._lock:
            return self._active_job

    @property
    def yield_events(self) -> tuple[YieldEvent, ...]:
        with self._lock:
            return tuple(self._yield_events)

    @property
    def migration_history(self) -> tuple[MigrationRecord, ...]:
        with self._lock:
            return tuple(self._migration_history)

    @property
    def job_history(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(copy.deepcopy(self._job_history))

    def _transition_unlocked(self, target: SchedulerState) -> None:
        allowed = _ALLOWED_TRANSITIONS.get(self._state, frozenset())
        if target not in allowed:
            raise InvalidSchedulerTransitionError(
                f"Invalid scheduler transition: {self._state.value} -> {target.value}"
            )
        self._state = target

    def _persist_unlocked(self) -> None:
        verify_project_target(
            self._workspace,
            expected_project_id=self._project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        _base_dir, state_path, lock_path = _safe_dir_and_paths(
            self._workspace,
            self._project_id,
            create_dir=True,
        )
        self._updated_at = utc_now_iso()
        with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
            _check_no_link_path(state_path)
            atomic_write_text(state_path, _canonical_json(self._to_dict_unlocked()))

    def _to_dict_unlocked(self) -> dict[str, Any]:
        return {
            "schema_version": IDLE_RESEARCH_SCHEMA_VERSION,
            "config_version": self._config.config_version,
            "project_id": self._project_id,
            "state": self._state.value,
            "config": self._config.to_dict(),
            "jobs_created": self._jobs_created,
            "jobs_completed": self._jobs_completed,
            "yield_timed_out": self._yield_timed_out,
            "active_job": self._active_job.to_dict() if self._active_job is not None else None,
            "yield_events": [event.to_dict() for event in self._yield_events],
            "migration_history": [entry.to_dict() for entry in self._migration_history],
            "job_history": copy.deepcopy(self._job_history),
            "corrupted_config_detected": self._corrupted_config_detected,
            "manual_jobs_unaffected": True,
            "modifies_bounded_retry_budgets": False,
            "created_at": self._created_at,
            "updated_at": self._updated_at,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable snapshot of the scheduler state."""
        with self._lock:
            return self._to_dict_unlocked()

    def save(self) -> None:
        """Atomically persist the current scheduler state under project verification."""
        with self._lock:
            self._persist_unlocked()

    def check_manual_job_allowed(self, job_id: str) -> dict[str, Any]:
        """Confirm manual user jobs are never blocked, delayed, or modified."""
        clean_id = _validate_safe_token(job_id, "job_id", _SAFE_ID_RE)
        with self._lock:
            return {
                "job_id": clean_id,
                "allowed": True,
                "delayed": False,
                "manual_jobs_unaffected": True,
                "scheduler_state": self._state.value,
                "scheduler_enabled": self._config.enabled,
            }

    def enable(self, approval: HumanOptInApproval) -> SchedulerState:
        """Enable idle research scheduling after explicit confirmed human opt-in."""
        if not isinstance(approval, HumanOptInApproval):
            raise OptInRequiredError("approval must be a HumanOptInApproval instance")
        approval.validate()
        with self._lock:
            if self._yield_timed_out:
                raise YieldTimeoutError(
                    "Scheduling is locked after a preemption timeout; call reset_yield_timeout() first"
                )
            self._config = replace(self._config, enabled=True)
            self._corrupted_config_detected = False
            if self._state != SchedulerState.RUNNING_PREEMPTIBLE:
                self._transition_unlocked(SchedulerState.IDLE_WAITING)
            self._persist_unlocked()
            return self._state

    def reset_yield_timeout(self, approval: HumanOptInApproval) -> SchedulerState:
        """Explicitly clear ``yield_timed_out`` after confirmed human review."""
        if not isinstance(approval, HumanOptInApproval):
            raise OptInRequiredError("approval must be a HumanOptInApproval instance")
        approval.validate()
        with self._lock:
            self._yield_timed_out = False
            if self._config.enabled and self._state != SchedulerState.RUNNING_PREEMPTIBLE:
                self._transition_unlocked(SchedulerState.IDLE_WAITING)
            elif not self._config.enabled:
                self._transition_unlocked(SchedulerState.DISABLED)
            self._persist_unlocked()
            return self._state

    def disable(
        self,
        *,
        preempt_callback: Callable[[], None] | None = None,
        reason: str = "disabled_mid_session",
    ) -> YieldCheckResult:
        """Immediately disable scheduling and cooperatively preempt any active job."""
        _validate_non_empty_text(reason, "reason", max_chars=256)
        with self._lock:
            if self._state == SchedulerState.RUNNING_PREEMPTIBLE and self._active_job is not None:
                return self._perform_yield_unlocked(
                    reason=YieldReason.DISABLED_MID_SESSION,
                    preempt_callback=preempt_callback,
                    observed_at=None,
                    disable_after=True,
                    detail=reason,
                )
            self._config = replace(self._config, enabled=False)
            self._active_job = None
            self._active_started_monotonic = None
            self._transition_unlocked(SchedulerState.DISABLED)
            self._persist_unlocked()
            return YieldCheckResult(
                yielded=False,
                reason=None,
                state=self._state,
                yield_event=None,
                yield_timed_out=self._yield_timed_out,
                detail=reason,
            )

    def try_start_job(
        self,
        spec: IdleJobSpec,
        telemetry: SystemTelemetry,
        *,
        now: datetime | str | None = None,
    ) -> ScheduleResult:
        """Attempt to start an allowlisted preemptible job iff all gates pass."""
        if not isinstance(spec, IdleJobSpec):
            raise TypeError("spec must be an IdleJobSpec instance")
        if not isinstance(telemetry, SystemTelemetry):
            raise TypeError("telemetry must be a SystemTelemetry instance")

        with self._lock:
            if spec.job_kind not in self._config.allowed_job_kinds:
                raise IdleJobNotAllowedError(
                    f"Job kind {spec.job_kind!r} is not in allowed_job_kinds",
                    job_kind=spec.job_kind,
                )
            if not self._config.enabled or self._state in (
                SchedulerState.DISABLED,
                SchedulerState.STOPPED_BY_USER,
            ):
                return ScheduleResult(
                    started=False,
                    job=None,
                    reason=YieldReason.DISABLED_MID_SESSION,
                    state=self._state,
                    detail="idle research scheduler is disabled",
                )
            if self._yield_timed_out:
                return ScheduleResult(
                    started=False,
                    job=None,
                    reason=YieldReason.NON_PREEMPTIBLE_JOB,
                    state=self._state,
                    detail="scheduler is locked after previous preemption timeout",
                )
            if self._state == SchedulerState.RUNNING_PREEMPTIBLE:
                raise InvalidSchedulerTransitionError(
                    "another preemptible idle job is already running"
                )

            eligibility = evaluate_telemetry_eligibility(
                self._config,
                telemetry,
                job_supports_preemption=spec.supports_preemption,
                for_active_job=False,
                now=now,
            )
            if not eligibility.eligible:
                return ScheduleResult(
                    started=False,
                    job=None,
                    reason=eligibility.reason,
                    state=self._state,
                    detail=eligibility.detail,
                )

            if self._state == SchedulerState.PAUSED_YIELDED:
                self._transition_unlocked(SchedulerState.IDLE_WAITING)

            started_at = _resolve_now_utc(now).strftime("%Y-%m-%dT%H:%M:%SZ")
            max_wall = (
                spec.max_wall_seconds
                if spec.max_wall_seconds is not None
                else self._config.max_job_wall_seconds
            )
            active = ActiveIdleJob(
                job_id=spec.job_id,
                job_kind=spec.job_kind,
                started_at=started_at,
                max_wall_seconds=max_wall,
                supports_preemption=True,
                metadata=spec.metadata,
            )
            self._active_job = active
            self._active_started_monotonic = time.perf_counter()
            self._jobs_created += 1
            self._job_history.append({
                "job_id": active.job_id,
                "job_kind": active.job_kind,
                "status": "running",
                "started_at": active.started_at,
                "finished_at": None,
                "yield_reason": None,
            })
            self._transition_unlocked(SchedulerState.RUNNING_PREEMPTIBLE)
            self._persist_unlocked()
            return ScheduleResult(
                started=True,
                job=active,
                reason=None,
                state=self._state,
                detail="preemptible idle job started",
            )

    def complete_active_job(
        self,
        job_id: str,
        *,
        now: datetime | str | None = None,
    ) -> SchedulerState:
        """Mark the active preemptible job as completed and return to waiting."""
        clean_id = _validate_safe_token(job_id, "job_id", _SAFE_ID_RE)
        with self._lock:
            if self._state != SchedulerState.RUNNING_PREEMPTIBLE or self._active_job is None:
                raise InvalidSchedulerTransitionError("no active idle job to complete")
            if self._active_job.job_id != clean_id:
                raise InvalidSchedulerTransitionError(
                    f"active job mismatch: expected {self._active_job.job_id}, got {clean_id}"
                )
            finished_at = _resolve_now_utc(now).strftime("%Y-%m-%dT%H:%M:%SZ")
            for record in reversed(self._job_history):
                if record.get("job_id") == clean_id and record.get("status") == "running":
                    record["status"] = "completed"
                    record["finished_at"] = finished_at
                    break
            self._active_job = None
            self._active_started_monotonic = None
            self._jobs_completed += 1
            next_state = (
                SchedulerState.IDLE_WAITING if self._config.enabled else SchedulerState.DISABLED
            )
            self._transition_unlocked(next_state)
            self._persist_unlocked()
            return self._state

    def check_and_yield(
        self,
        telemetry: SystemTelemetry,
        *,
        preempt_callback: Callable[[], None] | None = None,
        elapsed_seconds: float | None = None,
        disable_requested: bool = False,
        now: datetime | str | None = None,
    ) -> YieldCheckResult:
        """Check live telemetry and immediately yield any active job if unsafe."""
        if not isinstance(telemetry, SystemTelemetry):
            raise TypeError("telemetry must be a SystemTelemetry instance")
        with self._lock:
            if self._state != SchedulerState.RUNNING_PREEMPTIBLE or self._active_job is None:
                return YieldCheckResult(
                    yielded=False,
                    reason=None,
                    state=self._state,
                    yield_event=None,
                    yield_timed_out=self._yield_timed_out,
                    detail="no active idle job to yield",
                )

            if disable_requested or not self._config.enabled:
                return self._perform_yield_unlocked(
                    reason=YieldReason.DISABLED_MID_SESSION,
                    preempt_callback=preempt_callback,
                    observed_at=telemetry.observed_at,
                    disable_after=True,
                    detail="scheduler disabled mid-session",
                )

            effective_elapsed = self._measure_active_elapsed_unlocked(
                elapsed_seconds=elapsed_seconds,
                now=now,
            )
            if effective_elapsed >= self._active_job.max_wall_seconds:
                return self._perform_yield_unlocked(
                    reason=YieldReason.WALL_TIME_EXCEEDED,
                    preempt_callback=preempt_callback,
                    observed_at=telemetry.observed_at,
                    disable_after=False,
                    detail=(
                        f"elapsed {effective_elapsed:.2f}s reached "
                        f"max_wall_seconds={self._active_job.max_wall_seconds}"
                    ),
                )

            eligibility = evaluate_telemetry_eligibility(
                self._config,
                telemetry,
                job_supports_preemption=self._active_job.supports_preemption,
                for_active_job=True,
                now=now,
            )
            if not eligibility.eligible:
                assert eligibility.reason is not None
                return self._perform_yield_unlocked(
                    reason=eligibility.reason,
                    preempt_callback=preempt_callback,
                    observed_at=telemetry.observed_at,
                    disable_after=False,
                    detail=eligibility.detail,
                )

            return YieldCheckResult(
                yielded=False,
                reason=None,
                state=self._state,
                yield_event=None,
                yield_timed_out=self._yield_timed_out,
                detail="telemetry remains safe for active idle job",
            )

    def _measure_active_elapsed_unlocked(
        self,
        *,
        elapsed_seconds: float | None,
        now: datetime | str | None,
    ) -> float:
        if elapsed_seconds is not None:
            if not _is_valid_finite_non_negative(elapsed_seconds):
                raise ValueError("elapsed_seconds must be a non-negative finite number")
            return float(elapsed_seconds)
        if self._active_started_monotonic is not None and now is None:
            return max(0.0, time.perf_counter() - self._active_started_monotonic)
        if self._active_job is not None:
            started_dt = _parse_iso_utc(self._active_job.started_at)
            if started_dt is not None:
                return max(0.0, (_resolve_now_utc(now) - started_dt).total_seconds())
        return 0.0

    def _perform_yield_unlocked(
        self,
        *,
        reason: YieldReason,
        preempt_callback: Callable[[], None] | None,
        observed_at: str | None,
        disable_after: bool,
        detail: str,
    ) -> YieldCheckResult:
        assert self._active_job is not None
        active = self._active_job
        previous_state = self._state
        self._transition_unlocked(SchedulerState.YIELDING)

        t0 = time.perf_counter()
        preempt_succeeded = True
        error_msg: str | None = None
        if preempt_callback is not None:
            try:
                preempt_callback()
            except Exception as exc:  # noqa: BLE001
                preempt_succeeded = False
                error_msg = _truncate_error(f"{type(exc).__name__}: {exc}")
        yield_latency_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)

        timed_out = (not preempt_succeeded) or (yield_latency_ms > self._config.preempt_budget_ms)
        if timed_out:
            self._yield_timed_out = True
            if error_msg is None and yield_latency_ms > self._config.preempt_budget_ms:
                error_msg = (
                    f"preemption exceeded budget ({yield_latency_ms:.2f}ms > "
                    f"{self._config.preempt_budget_ms:.2f}ms)"
                )

        if disable_after:
            self._config = replace(self._config, enabled=False)
            next_state = SchedulerState.STOPPED_BY_USER
        else:
            next_state = SchedulerState.PAUSED_YIELDED

        finished_at = utc_now_iso()
        for record in reversed(self._job_history):
            if record.get("job_id") == active.job_id and record.get("status") == "running":
                record["status"] = "yielded"
                record["finished_at"] = finished_at
                record["yield_reason"] = reason.value
                break

        event = YieldEvent(
            event_id=f"yield-{len(self._yield_events) + 1:04d}",
            job_id=active.job_id,
            reason=reason,
            previous_state=previous_state,
            next_state=next_state,
            yield_latency_ms=yield_latency_ms,
            preempt_succeeded=preempt_succeeded,
            yield_timed_out=timed_out,
            error=error_msg,
            observed_at=observed_at,
            recorded_at=finished_at,
        )
        self._yield_events.append(event)
        self._active_job = None
        self._active_started_monotonic = None
        self._transition_unlocked(next_state)
        self._persist_unlocked()

        return YieldCheckResult(
            yielded=True,
            reason=reason,
            state=next_state,
            yield_event=event,
            yield_timed_out=self._yield_timed_out,
            detail=detail,
        )


__all__ = [
    "DEFAULT_ALLOWED_JOB_KINDS",
    "IDLE_RESEARCH_CONFIG_VERSION",
    "IDLE_RESEARCH_DIR_PARTS",
    "IDLE_RESEARCH_SCHEMA_VERSION",
    "ActiveIdleJob",
    "EligibilityResult",
    "HumanOptInApproval",
    "IdleJobNotAllowedError",
    "IdleJobSpec",
    "IdleResearchConfig",
    "IdleResearchError",
    "IdleResearchScheduler",
    "InvalidSchedulerTransitionError",
    "MigrationRecord",
    "OptInRequiredError",
    "ScheduleResult",
    "SchedulerState",
    "SystemTelemetry",
    "YieldCheckResult",
    "YieldEvent",
    "YieldReason",
    "YieldTimeoutError",
    "evaluate_telemetry_eligibility",
]
