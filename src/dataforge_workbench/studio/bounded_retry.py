"""Level B bounded retry loop with persistent budget guard (DF-136).

Enforces fail-closed constraints for iterative candidate optimization:
- Strict permitted-method allowlist (and blocked/experimental/unapproved denylists).
- Immutable budget and append-only attempt/time/cost/stop-reason ledger persisted
  atomically at ``<workspace>/studio/bounded_retry/<campaign_id>.json``.
- Zero automatic budget increases: raising a budget requires an explicit human
  (non-MCP, non-agent) approval bound to the campaign digest.
- Zero holdout/closed-eval selection: only ``val`` / ``dev`` / ``validation`` splits
  may drive retry decisions or update ``best_candidate``. Post-selection holdout
  checks are stored separately as read-only reports without feeding back into retries.
- Exact restart recovery, idempotent replay of completed attempts, explicit cancel,
  and cross-project isolation via ``verify_project_target``.

Pure stdlib plus existing DataForge security/state primitives; zero new dependencies.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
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

BOUNDED_RETRY_SCHEMA_VERSION = "dataforge.studio.bounded_retry.v1"
BOUNDED_RETRY_DIR_PARTS: tuple[str, ...] = ("studio", "bounded_retry")
_LOCK_TIMEOUT_SECONDS = 10.0
_MAX_ERROR_CHARS = 1024
_MAX_METADATA_JSON_CHARS = 65536

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_METHOD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,191}$")

DEFAULT_BLOCKED_METHODS: frozenset[str] = frozenset({
    "arbitrary_shell",
    "auto_expand_budget",
    "experimental",
    "holdout_search",
    "unapproved",
})

FORBIDDEN_SELECTION_SPLITS: frozenset[str] = frozenset({
    "holdout",
    "closed_eval",
    "private_test",
    "locked",
    "hidden_test",
})

PERMITTED_SELECTION_SPLITS: frozenset[str] = frozenset({
    "val",
    "dev",
    "validation",
})

_NON_HUMAN_ACTOR_KINDS: frozenset[str] = frozenset({
    "mcp",
    "agent",
    "subagent",
    "bot",
    "auto",
    "system",
    "tool",
    "retry_loop",
    "llm",
})


class CampaignState(StrEnum):
    """Explicit lifecycle states for a bounded retry campaign."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"


class StopReason(StrEnum):
    """Explicit stop/termination reasons recorded in the persistent ledger."""

    BUDGET_ATTEMPTS_EXHAUSTED = "BUDGET_ATTEMPTS_EXHAUSTED"
    BUDGET_TIME_EXHAUSTED = "BUDGET_TIME_EXHAUSTED"
    BUDGET_COST_EXHAUSTED = "BUDGET_COST_EXHAUSTED"
    NO_GAIN_PLATEAU = "NO_GAIN_PLATEAU"
    TARGET_REACHED = "TARGET_REACHED"
    USER_CANCELLED = "USER_CANCELLED"
    METHOD_DISALLOWED = "METHOD_DISALLOWED"
    HOLDOUT_SELECTION_BLOCKED = "HOLDOUT_SELECTION_BLOCKED"


TERMINAL_STATES: frozenset[CampaignState] = frozenset({
    CampaignState.STOPPED,
    CampaignState.COMPLETED,
})

BUDGET_EXHAUSTION_STOP_REASONS: frozenset[StopReason] = frozenset({
    StopReason.BUDGET_ATTEMPTS_EXHAUSTED,
    StopReason.BUDGET_TIME_EXHAUSTED,
    StopReason.BUDGET_COST_EXHAUSTED,
})

_EXECUTED_STATUSES: frozenset[str] = frozenset({"succeeded", "failed"})
_VALID_ATTEMPT_STATUSES: frozenset[str] = frozenset({"succeeded", "failed", "blocked"})

_ALLOWED_TRANSITIONS: dict[CampaignState, frozenset[CampaignState]] = {
    CampaignState.PENDING: frozenset({
        CampaignState.PENDING,
        CampaignState.RUNNING,
        CampaignState.STOPPED,
        CampaignState.COMPLETED,
    }),
    CampaignState.RUNNING: frozenset({
        CampaignState.RUNNING,
        CampaignState.STOPPED,
        CampaignState.COMPLETED,
    }),
    CampaignState.STOPPED: frozenset({
        CampaignState.STOPPED,
        CampaignState.PENDING,  # Only via explicit human-approved budget increase on exhaustion.
    }),
    CampaignState.COMPLETED: frozenset({
        CampaignState.COMPLETED,
    }),
}


class BoundedRetryError(RuntimeError):
    """Base structured error for bounded retry violations."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class MethodNotPermittedError(BoundedRetryError):
    """Raised when a trial requests a method outside the campaign allowlist."""

    def __init__(self, message: str, *, method_id: str | None = None) -> None:
        super().__init__("method_not_permitted", message)
        self.method_id = method_id


class HoldoutSelectionBlockedError(BoundedRetryError):
    """Raised when holdout/closed-eval or non-validation splits are used for selection."""

    def __init__(self, message: str, *, eval_split: str | None = None) -> None:
        super().__init__("holdout_selection_blocked", message)
        self.eval_split = eval_split


class BudgetIncreaseForbiddenError(BoundedRetryError):
    """Raised when budget increase lacks valid non-MCP human approval matching campaign digest."""

    def __init__(self, message: str) -> None:
        super().__init__("budget_increase_forbidden", message)


class CampaignStoppedError(BoundedRetryError):
    """Raised when an attempt is submitted to a stopped, completed, or exhausted campaign."""

    def __init__(self, message: str, *, stop_reason: StopReason | None = None) -> None:
        super().__init__("campaign_stopped", message)
        self.stop_reason = stop_reason


class LedgerIntegrityError(BoundedRetryError):
    """Raised when a persisted campaign ledger is malformed or fails validation."""

    def __init__(self, message: str) -> None:
        super().__init__("ledger_integrity_error", message)


def _reject_json_constant(value: str) -> Any:
    raise LedgerIntegrityError(f"Non-finite JSON constant rejected: {value}")


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_hex(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _validate_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer (bool rejected)")
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer (bool rejected)")
    return value


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive finite number (bool rejected)")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _validate_non_negative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a non-negative finite number (bool rejected)")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return result


def _validate_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number (bool rejected)")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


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


def _normalize_method_set(values: Sequence[str] | frozenset[str] | set[str], name: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a collection of method identifiers, not a string")
    normalized: set[str] = set()
    for item in values:
        normalized.add(_validate_safe_token(item, name, _SAFE_METHOD_RE))
    return frozenset(normalized)


def _normalize_split(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().lower()


def _truncate_error(text: str) -> str:
    cleaned = text.replace("\x00", " ").strip()
    if len(cleaned) > _MAX_ERROR_CHARS:
        return f"{cleaned[: _MAX_ERROR_CHARS - 3]}..."
    return cleaned


def _check_no_link_path(path: Path) -> None:
    try:
        meta = path.lstat()
    except FileNotFoundError:
        return
    if is_link_metadata(meta):
        raise ValueError("Symlinks and reparse points are forbidden in bounded retry ledger paths")


def _safe_dir_and_paths(workspace: Path, campaign_id: str) -> tuple[Path, Path, Path]:
    base_dir = workspace.joinpath(*BOUNDED_RETRY_DIR_PARTS)
    # Check existing components before creating anything.
    current = base_dir
    while True:
        _check_no_link_path(current)
        if current == workspace or current == current.parent:
            break
        current = current.parent
    base_dir.mkdir(parents=True, exist_ok=True)
    reject_link_ancestors(base_dir)
    ledger_path = base_dir / f"{campaign_id}.json"
    lock_path = base_dir / f"{campaign_id}.lock"
    _check_no_link_path(ledger_path)
    _check_no_link_path(lock_path)
    return base_dir, ledger_path, lock_path


@dataclass(frozen=True)
class RetryBudget:
    """Immutable resource limits enforced on every bounded retry attempt."""

    max_attempts: int
    max_wall_seconds: float
    max_cost_units: float
    max_no_gain_streak: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_attempts", _validate_positive_int(self.max_attempts, "max_attempts"))
        object.__setattr__(
            self,
            "max_wall_seconds",
            _validate_positive_finite(self.max_wall_seconds, "max_wall_seconds"),
        )
        object.__setattr__(
            self,
            "max_cost_units",
            _validate_positive_finite(self.max_cost_units, "max_cost_units"),
        )
        object.__setattr__(
            self,
            "max_no_gain_streak",
            _validate_positive_int(self.max_no_gain_streak, "max_no_gain_streak"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "max_wall_seconds": self.max_wall_seconds,
            "max_cost_units": self.max_cost_units,
            "max_no_gain_streak": self.max_no_gain_streak,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RetryBudget:
        if not isinstance(raw, Mapping):
            raise LedgerIntegrityError("budget must be a JSON object")
        try:
            return cls(
                max_attempts=raw["max_attempts"],
                max_wall_seconds=raw["max_wall_seconds"],
                max_cost_units=raw["max_cost_units"],
                max_no_gain_streak=raw["max_no_gain_streak"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError(f"Invalid persisted RetryBudget: {exc}") from exc


@dataclass(frozen=True)
class BudgetIncreaseApproval:
    """Explicit non-MCP human approval required to raise a campaign's retry budget."""

    actor_kind: str
    approver_id: str
    campaign_digest: str
    reason: str
    approved_at: str = field(default_factory=utc_now_iso)

    def validate_for(self, expected_digest: str) -> None:
        if not isinstance(self.actor_kind, str):
            raise BudgetIncreaseForbiddenError("actor_kind must be a string identifying a human approver")
        normalized_actor = self.actor_kind.strip().lower()
        if not normalized_actor or normalized_actor in _NON_HUMAN_ACTOR_KINDS or normalized_actor != "human":
            raise BudgetIncreaseForbiddenError(
                f"Budget increases are forbidden for actor_kind={self.actor_kind!r}; explicit human approval required"
            )
        try:
            _validate_non_empty_text(self.approver_id, "approver_id", max_chars=128)
            _validate_non_empty_text(self.reason, "reason", max_chars=512)
        except (TypeError, ValueError) as exc:
            raise BudgetIncreaseForbiddenError(str(exc)) from exc
        if not isinstance(self.campaign_digest, str) or not self.campaign_digest.strip():
            raise BudgetIncreaseForbiddenError("campaign_digest is required for human budget approval")
        if not hmac.compare_digest(self.campaign_digest.strip().lower(), expected_digest.lower()):
            raise BudgetIncreaseForbiddenError(
                "Approval campaign_digest does not match the current campaign state"
            )


@dataclass(frozen=True)
class AttemptRequest:
    """Immutable trial input passed to the caller-supplied executor callback."""

    campaign_id: str
    project_id: str
    attempt_id: str
    idempotency_key: str
    method_id: str
    eval_split: str
    attempt_number: int
    remaining_attempts: int
    remaining_wall_seconds: float
    remaining_cost_units: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AttemptOutcome:
    """Result returned by a trial executor callback."""

    score: float | None
    cost_units: float = 0.0
    elapsed_seconds: float | None = None
    eval_split: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AttemptRecord:
    """Immutable append-only ledger record for a single trial or blocked attempt."""

    attempt_id: str
    idempotency_key: str
    method_id: str
    eval_split: str
    score: float | None
    cost_units: float
    elapsed_seconds: float
    status: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    recorded_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "idempotency_key": self.idempotency_key,
            "method_id": self.method_id,
            "eval_split": self.eval_split,
            "score": self.score,
            "cost_units": self.cost_units,
            "elapsed_seconds": self.elapsed_seconds,
            "status": self.status,
            "error": self.error,
            "metadata": copy.deepcopy(self.metadata),
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> AttemptRecord:
        if not isinstance(raw, Mapping):
            raise LedgerIntegrityError("attempt entry must be a JSON object")
        try:
            status = raw["status"]
            if status not in _VALID_ATTEMPT_STATUSES:
                raise ValueError(f"Unsupported attempt status: {status!r}")
            score_raw = raw.get("score")
            score = None if score_raw is None else _validate_finite(score_raw, "score")
            error_raw = raw.get("error")
            if error_raw is not None and not isinstance(error_raw, str):
                raise ValueError("error must be a string or null")
            return cls(
                attempt_id=_validate_safe_token(raw["attempt_id"], "attempt_id", _SAFE_ID_RE),
                idempotency_key=_validate_safe_token(raw["idempotency_key"], "idempotency_key", _SAFE_KEY_RE),
                method_id=str(raw["method_id"]),
                eval_split=str(raw["eval_split"]),
                score=score,
                cost_units=_validate_non_negative_finite(raw["cost_units"], "cost_units"),
                elapsed_seconds=_validate_non_negative_finite(raw["elapsed_seconds"], "elapsed_seconds"),
                status=status,
                error=error_raw,
                metadata=_sanitize_metadata(raw.get("metadata")),
                recorded_at=_validate_non_empty_text(raw["recorded_at"], "recorded_at", max_chars=64),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError(f"Invalid persisted AttemptRecord: {exc}") from exc


@dataclass(frozen=True)
class BestCandidate:
    """Best candidate selected solely from permitted validation splits."""

    attempt_id: str
    idempotency_key: str
    method_id: str
    eval_split: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "idempotency_key": self.idempotency_key,
            "method_id": self.method_id,
            "eval_split": self.eval_split,
            "score": self.score,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BestCandidate:
        if not isinstance(raw, Mapping):
            raise LedgerIntegrityError("best_candidate must be a JSON object")
        try:
            eval_split = _normalize_split(raw["eval_split"])
            if eval_split in FORBIDDEN_SELECTION_SPLITS or eval_split not in PERMITTED_SELECTION_SPLITS:
                raise ValueError(f"Forbidden eval_split in best_candidate: {eval_split!r}")
            return cls(
                attempt_id=_validate_safe_token(raw["attempt_id"], "attempt_id", _SAFE_ID_RE),
                idempotency_key=_validate_safe_token(raw["idempotency_key"], "idempotency_key", _SAFE_KEY_RE),
                method_id=_validate_safe_token(raw["method_id"], "method_id", _SAFE_METHOD_RE),
                eval_split=eval_split,
                score=_validate_finite(raw["score"], "score"),
                metadata=_sanitize_metadata(raw.get("metadata")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError(f"Invalid persisted BestCandidate: {exc}") from exc


@dataclass(frozen=True)
class BudgetChangeRecord:
    """Append-only audit record for an explicit human-approved budget increase."""

    approver_id: str
    actor_kind: str
    reason: str
    previous_budget: dict[str, Any]
    new_budget: dict[str, Any]
    previous_campaign_digest: str
    approved_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "approver_id": self.approver_id,
            "actor_kind": self.actor_kind,
            "reason": self.reason,
            "previous_budget": dict(self.previous_budget),
            "new_budget": dict(self.new_budget),
            "previous_campaign_digest": self.previous_campaign_digest,
            "approved_at": self.approved_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BudgetChangeRecord:
        if not isinstance(raw, Mapping):
            raise LedgerIntegrityError("budget_changes entry must be a JSON object")
        try:
            return cls(
                approver_id=_validate_non_empty_text(raw["approver_id"], "approver_id", max_chars=128),
                actor_kind=_validate_non_empty_text(raw["actor_kind"], "actor_kind", max_chars=32),
                reason=_validate_non_empty_text(raw["reason"], "reason", max_chars=512),
                previous_budget=RetryBudget.from_dict(raw["previous_budget"]).to_dict(),
                new_budget=RetryBudget.from_dict(raw["new_budget"]).to_dict(),
                previous_campaign_digest=_validate_non_empty_text(
                    raw["previous_campaign_digest"],
                    "previous_campaign_digest",
                    max_chars=128,
                ),
                approved_at=_validate_non_empty_text(raw["approved_at"], "approved_at", max_chars=64),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError(f"Invalid persisted BudgetChangeRecord: {exc}") from exc


@dataclass(frozen=True)
class AttemptResult:
    """Return value from ``BoundedRetryCampaign.run_attempt``."""

    record: AttemptRecord
    replayed: bool
    state: CampaignState
    stop_reason: StopReason | None
    best_candidate: BestCandidate | None
    remaining_attempts: int
    remaining_wall_seconds: float
    remaining_cost_units: float


ExecutorFn = Callable[[AttemptRequest], AttemptOutcome | Mapping[str, Any]]


def _coerce_outcome(raw: AttemptOutcome | Mapping[str, Any]) -> AttemptOutcome:
    if isinstance(raw, AttemptOutcome):
        return raw
    if isinstance(raw, Mapping):
        return AttemptOutcome(
            score=raw.get("score"),
            cost_units=raw.get("cost_units", 0.0),
            elapsed_seconds=raw.get("elapsed_seconds"),
            eval_split=raw.get("eval_split"),
            error=raw.get("error"),
            metadata=_sanitize_metadata(raw.get("metadata")),
        )
    raise ValueError("executor must return AttemptOutcome or a mapping")


class BoundedRetryCampaign:
    """Persistent, fail-closed Level B bounded retry loop controller."""

    def __init__(
        self,
        *,
        workspace: Path,
        project_id: str,
        campaign_id: str,
        budget: RetryBudget,
        permitted_methods: tuple[str, ...],
        blocked_methods: frozenset[str],
        experimental_methods: frozenset[str],
        unapproved_methods: frozenset[str],
        higher_is_better: bool,
        min_delta: float,
        target_score: float | None,
        state: CampaignState,
        stop_reason: StopReason | None,
        attempts_used: int,
        elapsed_seconds: float,
        cost_units_used: float,
        no_gain_streak: int,
        best_candidate: BestCandidate | None,
        attempts: list[AttemptRecord],
        budget_changes: list[BudgetChangeRecord],
        post_selection_holdout_report: dict[str, Any] | None,
        created_at: str,
        updated_at: str,
    ) -> None:
        self._lock = threading.RLock()
        self._workspace = workspace
        self._project_id = project_id
        self._campaign_id = campaign_id
        self._budget = budget
        self._permitted_methods = permitted_methods
        self._blocked_methods = blocked_methods
        self._experimental_methods = experimental_methods
        self._unapproved_methods = unapproved_methods
        self._higher_is_better = higher_is_better
        self._min_delta = min_delta
        self._target_score = target_score
        self._state = state
        self._stop_reason = stop_reason
        self._attempts_used = attempts_used
        self._elapsed_seconds = elapsed_seconds
        self._cost_units_used = cost_units_used
        self._no_gain_streak = no_gain_streak
        self._best_candidate = best_candidate
        self._attempts = attempts
        self._budget_changes = budget_changes
        self._post_selection_holdout_report = post_selection_holdout_report
        self._created_at = created_at
        self._updated_at = updated_at

    @classmethod
    def create(
        cls,
        workspace: str | Path,
        *,
        project_id: str,
        campaign_id: str,
        budget: RetryBudget,
        permitted_methods: Sequence[str],
        blocked_methods: Sequence[str] | frozenset[str] = (),
        experimental_methods: Sequence[str] | frozenset[str] = (),
        unapproved_methods: Sequence[str] | frozenset[str] = (),
        higher_is_better: bool = True,
        min_delta: float = 0.0,
        target_score: float | None = None,
    ) -> BoundedRetryCampaign:
        """Create and atomically persist a new bounded retry campaign."""
        identity = verify_project_target(
            workspace,
            expected_project_id=project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        assert identity.project_id is not None
        root = Path(workspace).resolve(strict=True)
        clean_campaign_id = _validate_safe_token(campaign_id, "campaign_id", _SAFE_ID_RE)
        if not isinstance(budget, RetryBudget):
            raise TypeError("budget must be a RetryBudget instance")
        if isinstance(permitted_methods, (str, bytes)):
            raise TypeError("permitted_methods must be a sequence of method identifiers")
        deduped_permitted: list[str] = []
        seen: set[str] = set()
        for item in permitted_methods:
            method = _validate_safe_token(item, "permitted_methods", _SAFE_METHOD_RE)
            if method not in seen:
                seen.add(method)
                deduped_permitted.append(method)
        if not deduped_permitted:
            raise ValueError("permitted_methods must contain at least one method")

        blocked_set = _normalize_method_set(blocked_methods, "blocked_methods")
        experimental_set = _normalize_method_set(experimental_methods, "experimental_methods")
        unapproved_set = _normalize_method_set(unapproved_methods, "unapproved_methods")
        all_denied = DEFAULT_BLOCKED_METHODS | blocked_set | experimental_set | unapproved_set
        overlap = sorted(seen & all_denied)
        if overlap:
            raise MethodNotPermittedError(
                f"permitted_methods overlaps blocked/experimental/unapproved methods: {overlap}",
                method_id=overlap[0],
            )

        if type(higher_is_better) is not bool:
            raise ValueError("higher_is_better must be a bool")
        clean_min_delta = _validate_non_negative_finite(min_delta, "min_delta")
        clean_target = None if target_score is None else _validate_finite(target_score, "target_score")
        now = utc_now_iso()

        campaign = cls(
            workspace=root,
            project_id=identity.project_id,
            campaign_id=clean_campaign_id,
            budget=budget,
            permitted_methods=tuple(deduped_permitted),
            blocked_methods=blocked_set,
            experimental_methods=experimental_set,
            unapproved_methods=unapproved_set,
            higher_is_better=higher_is_better,
            min_delta=clean_min_delta,
            target_score=clean_target,
            state=CampaignState.PENDING,
            stop_reason=None,
            attempts_used=0,
            elapsed_seconds=0.0,
            cost_units_used=0.0,
            no_gain_streak=0,
            best_candidate=None,
            attempts=[],
            budget_changes=[],
            post_selection_holdout_report=None,
            created_at=now,
            updated_at=now,
        )
        _base_dir, ledger_path, lock_path = _safe_dir_and_paths(root, clean_campaign_id)
        with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
            _check_no_link_path(ledger_path)
            if ledger_path.exists():
                raise FileExistsError(f"Bounded retry campaign already exists: {clean_campaign_id}")
            campaign._persist_unlocked(ledger_path)
        return campaign

    @classmethod
    def load(
        cls,
        workspace: str | Path,
        *,
        project_id: str,
        campaign_id: str,
    ) -> BoundedRetryCampaign:
        """Load and validate an existing campaign ledger scoped to ``project_id``."""
        identity = verify_project_target(
            workspace,
            expected_project_id=project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        assert identity.project_id is not None
        root = Path(workspace).resolve(strict=True)
        clean_campaign_id = _validate_safe_token(campaign_id, "campaign_id", _SAFE_ID_RE)
        ledger_path = root.joinpath(*BOUNDED_RETRY_DIR_PARTS, f"{clean_campaign_id}.json")
        lock_path = root.joinpath(*BOUNDED_RETRY_DIR_PARTS, f"{clean_campaign_id}.lock")
        reject_link_ancestors(root)
        _check_no_link_path(ledger_path.parent)
        _check_no_link_path(ledger_path)
        _check_no_link_path(lock_path)
        if not ledger_path.exists():
            raise FileNotFoundError(f"Bounded retry campaign not found: {clean_campaign_id}")
        with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
            return cls._load_unlocked(root, identity.project_id, clean_campaign_id, ledger_path)

    @classmethod
    def _load_unlocked(
        cls,
        root: Path,
        expected_project_id: str,
        expected_campaign_id: str,
        ledger_path: Path,
    ) -> BoundedRetryCampaign:
        reject_link_ancestors(ledger_path)
        with open_artifact_file(ledger_path) as handle:
            raw_text = handle.read().decode("utf-8")
        try:
            raw = json.loads(raw_text, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise LedgerIntegrityError(f"Malformed bounded retry ledger JSON: {exc}") from exc
        if not isinstance(raw, Mapping):
            raise LedgerIntegrityError("Ledger root must be a JSON object")
        if raw.get("schema_version") != BOUNDED_RETRY_SCHEMA_VERSION:
            raise LedgerIntegrityError(
                f"Unsupported ledger schema_version: {raw.get('schema_version')!r}"
            )
        persisted_project_id = raw.get("project_id")
        if persisted_project_id != expected_project_id:
            raise ProjectGateError(
                "project_mismatch",
                "Persisted campaign ledger belongs to a different project.",
                expected_project_id=expected_project_id,
                actual_project_id=persisted_project_id if isinstance(persisted_project_id, str) else None,
            )
        if raw.get("campaign_id") != expected_campaign_id:
            raise LedgerIntegrityError(
                f"Persisted campaign_id {raw.get('campaign_id')!r} does not match {expected_campaign_id!r}"
            )
        try:
            state = CampaignState(raw["state"])
            stop_raw = raw.get("stop_reason")
            stop_reason = None if stop_raw is None else StopReason(stop_raw)
            budget = RetryBudget.from_dict(raw["budget"])
            permitted = tuple(
                _validate_safe_token(item, "permitted_methods", _SAFE_METHOD_RE)
                for item in raw["permitted_methods"]
            )
            if not permitted:
                raise ValueError("permitted_methods must be non-empty")
            blocked_set = _normalize_method_set(raw.get("blocked_methods", ()), "blocked_methods")
            experimental_set = _normalize_method_set(
                raw.get("experimental_methods", ()),
                "experimental_methods",
            )
            unapproved_set = _normalize_method_set(raw.get("unapproved_methods", ()), "unapproved_methods")
            higher_is_better = raw["higher_is_better"]
            if type(higher_is_better) is not bool:
                raise ValueError("higher_is_better must be a bool")
            min_delta = _validate_non_negative_finite(raw.get("min_delta", 0.0), "min_delta")
            target_raw = raw.get("target_score")
            target_score = None if target_raw is None else _validate_finite(target_raw, "target_score")
            attempts_used = _validate_non_negative_int(raw["attempts_used"], "attempts_used")
            elapsed_seconds = _validate_non_negative_finite(raw["elapsed_seconds"], "elapsed_seconds")
            cost_units_used = _validate_non_negative_finite(raw["cost_units_used"], "cost_units_used")
            no_gain_streak = _validate_non_negative_int(raw["no_gain_streak"], "no_gain_streak")
            best_raw = raw.get("best_candidate")
            best_candidate = None if best_raw is None else BestCandidate.from_dict(best_raw)
            attempts_raw = raw.get("attempts")
            if not isinstance(attempts_raw, list):
                raise TypeError("attempts must be a list")
            attempts = [AttemptRecord.from_dict(entry) for entry in attempts_raw]
            changes_raw = raw.get("budget_changes", [])
            if not isinstance(changes_raw, list):
                raise TypeError("budget_changes must be a list")
            budget_changes = [BudgetChangeRecord.from_dict(entry) for entry in changes_raw]
            holdout_raw = raw.get("post_selection_holdout_report")
            if holdout_raw is not None and not isinstance(holdout_raw, Mapping):
                raise ValueError("post_selection_holdout_report must be a JSON object or null")
            holdout_report = copy.deepcopy(dict(holdout_raw)) if holdout_raw is not None else None
            created_at = _validate_non_empty_text(raw["created_at"], "created_at", max_chars=64)
            updated_at = _validate_non_empty_text(raw["updated_at"], "updated_at", max_chars=64)
        except (KeyError, ValueError, TypeError) as exc:
            raise LedgerIntegrityError(f"Invalid persisted campaign ledger: {exc}") from exc

        return cls(
            workspace=root,
            project_id=expected_project_id,
            campaign_id=expected_campaign_id,
            budget=budget,
            permitted_methods=permitted,
            blocked_methods=blocked_set,
            experimental_methods=experimental_set,
            unapproved_methods=unapproved_set,
            higher_is_better=higher_is_better,
            min_delta=min_delta,
            target_score=target_score,
            state=state,
            stop_reason=stop_reason,
            attempts_used=attempts_used,
            elapsed_seconds=elapsed_seconds,
            cost_units_used=cost_units_used,
            no_gain_streak=no_gain_streak,
            best_candidate=best_candidate,
            attempts=attempts,
            budget_changes=budget_changes,
            post_selection_holdout_report=holdout_report,
            created_at=created_at,
            updated_at=updated_at,
        )

    def _copy_state_from(self, other: BoundedRetryCampaign) -> None:
        self._budget = other._budget
        self._permitted_methods = other._permitted_methods
        self._blocked_methods = other._blocked_methods
        self._experimental_methods = other._experimental_methods
        self._unapproved_methods = other._unapproved_methods
        self._higher_is_better = other._higher_is_better
        self._min_delta = other._min_delta
        self._target_score = other._target_score
        self._state = other._state
        self._stop_reason = other._stop_reason
        self._attempts_used = other._attempts_used
        self._elapsed_seconds = other._elapsed_seconds
        self._cost_units_used = other._cost_units_used
        self._no_gain_streak = other._no_gain_streak
        self._best_candidate = other._best_candidate
        self._attempts = other._attempts
        self._budget_changes = other._budget_changes
        self._post_selection_holdout_report = other._post_selection_holdout_report
        self._created_at = other._created_at
        self._updated_at = other._updated_at

    @property
    def project_id(self) -> str:
        return self._project_id

    @property
    def campaign_id(self) -> str:
        return self._campaign_id

    @property
    def ledger_path(self) -> Path:
        return self._workspace.joinpath(*BOUNDED_RETRY_DIR_PARTS, f"{self._campaign_id}.json")

    @property
    def budget(self) -> RetryBudget:
        return self._budget

    @property
    def permitted_methods(self) -> tuple[str, ...]:
        return self._permitted_methods

    @property
    def state(self) -> CampaignState:
        return self._state

    @property
    def stop_reason(self) -> StopReason | None:
        return self._stop_reason

    @property
    def attempts_used(self) -> int:
        return self._attempts_used

    @property
    def elapsed_seconds(self) -> float:
        return self._elapsed_seconds

    @property
    def cost_units_used(self) -> float:
        return self._cost_units_used

    @property
    def no_gain_streak(self) -> int:
        return self._no_gain_streak

    @property
    def remaining_attempts(self) -> int:
        return max(0, self._budget.max_attempts - self._attempts_used)

    @property
    def remaining_wall_seconds(self) -> float:
        return max(0.0, self._budget.max_wall_seconds - self._elapsed_seconds)

    @property
    def remaining_cost_units(self) -> float:
        return max(0.0, self._budget.max_cost_units - self._cost_units_used)

    @property
    def best_candidate(self) -> BestCandidate | None:
        return self._best_candidate

    @property
    def attempts(self) -> tuple[AttemptRecord, ...]:
        return tuple(self._attempts)

    @property
    def budget_changes(self) -> tuple[BudgetChangeRecord, ...]:
        return tuple(self._budget_changes)

    @property
    def post_selection_holdout_report(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._post_selection_holdout_report)

    @property
    def campaign_digest(self) -> str:
        """Deterministic digest binding human budget approvals to this exact campaign state."""
        return _sha256_hex({
            "schema_version": BOUNDED_RETRY_SCHEMA_VERSION,
            "campaign_id": self._campaign_id,
            "project_id": self._project_id,
            "budget": self._budget.to_dict(),
            "permitted_methods": list(self._permitted_methods),
            "blocked_methods": sorted(self._blocked_methods),
            "experimental_methods": sorted(self._experimental_methods),
            "unapproved_methods": sorted(self._unapproved_methods),
            "higher_is_better": self._higher_is_better,
            "min_delta": self._min_delta,
            "target_score": self._target_score,
            "state": self._state.value,
            "stop_reason": self._stop_reason.value if self._stop_reason is not None else None,
            "attempts_used": self._attempts_used,
            "elapsed_seconds": self._elapsed_seconds,
            "cost_units_used": self._cost_units_used,
        })

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable deep copy of the campaign ledger state."""
        with self._lock:
            return {
                "schema_version": BOUNDED_RETRY_SCHEMA_VERSION,
                "campaign_id": self._campaign_id,
                "project_id": self._project_id,
                "state": self._state.value,
                "stop_reason": self._stop_reason.value if self._stop_reason is not None else None,
                "budget": self._budget.to_dict(),
                "permitted_methods": list(self._permitted_methods),
                "blocked_methods": sorted(self._blocked_methods),
                "experimental_methods": sorted(self._experimental_methods),
                "unapproved_methods": sorted(self._unapproved_methods),
                "higher_is_better": self._higher_is_better,
                "min_delta": self._min_delta,
                "target_score": self._target_score,
                "attempts_used": self._attempts_used,
                "elapsed_seconds": self._elapsed_seconds,
                "cost_units_used": self._cost_units_used,
                "no_gain_streak": self._no_gain_streak,
                "best_candidate": self._best_candidate.to_dict() if self._best_candidate is not None else None,
                "attempts": [entry.to_dict() for entry in self._attempts],
                "budget_changes": [entry.to_dict() for entry in self._budget_changes],
                "post_selection_holdout_report": copy.deepcopy(self._post_selection_holdout_report),
                "created_at": self._created_at,
                "updated_at": self._updated_at,
            }

    def reload(self) -> None:
        """Refresh in-memory state from the persisted ledger."""
        with self._lock:
            verify_project_target(
                self._workspace,
                expected_project_id=self._project_id,
                require_expected=True,
                require_persisted_identity=True,
            )
            _base_dir, ledger_path, lock_path = _safe_dir_and_paths(self._workspace, self._campaign_id)
            with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
                fresh = self._load_unlocked(
                    self._workspace,
                    self._project_id,
                    self._campaign_id,
                    ledger_path,
                )
                self._copy_state_from(fresh)

    def _transition(self, target: CampaignState, stop_reason: StopReason | None = None) -> None:
        if target not in _ALLOWED_TRANSITIONS[self._state]:
            raise BoundedRetryError(
                "invalid_state_transition",
                f"Illegal campaign state transition: {self._state.value} -> {target.value}",
            )
        self._state = target
        self._stop_reason = stop_reason

    def _persist_unlocked(self, ledger_path: Path) -> None:
        verify_project_target(
            self._workspace,
            expected_project_id=self._project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        reject_link_ancestors(ledger_path.parent)
        _check_no_link_path(ledger_path)
        self._updated_at = utc_now_iso()
        payload = json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        atomic_write_text(ledger_path, payload)

    def _next_attempt_id(self) -> str:
        return f"att-{len(self._attempts) + 1:04d}"

    def _find_executed_attempt(self, idempotency_key: str) -> AttemptRecord | None:
        for record in self._attempts:
            if record.idempotency_key == idempotency_key and record.status in _EXECUTED_STATUSES:
                return record
        return None

    def _is_method_allowed(self, method_id: str) -> tuple[bool, str | None]:
        try:
            cleaned = _validate_safe_token(method_id, "method_id", _SAFE_METHOD_RE)
        except (TypeError, ValueError) as exc:
            return False, str(exc)
        if cleaned in DEFAULT_BLOCKED_METHODS:
            return False, f"Method {cleaned!r} is globally blocked"
        if cleaned in self._blocked_methods:
            return False, f"Method {cleaned!r} is in blocked_methods"
        if cleaned in self._experimental_methods:
            return False, f"Method {cleaned!r} is marked experimental and not approved"
        if cleaned in self._unapproved_methods:
            return False, f"Method {cleaned!r} is marked unapproved"
        if cleaned not in self._permitted_methods:
            return False, f"Method {cleaned!r} is not in permitted_methods allowlist"
        return True, None

    def _check_exhausted_reason(self) -> StopReason | None:
        if self._attempts_used >= self._budget.max_attempts:
            return StopReason.BUDGET_ATTEMPTS_EXHAUSTED
        if self._elapsed_seconds >= self._budget.max_wall_seconds:
            return StopReason.BUDGET_TIME_EXHAUSTED
        if self._cost_units_used >= self._budget.max_cost_units:
            return StopReason.BUDGET_COST_EXHAUSTED
        if self._no_gain_streak >= self._budget.max_no_gain_streak:
            return StopReason.NO_GAIN_PLATEAU
        return None

    def _is_improvement(self, score: float) -> bool:
        if self._best_candidate is None:
            return True
        if self._higher_is_better:
            return (score - self._best_candidate.score) > self._min_delta
        return (self._best_candidate.score - score) > self._min_delta

    def _is_target_reached(self, score: float) -> bool:
        if self._target_score is None:
            return False
        if self._higher_is_better:
            return score >= self._target_score
        return score <= self._target_score

    def _make_result(self, record: AttemptRecord, *, replayed: bool) -> AttemptResult:
        return AttemptResult(
            record=record,
            replayed=replayed,
            state=self._state,
            stop_reason=self._stop_reason,
            best_candidate=self._best_candidate,
            remaining_attempts=self.remaining_attempts,
            remaining_wall_seconds=self.remaining_wall_seconds,
            remaining_cost_units=self.remaining_cost_units,
        )

    def _block_and_stop(
        self,
        *,
        ledger_path: Path,
        idempotency_key: str,
        method_id: str,
        eval_split: str,
        stop_reason: StopReason,
        error_message: str,
        metadata: dict[str, Any],
    ) -> None:
        record = AttemptRecord(
            attempt_id=self._next_attempt_id(),
            idempotency_key=idempotency_key,
            method_id=method_id,
            eval_split=eval_split,
            score=None,
            cost_units=0.0,
            elapsed_seconds=0.0,
            status="blocked",
            error=_truncate_error(error_message),
            metadata=metadata,
        )
        self._attempts.append(record)
        self._transition(CampaignState.STOPPED, stop_reason)
        self._persist_unlocked(ledger_path)

    def run_attempt(
        self,
        *,
        idempotency_key: str,
        method_id: str,
        eval_split: str,
        executor: ExecutorFn,
        metadata: Mapping[str, Any] | None = None,
    ) -> AttemptResult:
        """Execute a single bounded trial, enforcing allowlist, split, budget, and idempotency."""
        clean_key = _validate_safe_token(idempotency_key, "idempotency_key", _SAFE_KEY_RE)
        clean_metadata = _sanitize_metadata(metadata)
        normalized_split = _normalize_split(eval_split)
        raw_method_label = method_id.strip() if isinstance(method_id, str) else repr(method_id)

        with self._lock:
            verify_project_target(
                self._workspace,
                expected_project_id=self._project_id,
                require_expected=True,
                require_persisted_identity=True,
            )
            _base_dir, ledger_path, lock_path = _safe_dir_and_paths(self._workspace, self._campaign_id)
            with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
                fresh = self._load_unlocked(
                    self._workspace,
                    self._project_id,
                    self._campaign_id,
                    ledger_path,
                )
                self._copy_state_from(fresh)

                # Never allow holdout/closed-eval splits even on idempotency replay probes.
                if normalized_split in FORBIDDEN_SELECTION_SPLITS:
                    msg = f"Selection on forbidden split {normalized_split!r} is blocked"
                    if self._state not in TERMINAL_STATES:
                        self._block_and_stop(
                            ledger_path=ledger_path,
                            idempotency_key=clean_key,
                            method_id=raw_method_label,
                            eval_split=normalized_split,
                            stop_reason=StopReason.HOLDOUT_SELECTION_BLOCKED,
                            error_message=msg,
                            metadata=clean_metadata,
                        )
                    raise HoldoutSelectionBlockedError(msg, eval_split=normalized_split)

                # Check idempotency BEFORE terminal/budget checks so completed attempts replay safely.
                existing = self._find_executed_attempt(clean_key)
                if existing is not None:
                    if existing.method_id != raw_method_label or existing.eval_split != normalized_split:
                        raise BoundedRetryError(
                            "idempotency_conflict",
                            f"Idempotency key {clean_key!r} already bound to different method or eval_split",
                        )
                    return self._make_result(existing, replayed=True)

                if self._state in TERMINAL_STATES:
                    raise CampaignStoppedError(
                        f"Campaign {self._campaign_id!r} is {self._state.value} "
                        f"({self._stop_reason.value if self._stop_reason else 'none'})",
                        stop_reason=self._stop_reason,
                    )

                exhausted = self._check_exhausted_reason()
                if exhausted is not None:
                    self._transition(CampaignState.STOPPED, exhausted)
                    self._persist_unlocked(ledger_path)
                    raise CampaignStoppedError(
                        f"Campaign {self._campaign_id!r} stopped due to {exhausted.value}",
                        stop_reason=exhausted,
                    )

                if normalized_split not in PERMITTED_SELECTION_SPLITS:
                    msg = (
                        f"Selection split {normalized_split!r} is not permitted; "
                        f"allowed splits: {sorted(PERMITTED_SELECTION_SPLITS)}"
                    )
                    self._block_and_stop(
                        ledger_path=ledger_path,
                        idempotency_key=clean_key,
                        method_id=raw_method_label,
                        eval_split=normalized_split,
                        stop_reason=StopReason.HOLDOUT_SELECTION_BLOCKED,
                        error_message=msg,
                        metadata=clean_metadata,
                    )
                    raise HoldoutSelectionBlockedError(msg, eval_split=normalized_split)

                allowed, method_error = self._is_method_allowed(method_id)
                if not allowed:
                    msg = method_error or f"Method {raw_method_label!r} is not permitted"
                    self._block_and_stop(
                        ledger_path=ledger_path,
                        idempotency_key=clean_key,
                        method_id=raw_method_label,
                        eval_split=normalized_split,
                        stop_reason=StopReason.METHOD_DISALLOWED,
                        error_message=msg,
                        metadata=clean_metadata,
                    )
                    raise MethodNotPermittedError(msg, method_id=raw_method_label)

                clean_method = method_id.strip()
                if self._state == CampaignState.PENDING:
                    self._transition(CampaignState.RUNNING, None)
                    self._persist_unlocked(ledger_path)

                attempt_id = self._next_attempt_id()
                request = AttemptRequest(
                    campaign_id=self._campaign_id,
                    project_id=self._project_id,
                    attempt_id=attempt_id,
                    idempotency_key=clean_key,
                    method_id=clean_method,
                    eval_split=normalized_split,
                    attempt_number=self._attempts_used + 1,
                    remaining_attempts=self.remaining_attempts,
                    remaining_wall_seconds=self.remaining_wall_seconds,
                    remaining_cost_units=self.remaining_cost_units,
                    metadata=copy.deepcopy(clean_metadata),
                )

                started = time.monotonic()
                outcome: AttemptOutcome | None = None
                exec_error: str | None = None
                try:
                    raw_outcome = executor(request)
                    outcome = _coerce_outcome(raw_outcome)
                except Exception as exc:  # noqa: BLE001 - account executor failures within bounded budget
                    exec_error = _truncate_error(f"{type(exc).__name__}: {exc}")
                measured_elapsed = max(0.0, time.monotonic() - started)

                if outcome is not None and outcome.eval_split is not None:
                    returned_split = _normalize_split(outcome.eval_split)
                    if (
                        returned_split in FORBIDDEN_SELECTION_SPLITS
                        or returned_split not in PERMITTED_SELECTION_SPLITS
                        or returned_split != normalized_split
                    ):
                        msg = (
                            f"Executor reported invalid eval_split={returned_split!r} "
                            f"(expected {normalized_split!r})"
                        )
                        self._block_and_stop(
                            ledger_path=ledger_path,
                            idempotency_key=clean_key,
                            method_id=clean_method,
                            eval_split=returned_split,
                            stop_reason=StopReason.HOLDOUT_SELECTION_BLOCKED,
                            error_message=msg,
                            metadata=clean_metadata,
                        )
                        raise HoldoutSelectionBlockedError(msg, eval_split=returned_split)

                delta_cost = 0.0
                delta_elapsed = measured_elapsed
                score: float | None = None
                merged_metadata = dict(clean_metadata)
                status = "failed"
                error_text = exec_error

                if outcome is not None:
                    if outcome.metadata:
                        merged_metadata.update(_sanitize_metadata(outcome.metadata))
                    delta_cost = _validate_non_negative_finite(outcome.cost_units, "outcome.cost_units")
                    if outcome.elapsed_seconds is not None:
                        delta_elapsed = _validate_non_negative_finite(
                            outcome.elapsed_seconds,
                            "outcome.elapsed_seconds",
                        )
                    if outcome.error:
                        status = "failed"
                        error_text = _truncate_error(str(outcome.error))
                        if outcome.score is not None:
                            score = _validate_finite(outcome.score, "outcome.score")
                    elif outcome.score is None:
                        status = "failed"
                        error_text = "Executor returned no score"
                    else:
                        score = _validate_finite(outcome.score, "outcome.score")
                        status = "succeeded"

                self._attempts_used += 1
                self._elapsed_seconds += delta_elapsed
                self._cost_units_used += delta_cost

                record = AttemptRecord(
                    attempt_id=attempt_id,
                    idempotency_key=clean_key,
                    method_id=clean_method,
                    eval_split=normalized_split,
                    score=score,
                    cost_units=delta_cost,
                    elapsed_seconds=delta_elapsed,
                    status=status,
                    error=error_text,
                    metadata=merged_metadata,
                )
                self._attempts.append(record)

                if status == "succeeded" and score is not None:
                    if self._is_improvement(score):
                        self._best_candidate = BestCandidate(
                            attempt_id=attempt_id,
                            idempotency_key=clean_key,
                            method_id=clean_method,
                            eval_split=normalized_split,
                            score=score,
                            metadata=copy.deepcopy(merged_metadata),
                        )
                        self._no_gain_streak = 0
                    else:
                        self._no_gain_streak += 1
                else:
                    self._no_gain_streak += 1

                if status == "succeeded" and score is not None and self._is_target_reached(score):
                    self._transition(CampaignState.COMPLETED, StopReason.TARGET_REACHED)
                else:
                    post_stop = self._check_exhausted_reason()
                    if post_stop is not None:
                        self._transition(CampaignState.STOPPED, post_stop)
                    else:
                        self._transition(CampaignState.RUNNING, None)

                self._persist_unlocked(ledger_path)
                return self._make_result(record, replayed=False)

    def increase_budget(
        self,
        new_budget: RetryBudget,
        *,
        approval: BudgetIncreaseApproval | None,
    ) -> RetryBudget:
        """Raise the campaign budget only with valid non-MCP human approval matching digest."""
        if not isinstance(new_budget, RetryBudget):
            raise TypeError("new_budget must be a RetryBudget instance")

        with self._lock:
            verify_project_target(
                self._workspace,
                expected_project_id=self._project_id,
                require_expected=True,
                require_persisted_identity=True,
            )
            _base_dir, ledger_path, lock_path = _safe_dir_and_paths(self._workspace, self._campaign_id)
            with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
                fresh = self._load_unlocked(
                    self._workspace,
                    self._project_id,
                    self._campaign_id,
                    ledger_path,
                )
                self._copy_state_from(fresh)

                if approval is None or not isinstance(approval, BudgetIncreaseApproval):
                    raise BudgetIncreaseForbiddenError(
                        "Explicit BudgetIncreaseApproval from a human is required"
                    )
                current_digest = self.campaign_digest
                approval.validate_for(current_digest)

                prev = self._budget
                if (
                    new_budget.max_attempts < prev.max_attempts
                    or new_budget.max_wall_seconds < prev.max_wall_seconds
                    or new_budget.max_cost_units < prev.max_cost_units
                    or new_budget.max_no_gain_streak < prev.max_no_gain_streak
                ):
                    raise ValueError("new_budget cannot reduce any existing budget limit")
                if new_budget == prev:
                    raise ValueError("new_budget must strictly increase at least one limit")

                self._budget = new_budget
                self._budget_changes.append(
                    BudgetChangeRecord(
                        approver_id=approval.approver_id.strip(),
                        actor_kind=approval.actor_kind.strip().lower(),
                        reason=approval.reason.strip(),
                        previous_budget=prev.to_dict(),
                        new_budget=new_budget.to_dict(),
                        previous_campaign_digest=current_digest,
                        approved_at=approval.approved_at,
                    )
                )

                # Re-open ONLY if stopped solely due to budget exhaustion and headroom is restored.
                if (
                    self._state == CampaignState.STOPPED
                    and self._stop_reason in BUDGET_EXHAUSTION_STOP_REASONS
                    and self._check_exhausted_reason() is None
                ):
                    self._transition(CampaignState.PENDING, None)

                self._persist_unlocked(ledger_path)
                return self._budget

    def cancel(self, reason: str = "user_cancelled", *, cancelled_by: str = "") -> StopReason | None:
        """Explicitly cancel the campaign and persist ``USER_CANCELLED``."""
        _validate_non_empty_text(reason, "reason", max_chars=256)
        if cancelled_by:
            _validate_non_empty_text(cancelled_by, "cancelled_by", max_chars=128)
        with self._lock:
            verify_project_target(
                self._workspace,
                expected_project_id=self._project_id,
                require_expected=True,
                require_persisted_identity=True,
            )
            _base_dir, ledger_path, lock_path = _safe_dir_and_paths(self._workspace, self._campaign_id)
            with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
                fresh = self._load_unlocked(
                    self._workspace,
                    self._project_id,
                    self._campaign_id,
                    ledger_path,
                )
                self._copy_state_from(fresh)
                if self._state in TERMINAL_STATES:
                    return self._stop_reason
                self._transition(CampaignState.STOPPED, StopReason.USER_CANCELLED)
                self._persist_unlocked(ledger_path)
                return self._stop_reason

    def record_post_selection_holdout_report(
        self,
        *,
        eval_split: str,
        metrics: Mapping[str, Any],
        candidate_attempt_id: str | None = None,
    ) -> dict[str, Any]:
        """Store a separate read-only holdout report AFTER selection has terminated.

        This report never updates ``best_candidate``, ``no_gain_streak``, budget usage,
        or retry state, and cannot be written while the campaign is still active.
        """
        normalized_split = _normalize_split(eval_split)
        if normalized_split not in FORBIDDEN_SELECTION_SPLITS:
            raise ValueError(
                f"post_selection_holdout_report requires a holdout split in {sorted(FORBIDDEN_SELECTION_SPLITS)}"
            )
        clean_metrics = _sanitize_metadata(metrics)

        with self._lock:
            verify_project_target(
                self._workspace,
                expected_project_id=self._project_id,
                require_expected=True,
                require_persisted_identity=True,
            )
            _base_dir, ledger_path, lock_path = _safe_dir_and_paths(self._workspace, self._campaign_id)
            with LocalFileLock(lock_path, timeout=_LOCK_TIMEOUT_SECONDS):
                fresh = self._load_unlocked(
                    self._workspace,
                    self._project_id,
                    self._campaign_id,
                    ledger_path,
                )
                self._copy_state_from(fresh)

                if self._state not in TERMINAL_STATES:
                    raise HoldoutSelectionBlockedError(
                        "Post-selection holdout report cannot be recorded while campaign selection is active",
                        eval_split=normalized_split,
                    )
                if self._post_selection_holdout_report is not None:
                    raise HoldoutSelectionBlockedError(
                        "Post-selection holdout report is write-once and already recorded",
                        eval_split=normalized_split,
                    )

                target_attempt_id = candidate_attempt_id
                if target_attempt_id is None and self._best_candidate is not None:
                    target_attempt_id = self._best_candidate.attempt_id
                if target_attempt_id is not None:
                    target_attempt_id = _validate_safe_token(
                        target_attempt_id,
                        "candidate_attempt_id",
                        _SAFE_ID_RE,
                    )

                report = {
                    "eval_split": normalized_split,
                    "candidate_attempt_id": target_attempt_id,
                    "metrics": clean_metrics,
                    "read_only": True,
                    "recorded_at": utc_now_iso(),
                }
                self._post_selection_holdout_report = report
                self._persist_unlocked(ledger_path)
                return copy.deepcopy(report)
