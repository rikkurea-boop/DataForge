"""Consent-gated skill learning from repeated workflows with tier evaluation and rollback (DF-135).

Provides a pure-stdlib, project-isolated workflow-to-skill learning pipeline that enforces:
- **Consent-gated trace ingestion:** Only traces with ``recording_consented=True`` and a
  matching ``project_id`` are accepted; non-consented traces are hard-rejected
  (``ConsentRequiredError``) and never mined. Secrets are rejected or stripped before
  persisting any draft.
- **Simplest-automation selection:** ``choose_automation_kind`` deterministically selects
  from ``AutomationKind`` ordered simplest-first:
  ``CONFIG`` < ``DETERMINISTIC_CODE`` < ``WORKFLOW`` < ``SKILL``.
- **Strict draft lifecycle & human-only promotion:**
  ``DRAFT`` -> ``EVALUATED`` -> ``ACTIVE_PROJECT`` | ``REJECTED`` -> ``REVOKED`` | ``ROLLED_BACK``,
  plus explicit user-only promotion ``ACTIVE_PROJECT`` -> ``PROMOTED_SHARED`` into a
  sanitized ``shared_library`` record with project-private paths, IDs, and secrets removed.
  Generated code is never auto-executed (``auto_execute=False`` enforced structurally), and
  shared-library promotion is never automatic (requires ``actor_kind == "human"`` and
  ``user_confirmed=True``).
- **Deduplication & merge:** Detects duplicate or overlapping candidate drafts by
  normalized signature / Jaccard overlap while preserving merged source trace provenance.
- **Held-out evaluation across 2 agent capability tiers:** Requires unseen tasks disjoint
  from authoring source trace IDs (fail-closed ``EvaluationLeakageError``) and compares
  ``baseline`` vs ``with_candidate`` across both ``basic`` and ``strong`` tiers.
- **Versioned revocation & rollback:** Atomic persistence at
  ``<workspace>/research_map/skill_learning/<project_id>.json`` with append-only history,
  cross-project isolation via ``verify_project_target``, and live sync to ``SkillIndex``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from dataforge_workbench.research_map.skill_retrieval import (
    LibraryGrant,
    SkillAccessDeniedError,
    SkillIndex,
    SkillRecord,
    SkillScope,
)
from dataforge_workbench.security.paths import (
    is_link_metadata,
    open_artifact_file,
    reject_link_ancestors,
)
from dataforge_workbench.security.project_gate import verify_project_target
from dataforge_workbench.security.secrets import redact_secret_text
from dataforge_workbench.state import LocalFileLock
from dataforge_workbench.studio.models import atomic_write_text, utc_now_iso

SKILL_LEARNING_SCHEMA_VERSION = 1
SKILL_LEARNING_REL_DIR = Path("research_map") / "skill_learning"
DEFAULT_MIN_OCCURRENCES = 2
DEFAULT_MERGE_SIMILARITY_THRESHOLD = 0.7
DEFAULT_MAX_ACCURACY_REGRESSION = 0.0
DEFAULT_COST_SAVINGS_WEIGHT = 0.1
_FLOAT_TOLERANCE = 1e-9

ActorKind = Literal["human", "agent", "system"]
SecretPolicy = Literal["reject", "strip"]
EvalVariant = Literal["baseline", "with_candidate"]
EvalRecommendation = Literal["activate", "reject", "insufficient_evidence"]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)

_EXTRA_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"minisign encrypted secret key", re.IGNORECASE),
)

_LOCAL_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"file://[^\s\"'`,;\])]+"),
    re.compile(r"(?<![A-Za-z0-9])/(?:Users|home|private/var|private/tmp|tmp)/[^\s\"'`,;\])]+"),
    re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`,;\])]+"),
)


class AutomationKind(StrEnum):
    """Automation level ordered strictly from simplest to most flexible."""

    CONFIG = "config"
    DETERMINISTIC_CODE = "deterministic_code"
    WORKFLOW = "workflow"
    SKILL = "skill"


AUTOMATION_RANK: dict[AutomationKind, int] = {
    AutomationKind.CONFIG: 0,
    AutomationKind.DETERMINISTIC_CODE: 1,
    AutomationKind.WORKFLOW: 2,
    AutomationKind.SKILL: 3,
}


class DraftLifecycleState(StrEnum):
    """Lifecycle states for a learned workflow skill draft."""

    DRAFT = "draft"
    EVALUATED = "evaluated"
    ACTIVE_PROJECT = "active_project"
    REJECTED = "rejected"
    REVOKED = "revoked"
    ROLLED_BACK = "rolled_back"
    PROMOTED_SHARED = "promoted_shared"


_ALLOWED_TRANSITIONS: dict[DraftLifecycleState, frozenset[DraftLifecycleState]] = {
    DraftLifecycleState.DRAFT: frozenset(
        {
            DraftLifecycleState.EVALUATED,
            DraftLifecycleState.REJECTED,
            DraftLifecycleState.REVOKED,
        }
    ),
    DraftLifecycleState.EVALUATED: frozenset(
        {
            DraftLifecycleState.ACTIVE_PROJECT,
            DraftLifecycleState.REJECTED,
            DraftLifecycleState.REVOKED,
        }
    ),
    DraftLifecycleState.ACTIVE_PROJECT: frozenset(
        {
            DraftLifecycleState.REVOKED,
            DraftLifecycleState.ROLLED_BACK,
            DraftLifecycleState.PROMOTED_SHARED,
        }
    ),
    DraftLifecycleState.PROMOTED_SHARED: frozenset(
        {
            DraftLifecycleState.REVOKED,
            DraftLifecycleState.ROLLED_BACK,
        }
    ),
    DraftLifecycleState.REJECTED: frozenset(),
    DraftLifecycleState.REVOKED: frozenset(),
    DraftLifecycleState.ROLLED_BACK: frozenset(),
}


class CapabilityTier(StrEnum):
    """Agent capability tiers required for held-out skill evaluation."""

    BASIC = "basic"
    STRONG = "strong"


REQUIRED_EVAL_TIERS: tuple[CapabilityTier, ...] = (
    CapabilityTier.BASIC,
    CapabilityTier.STRONG,
)


class SkillLearningError(ValueError):
    """Structured fail-closed error raised by skill learning operations."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class ConsentRequiredError(SkillLearningError):
    """Raised when a workflow trace lacks recording consent or matching project scope."""

    def __init__(self, message: str) -> None:
        super().__init__("consent_required", message)


class SecretDetectedError(SkillLearningError):
    """Raised when secret material is detected and cannot be persisted."""

    def __init__(self, message: str) -> None:
        super().__init__("secret_detected", message)


class InvalidLifecycleTransitionError(SkillLearningError):
    """Raised when an invalid draft state transition or unsafe execution flag is requested."""

    def __init__(self, message: str) -> None:
        super().__init__("invalid_lifecycle_transition", message)


class EvaluationLeakageError(SkillLearningError):
    """Raised when held-out evaluation tasks overlap with authoring source trace IDs."""

    def __init__(self, message: str) -> None:
        super().__init__("evaluation_leakage", message)


class PromotionDeniedError(SkillLearningError):
    """Raised when a non-human or unconfirmed actor attempts shared-library promotion."""

    def __init__(self, message: str) -> None:
        super().__init__("promotion_denied", message)


class DraftNotFoundError(SkillLearningError):
    """Raised when a requested skill draft or version cannot be found."""

    def __init__(self, message: str) -> None:
        super().__init__("draft_not_found", message)


def _validate_identifier(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or not _SAFE_ID_RE.fullmatch(value)
        or ".." in value
        or ".secrets" in value.casefold()
    ):
        raise SkillLearningError("invalid_identifier", f"Invalid {label} identifier")
    return value


def _sanitize_slug(value: str, fallback: str = "skill") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip().lower()).strip(".-")
    cleaned = cleaned.replace("..", "-")
    if not cleaned or ".secrets" in cleaned.casefold():
        return fallback
    return cleaned[:96]


def _normalize_str_tuple(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        if not isinstance(raw, str):
            continue
        cleaned = " ".join(raw.split()).strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return tuple(out)


def _redact_all_secrets(text: str) -> tuple[str, bool]:
    """Redact credentials using repo sanitizer plus extra token patterns."""
    original = str(text or "")
    cleaned = redact_secret_text(original)
    for pattern in _EXTRA_SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED_TOKEN]", cleaned)
    return cleaned, cleaned != original


def _contains_secret(text: str) -> bool:
    _, changed = _redact_all_secrets(text)
    return changed


def _handle_secret_text(text: str, policy: SecretPolicy, field_label: str) -> tuple[str, bool]:
    if policy not in ("reject", "strip"):
        raise SkillLearningError("invalid_secret_policy", f"Unsupported secret policy: {policy}")
    cleaned, found = _redact_all_secrets(text)
    if found and policy == "reject":
        raise SecretDetectedError(f"Secret pattern detected in {field_label}; refusing to persist draft.")
    return cleaned, found


def _json_canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _stable_short_digest(payload: Any, length: int = 12) -> str:
    return hashlib.sha256(_json_canonical(payload).encode("utf-8")).hexdigest()[:length]


def _normalize_parameters(raw: Mapping[str, Any] | None) -> tuple[tuple[str, str], ...]:
    if not raw:
        return ()
    if not isinstance(raw, Mapping):
        raise SkillLearningError("invalid_parameters", "parameters must be a mapping")
    pairs: list[tuple[str, str]] = []
    for key in sorted(raw.keys(), key=str):
        k = str(key).strip()
        if not k:
            continue
        val = raw[key]
        if isinstance(val, str):
            pairs.append((k, val))
        else:
            pairs.append((k, _json_canonical(val)))
    return tuple(pairs)


def _sanitize_parameters(
    params: tuple[tuple[str, str], ...],
    policy: SecretPolicy,
    field_label: str,
) -> tuple[tuple[tuple[str, str], ...], bool]:
    any_found = False
    out: list[tuple[str, str]] = []
    for key, val in params:
        clean_k, k_found = _handle_secret_text(key, policy, f"{field_label}.key")
        clean_v, v_found = _handle_secret_text(val, policy, f"{field_label}[{clean_k}]")
        if (
            re.search(
                r"(?i)(?:api[_-]?key|secret|token|password|passwd|private[_-]?key|authorization)",
                key,
            )
            and val.strip()
            and not val.startswith("[REDACTED")
        ):
            if policy == "reject":
                raise SecretDetectedError(
                    f"Sensitive parameter '{clean_k}' detected in {field_label}; refusing to persist draft."
                )
            clean_v = "[REDACTED]"
            v_found = True
        any_found = any_found or k_found or v_found
        out.append((clean_k, clean_v))
    return tuple(out), any_found


def _assert_transition(
    current: DraftLifecycleState,
    target: DraftLifecycleState,
    *,
    draft_id: str,
) -> None:
    allowed = _ALLOWED_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise InvalidLifecycleTransitionError(
            f"Cannot transition draft '{draft_id}' from '{current.value}' to '{target.value}'."
        )


def _validate_finite_float(value: Any, label: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SkillLearningError("invalid_metric", f"{label} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise SkillLearningError("invalid_metric", f"{label} must be finite")
    if lo is not None and num < lo:
        raise SkillLearningError("invalid_metric", f"{label} must be >= {lo}")
    if hi is not None and num > hi:
        raise SkillLearningError("invalid_metric", f"{label} must be <= {hi}")
    return num


def _tokenize(text: str) -> frozenset[str]:
    return frozenset(tok for tok in _TOKEN_RE.findall(text.casefold()) if len(tok) > 1 and tok not in _STOPWORDS)


@dataclass(frozen=True)
class WorkflowStep:
    """Single step captured in an opted-in workflow trace."""

    action: str
    parameters: tuple[tuple[str, str], ...] = ()
    branch: str = ""
    tool_name: str = ""
    requires_judgment: bool = False
    requires_transform: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.action, str) or not self.action.strip():
            raise SkillLearningError("invalid_step", "WorkflowStep.action must be non-empty")
        object.__setattr__(self, "action", " ".join(self.action.split()))
        if isinstance(self.parameters, Mapping):
            object.__setattr__(self, "parameters", _normalize_parameters(self.parameters))
        else:
            object.__setattr__(
                self,
                "parameters",
                tuple(sorted((str(k), str(v)) for k, v in self.parameters)),
            )
        if not isinstance(self.branch, str):
            raise SkillLearningError("invalid_step", "WorkflowStep.branch must be a string")
        if not isinstance(self.tool_name, str):
            raise SkillLearningError("invalid_step", "WorkflowStep.tool_name must be a string")
        if not isinstance(self.requires_judgment, bool):
            raise SkillLearningError("invalid_step", "WorkflowStep.requires_judgment must be a bool")
        if not isinstance(self.requires_transform, bool):
            raise SkillLearningError("invalid_step", "WorkflowStep.requires_transform must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "parameters": {k: v for k, v in self.parameters},
            "branch": self.branch,
            "tool_name": self.tool_name,
            "requires_judgment": self.requires_judgment,
            "requires_transform": self.requires_transform,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WorkflowStep:
        params = raw.get("parameters")
        norm_params = _normalize_parameters(params) if isinstance(params, Mapping) else ()
        return cls(
            action=str(raw.get("action") or ""),
            parameters=norm_params,
            branch=str(raw.get("branch") or ""),
            tool_name=str(raw.get("tool_name") or ""),
            requires_judgment=bool(raw.get("requires_judgment", False)),
            requires_transform=bool(raw.get("requires_transform", False)),
        )


@dataclass(frozen=True)
class WorkflowTrace:
    """Recorded workflow trace gated by explicit consent and project ownership."""

    trace_id: str
    project_id: str
    workflow_key: str
    steps: tuple[WorkflowStep, ...]
    recording_consented: bool = False
    summary: str = ""
    tags: tuple[str, ...] = ()
    notes: str = ""
    recorded_at: str = field(default_factory=utc_now_iso)
    actor_kind: ActorKind = "human"

    def __post_init__(self) -> None:
        _validate_identifier(self.trace_id, "trace_id")
        _validate_identifier(self.project_id, "project_id")
        if not isinstance(self.workflow_key, str) or not self.workflow_key.strip():
            raise SkillLearningError("invalid_trace", "workflow_key must be non-empty")
        if not isinstance(self.recording_consented, bool):
            raise SkillLearningError("invalid_trace", "recording_consented must be a bool")
        if not self.steps:
            raise SkillLearningError("invalid_trace", "WorkflowTrace.steps must be non-empty")
        if self.actor_kind not in ("human", "agent", "system"):
            raise SkillLearningError("invalid_trace", "actor_kind must be human, agent, or system")
        object.__setattr__(self, "workflow_key", " ".join(self.workflow_key.split()))
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "tags", _normalize_str_tuple(self.tags))

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "project_id": self.project_id,
            "workflow_key": self.workflow_key,
            "steps": [step.to_dict() for step in self.steps],
            "recording_consented": self.recording_consented,
            "summary": self.summary,
            "tags": list(self.tags),
            "notes": self.notes,
            "recorded_at": self.recorded_at,
            "actor_kind": self.actor_kind,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WorkflowTrace:
        raw_steps = raw.get("steps")
        if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)):
            raise SkillLearningError("invalid_trace", "steps must be a sequence")
        return cls(
            trace_id=str(raw.get("trace_id") or ""),
            project_id=str(raw.get("project_id") or ""),
            workflow_key=str(raw.get("workflow_key") or ""),
            steps=tuple(WorkflowStep.from_dict(s) for s in raw_steps),
            recording_consented=bool(raw.get("recording_consented", False)),
            summary=str(raw.get("summary") or ""),
            tags=tuple(str(t) for t in raw.get("tags", ())),
            notes=str(raw.get("notes") or ""),
            recorded_at=str(raw.get("recorded_at") or utc_now_iso()),
            actor_kind=str(raw.get("actor_kind") or "human"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class AutomationSignals:
    """Deterministic structural signals extracted from repeated workflow traces."""

    trace_count: int
    max_step_count: int
    unique_action_sequences: int
    unique_tool_count: int
    has_judgment_steps: bool
    has_branching: bool
    has_transform_steps: bool
    varying_param_keys: tuple[str, ...]
    min_sequence_overlap: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_count": self.trace_count,
            "max_step_count": self.max_step_count,
            "unique_action_sequences": self.unique_action_sequences,
            "unique_tool_count": self.unique_tool_count,
            "has_judgment_steps": self.has_judgment_steps,
            "has_branching": self.has_branching,
            "has_transform_steps": self.has_transform_steps,
            "varying_param_keys": list(self.varying_param_keys),
            "min_sequence_overlap": round(self.min_sequence_overlap, 4),
        }


@dataclass(frozen=True)
class AutomationRecommendation:
    """Simplest-automation decision paired with the extracted signals and rationale."""

    kind: AutomationKind
    signals: AutomationSignals
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "signals": self.signals.to_dict(),
            "reasons": list(self.reasons),
        }


def extract_automation_signals(traces: Sequence[WorkflowTrace]) -> AutomationSignals:
    """Extract deterministic variance, branching, parameter, and judgment signals."""
    if not traces:
        raise SkillLearningError("empty_traces", "At least one trace is required to choose automation kind.")
    sequences: list[tuple[str, ...]] = []
    action_sets: list[frozenset[str]] = []
    tools: set[str] = set()
    has_judgment = False
    has_branching = False
    has_transform = False
    param_values_by_key: dict[str, set[str]] = {}
    max_steps = 0

    for trace in traces:
        seq = tuple(step.action.casefold() for step in trace.steps)
        sequences.append(seq)
        action_sets.append(frozenset(seq))
        max_steps = max(max_steps, len(trace.steps))
        for idx, step in enumerate(trace.steps):
            if step.tool_name.strip():
                tools.add(step.tool_name.strip().casefold())
            if step.requires_judgment:
                has_judgment = True
            if step.branch.strip():
                has_branching = True
            if step.requires_transform:
                has_transform = True
            for key, val in step.parameters:
                scoped_key = f"{idx}:{step.action.casefold()}.{key}"
                param_values_by_key.setdefault(scoped_key, set()).add(val)

    min_overlap = 1.0
    if len(action_sets) > 1:
        for i in range(len(action_sets)):
            for j in range(i + 1, len(action_sets)):
                union = action_sets[i] | action_sets[j]
                overlap = (len(action_sets[i] & action_sets[j]) / len(union)) if union else 1.0
                min_overlap = min(min_overlap, overlap)

    varying_keys = tuple(sorted(k for k, vals in param_values_by_key.items() if len(vals) > 1))
    return AutomationSignals(
        trace_count=len(traces),
        max_step_count=max_steps,
        unique_action_sequences=len(set(sequences)),
        unique_tool_count=len(tools),
        has_judgment_steps=has_judgment,
        has_branching=has_branching,
        has_transform_steps=has_transform,
        varying_param_keys=varying_keys,
        min_sequence_overlap=min_overlap,
    )


def explain_automation_choice(traces: Sequence[WorkflowTrace]) -> AutomationRecommendation:
    """Deterministically select the simplest automation kind with full explanation."""
    signals = extract_automation_signals(traces)
    if signals.has_judgment_steps:
        return AutomationRecommendation(
            kind=AutomationKind.SKILL,
            signals=signals,
            reasons=("judgment_steps_present",),
        )
    if signals.trace_count >= 3 and signals.min_sequence_overlap < 0.5:
        return AutomationRecommendation(
            kind=AutomationKind.SKILL,
            signals=signals,
            reasons=("high_structural_variance",),
        )
    if signals.has_branching or signals.unique_action_sequences > 1:
        reasons: list[str] = []
        if signals.has_branching:
            reasons.append("conditional_branching_present")
        if signals.unique_action_sequences > 1:
            reasons.append("multiple_action_sequences")
        return AutomationRecommendation(
            kind=AutomationKind.WORKFLOW,
            signals=signals,
            reasons=tuple(reasons),
        )
    if signals.has_transform_steps or (signals.varying_param_keys and signals.max_step_count > 1):
        reasons = []
        if signals.has_transform_steps:
            reasons.append("deterministic_transform_present")
        if signals.varying_param_keys and signals.max_step_count > 1:
            reasons.append("multi_step_varying_parameters")
        return AutomationRecommendation(
            kind=AutomationKind.DETERMINISTIC_CODE,
            signals=signals,
            reasons=tuple(reasons),
        )
    return AutomationRecommendation(
        kind=AutomationKind.CONFIG,
        signals=signals,
        reasons=("static_action_sequence_config_only",),
    )


def choose_automation_kind(traces: Sequence[WorkflowTrace]) -> AutomationKind:
    """Return the simplest ``AutomationKind`` suited for ``traces``.

    Order (simplest-first):
    ``CONFIG`` < ``DETERMINISTIC_CODE`` < ``WORKFLOW`` < ``SKILL``.
    """
    return explain_automation_choice(traces).kind


@dataclass(frozen=True)
class TaskEvalOutcome:
    """Evaluation measurement for one held-out task, tier, and variant."""

    task_id: str
    tier: CapabilityTier
    variant: EvalVariant
    passed: bool
    accuracy: float
    cost_tokens: int = 0
    latency_ms: float = 0.0
    notes: str = ""

    def __post_init__(self) -> None:
        _validate_identifier(self.task_id, "task_id")
        tier = self.tier if isinstance(self.tier, CapabilityTier) else CapabilityTier(str(self.tier))
        object.__setattr__(self, "tier", tier)
        if self.variant not in ("baseline", "with_candidate"):
            raise SkillLearningError("invalid_metric", "variant must be 'baseline' or 'with_candidate'")
        if not isinstance(self.passed, bool):
            raise SkillLearningError("invalid_metric", "passed must be a bool")
        acc = _validate_finite_float(self.accuracy, "accuracy", lo=0.0, hi=1.0)
        object.__setattr__(self, "accuracy", acc)
        if isinstance(self.cost_tokens, bool) or not isinstance(self.cost_tokens, int) or self.cost_tokens < 0:
            raise SkillLearningError("invalid_metric", "cost_tokens must be an integer >= 0")
        lat = _validate_finite_float(self.latency_ms, "latency_ms", lo=0.0)
        object.__setattr__(self, "latency_ms", lat)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "tier": self.tier.value,
            "variant": self.variant,
            "passed": self.passed,
            "accuracy": round(self.accuracy, 6),
            "cost_tokens": self.cost_tokens,
            "latency_ms": round(self.latency_ms, 3),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TaskEvalOutcome:
        return cls(
            task_id=str(raw.get("task_id") or ""),
            tier=CapabilityTier(str(raw.get("tier") or "")),
            variant=str(raw.get("variant") or ""),  # type: ignore[arg-type]
            passed=bool(raw.get("passed", False)),
            accuracy=float(raw.get("accuracy", 0.0)),
            cost_tokens=int(raw.get("cost_tokens", 0)),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            notes=str(raw.get("notes") or ""),
        )


@dataclass(frozen=True)
class TierEvalSummary:
    """Paired baseline-vs-candidate evaluation summary for one capability tier."""

    tier: CapabilityTier
    task_count: int
    baseline_accuracy: float
    candidate_accuracy: float
    accuracy_delta: float
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_avg_cost_tokens: float
    candidate_avg_cost_tokens: float
    cost_token_savings: float
    baseline_avg_latency_ms: float
    candidate_avg_latency_ms: float
    net_gain: float
    regression_exceeded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "task_count": self.task_count,
            "baseline_accuracy": round(self.baseline_accuracy, 6),
            "candidate_accuracy": round(self.candidate_accuracy, 6),
            "accuracy_delta": round(self.accuracy_delta, 6),
            "baseline_pass_rate": round(self.baseline_pass_rate, 6),
            "candidate_pass_rate": round(self.candidate_pass_rate, 6),
            "pass_rate_delta": round(self.pass_rate_delta, 6),
            "baseline_avg_cost_tokens": round(self.baseline_avg_cost_tokens, 3),
            "candidate_avg_cost_tokens": round(self.candidate_avg_cost_tokens, 3),
            "cost_token_savings": round(self.cost_token_savings, 3),
            "baseline_avg_latency_ms": round(self.baseline_avg_latency_ms, 3),
            "candidate_avg_latency_ms": round(self.candidate_avg_latency_ms, 3),
            "net_gain": round(self.net_gain, 6),
            "regression_exceeded": self.regression_exceeded,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TierEvalSummary:
        return cls(
            tier=CapabilityTier(str(raw.get("tier") or "")),
            task_count=int(raw.get("task_count", 0)),
            baseline_accuracy=float(raw.get("baseline_accuracy", 0.0)),
            candidate_accuracy=float(raw.get("candidate_accuracy", 0.0)),
            accuracy_delta=float(raw.get("accuracy_delta", 0.0)),
            baseline_pass_rate=float(raw.get("baseline_pass_rate", 0.0)),
            candidate_pass_rate=float(raw.get("candidate_pass_rate", 0.0)),
            pass_rate_delta=float(raw.get("pass_rate_delta", 0.0)),
            baseline_avg_cost_tokens=float(raw.get("baseline_avg_cost_tokens", 0.0)),
            candidate_avg_cost_tokens=float(raw.get("candidate_avg_cost_tokens", 0.0)),
            cost_token_savings=float(raw.get("cost_token_savings", 0.0)),
            baseline_avg_latency_ms=float(raw.get("baseline_avg_latency_ms", 0.0)),
            candidate_avg_latency_ms=float(raw.get("candidate_avg_latency_ms", 0.0)),
            net_gain=float(raw.get("net_gain", 0.0)),
            regression_exceeded=bool(raw.get("regression_exceeded", False)),
        )


@dataclass(frozen=True)
class CandidateEvaluationResult:
    """Result of held-out evaluation across ``basic`` and ``strong`` capability tiers."""

    draft_id: str
    skill_id: str
    evaluated_at: str
    held_out_task_ids: tuple[str, ...]
    tier_summaries: dict[CapabilityTier, TierEvalSummary]
    missing_tiers: tuple[CapabilityTier, ...]
    max_accuracy_regression: float
    recommendation: EvalRecommendation
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_id": self.draft_id,
            "skill_id": self.skill_id,
            "evaluated_at": self.evaluated_at,
            "held_out_task_ids": list(self.held_out_task_ids),
            "tier_summaries": {tier.value: summary.to_dict() for tier, summary in self.tier_summaries.items()},
            "missing_tiers": [tier.value for tier in self.missing_tiers],
            "max_accuracy_regression": self.max_accuracy_regression,
            "recommendation": self.recommendation,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CandidateEvaluationResult:
        raw_tiers = raw.get("tier_summaries") or {}
        summaries = {
            CapabilityTier(str(k)): TierEvalSummary.from_dict(v)
            for k, v in raw_tiers.items()
            if isinstance(v, Mapping)
        }
        return cls(
            draft_id=str(raw.get("draft_id") or ""),
            skill_id=str(raw.get("skill_id") or ""),
            evaluated_at=str(raw.get("evaluated_at") or utc_now_iso()),
            held_out_task_ids=tuple(str(t) for t in raw.get("held_out_task_ids", ())),
            tier_summaries=summaries,
            missing_tiers=tuple(CapabilityTier(str(t)) for t in raw.get("missing_tiers", ())),
            max_accuracy_regression=float(raw.get("max_accuracy_regression", DEFAULT_MAX_ACCURACY_REGRESSION)),
            recommendation=str(raw.get("recommendation") or "insufficient_evidence"),  # type: ignore[arg-type]
            reasons=tuple(str(r) for r in raw.get("reasons", ())),
        )


@dataclass(frozen=True)
class SkillDraft:
    """Versioned skill candidate produced from consented repeated workflow traces."""

    draft_id: str
    skill_id: str
    project_id: str
    version: int
    name: str
    summary: str
    body: str
    automation_kind: AutomationKind
    workflow_key: str
    signature: str
    tags: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()
    step_actions: tuple[str, ...] = ()
    source_trace_ids: tuple[str, ...] = ()
    merged_from_draft_ids: tuple[str, ...] = ()
    state: DraftLifecycleState = DraftLifecycleState.DRAFT
    auto_execute: bool = False
    secrets_stripped: bool = False
    prior_version_id: str | None = None
    superseded_by: str | None = None
    promoted_library_id: str | None = None
    promoted_skill_id: str | None = None
    evaluation: CandidateEvaluationResult | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    status_reason: str = ""

    def __post_init__(self) -> None:
        _validate_identifier(self.draft_id, "draft_id")
        _validate_identifier(self.skill_id, "skill_id")
        _validate_identifier(self.project_id, "project_id")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise SkillLearningError("invalid_draft", "version must be an integer >= 1")
        if self.auto_execute is not False:
            raise InvalidLifecycleTransitionError(
                "auto_execute must remain False; generated code and drafts are never auto-executed."
            )
        if not isinstance(self.name, str) or not self.name.strip():
            raise SkillLearningError("invalid_draft", "name must be non-empty")
        kind = (
            self.automation_kind
            if isinstance(self.automation_kind, AutomationKind)
            else AutomationKind(str(self.automation_kind))
        )
        state = (
            self.state
            if isinstance(self.state, DraftLifecycleState)
            else DraftLifecycleState(str(self.state))
        )
        object.__setattr__(self, "automation_kind", kind)
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "tags", _normalize_str_tuple(self.tags))
        object.__setattr__(self, "triggers", _normalize_str_tuple(self.triggers))
        object.__setattr__(self, "step_actions", tuple(str(a) for a in self.step_actions))
        object.__setattr__(self, "source_trace_ids", tuple(sorted({str(t) for t in self.source_trace_ids})))
        object.__setattr__(
            self,
            "merged_from_draft_ids",
            tuple(sorted({str(d) for d in self.merged_from_draft_ids})),
        )
        if self.promoted_library_id is not None:
            _validate_identifier(self.promoted_library_id, "promoted_library_id")
        if self.promoted_skill_id is not None:
            _validate_identifier(self.promoted_skill_id, "promoted_skill_id")

    @property
    def is_active(self) -> bool:
        return (
            self.state in (DraftLifecycleState.ACTIVE_PROJECT, DraftLifecycleState.PROMOTED_SHARED)
            and self.superseded_by is None
        )

    def to_skill_record(self, *, revoked: bool = False) -> SkillRecord:
        """Convert this project draft into a project-scoped ``SkillRecord``."""
        return SkillRecord(
            skill_id=self.skill_id,
            name=self.name,
            summary=self.summary,
            body=self.body,
            tags=self.tags + (self.automation_kind.value, "learned-skill"),
            triggers=self.triggers,
            scope="project",
            owner_project_id=self.project_id,
            library_id=None,
            version=f"{self.version}.0.0",
            source_bundle_id=f"learned-{self.draft_id}",
            permission_version=self.version,
            revoked=revoked,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_id": self.draft_id,
            "skill_id": self.skill_id,
            "project_id": self.project_id,
            "version": self.version,
            "name": self.name,
            "summary": self.summary,
            "body": self.body,
            "automation_kind": self.automation_kind.value,
            "workflow_key": self.workflow_key,
            "signature": self.signature,
            "tags": list(self.tags),
            "triggers": list(self.triggers),
            "step_actions": list(self.step_actions),
            "source_trace_ids": list(self.source_trace_ids),
            "merged_from_draft_ids": list(self.merged_from_draft_ids),
            "state": self.state.value,
            "auto_execute": self.auto_execute,
            "secrets_stripped": self.secrets_stripped,
            "prior_version_id": self.prior_version_id,
            "superseded_by": self.superseded_by,
            "promoted_library_id": self.promoted_library_id,
            "promoted_skill_id": self.promoted_skill_id,
            "evaluation": self.evaluation.to_dict() if self.evaluation is not None else None,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "status_reason": self.status_reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SkillDraft:
        raw_eval = raw.get("evaluation")
        return cls(
            draft_id=str(raw.get("draft_id") or ""),
            skill_id=str(raw.get("skill_id") or ""),
            project_id=str(raw.get("project_id") or ""),
            version=int(raw.get("version", 1)),
            name=str(raw.get("name") or ""),
            summary=str(raw.get("summary") or ""),
            body=str(raw.get("body") or ""),
            automation_kind=AutomationKind(str(raw.get("automation_kind") or "skill")),
            workflow_key=str(raw.get("workflow_key") or ""),
            signature=str(raw.get("signature") or ""),
            tags=tuple(str(t) for t in raw.get("tags", ())),
            triggers=tuple(str(t) for t in raw.get("triggers", ())),
            step_actions=tuple(str(a) for a in raw.get("step_actions", ())),
            source_trace_ids=tuple(str(t) for t in raw.get("source_trace_ids", ())),
            merged_from_draft_ids=tuple(str(d) for d in raw.get("merged_from_draft_ids", ())),
            state=DraftLifecycleState(str(raw.get("state") or "draft")),
            auto_execute=bool(raw.get("auto_execute", False)),
            secrets_stripped=bool(raw.get("secrets_stripped", False)),
            prior_version_id=(
                str(raw["prior_version_id"]) if raw.get("prior_version_id") is not None else None
            ),
            superseded_by=str(raw["superseded_by"]) if raw.get("superseded_by") is not None else None,
            promoted_library_id=(
                str(raw["promoted_library_id"]) if raw.get("promoted_library_id") is not None else None
            ),
            promoted_skill_id=(
                str(raw["promoted_skill_id"]) if raw.get("promoted_skill_id") is not None else None
            ),
            evaluation=CandidateEvaluationResult.from_dict(raw_eval) if isinstance(raw_eval, Mapping) else None,
            created_at=str(raw.get("created_at") or utc_now_iso()),
            updated_at=str(raw.get("updated_at") or utc_now_iso()),
            status_reason=str(raw.get("status_reason") or ""),
        )


@dataclass(frozen=True)
class LifecycleEvent:
    """Append-only audit event recorded in the project skill-learning ledger."""

    event_id: str
    event_type: str
    timestamp: str
    project_id: str
    actor_kind: ActorKind
    draft_id: str | None = None
    skill_id: str | None = None
    from_state: str | None = None
    to_state: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "project_id": self.project_id,
            "actor_kind": self.actor_kind,
            "draft_id": self.draft_id,
            "skill_id": self.skill_id,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> LifecycleEvent:
        details = raw.get("details")
        return cls(
            event_id=str(raw.get("event_id") or ""),
            event_type=str(raw.get("event_type") or ""),
            timestamp=str(raw.get("timestamp") or utc_now_iso()),
            project_id=str(raw.get("project_id") or ""),
            actor_kind=str(raw.get("actor_kind") or "system"),  # type: ignore[arg-type]
            draft_id=str(raw["draft_id"]) if raw.get("draft_id") is not None else None,
            skill_id=str(raw["skill_id"]) if raw.get("skill_id") is not None else None,
            from_state=str(raw["from_state"]) if raw.get("from_state") is not None else None,
            to_state=str(raw["to_state"]) if raw.get("to_state") is not None else None,
            details=dict(details) if isinstance(details, Mapping) else {},
        )


def _draft_signature_tokens(draft: SkillDraft) -> frozenset[str]:
    text = " ".join(
        [
            draft.workflow_key,
            draft.name,
            draft.summary,
            *draft.tags,
            *draft.triggers,
            *draft.step_actions,
        ]
    )
    return _tokenize(text)


def _compute_workflow_signature(workflow_key: str, step_actions: Sequence[str]) -> str:
    norm_key = " ".join(workflow_key.casefold().split())
    norm_actions = tuple(" ".join(a.casefold().split()) for a in step_actions)
    return _stable_short_digest({"workflow_key": norm_key, "actions": norm_actions}, length=16)


def _render_draft_body(
    name: str,
    workflow_key: str,
    automation_kind: AutomationKind,
    traces: Sequence[WorkflowTrace],
) -> str:
    step_lines: list[str] = []
    seen_actions: set[str] = set()
    for trace in traces:
        for step in trace.steps:
            key = (step.action.casefold(), step.branch.casefold(), step.tool_name.casefold())
            if key in seen_actions:
                continue
            seen_actions.add(key)
            suffix_parts: list[str] = []
            if step.tool_name:
                suffix_parts.append(f"tool={step.tool_name}")
            if step.branch:
                suffix_parts.append(f"branch={step.branch}")
            if step.requires_judgment:
                suffix_parts.append("judgment=required")
            if step.requires_transform:
                suffix_parts.append("transform=deterministic")
            suffix = f" ({', '.join(suffix_parts)})" if suffix_parts else ""
            step_lines.append(f"- {step.action}{suffix}")

    lines = [
        f"# {name}",
        "",
        f"Workflow key: `{workflow_key}`",
        f"Selected automation kind: `{automation_kind.value}`",
        "Auto-execute: `false` (human review required before running generated code)",
        f"Observed consented traces: {len(traces)}",
        "",
        "## Steps",
        *step_lines,
    ]
    return "\n".join(lines)


def sanitize_text_for_shared_library(text: str, *, project_id: str) -> str:
    """Strip secrets, local filesystem paths, and private project IDs from text."""
    cleaned, _ = _redact_all_secrets(text)
    for pattern in _LOCAL_PATH_PATTERNS:
        cleaned = pattern.sub("<LOCAL_PATH>", cleaned)
    if project_id and len(project_id) >= 4:
        cleaned = re.sub(re.escape(project_id), "<PROJECT_ID>", cleaned, flags=re.IGNORECASE)
    if _contains_secret(cleaned):
        raise SecretDetectedError("Secret pattern remained after shared-library sanitization.")
    return cleaned


def sanitize_draft_for_shared_library(
    draft: SkillDraft,
    *,
    library_id: str,
    shared_skill_id: str | None = None,
) -> SkillRecord:
    """Build a sanitized ``shared_library`` ``SkillRecord`` free of private paths/IDs/secrets."""
    _validate_identifier(library_id, "library_id")
    raw_shared_id = shared_skill_id or f"shared-{_sanitize_slug(library_id, 'lib')}-{_sanitize_slug(draft.workflow_key, 'skill')}-{draft.version}"
    if draft.project_id and draft.project_id.casefold() in raw_shared_id.casefold():
        raw_shared_id = raw_shared_id.replace(draft.project_id, "item")
    clean_shared_id = _validate_identifier(_sanitize_slug(raw_shared_id, "shared-skill"), "shared_skill_id")

    clean_name = sanitize_text_for_shared_library(draft.name, project_id=draft.project_id)
    clean_summary = sanitize_text_for_shared_library(draft.summary, project_id=draft.project_id)
    body_without_trace_ids = draft.body
    for tid in draft.source_trace_ids:
        if len(tid) >= 4:
            body_without_trace_ids = re.sub(
                re.escape(tid), "<TRACE_ID>", body_without_trace_ids, flags=re.IGNORECASE
            )
    clean_body = sanitize_text_for_shared_library(body_without_trace_ids, project_id=draft.project_id)

    clean_tags = _normalize_str_tuple(
        sanitize_text_for_shared_library(t, project_id=draft.project_id)
        for t in (*draft.tags, draft.automation_kind.value, "shared-promoted")
        if t.casefold() != draft.project_id.casefold()
    )
    clean_triggers = _normalize_str_tuple(
        sanitize_text_for_shared_library(t, project_id=draft.project_id)
        for t in draft.triggers
        if t.casefold() != draft.project_id.casefold()
    )
    digest = _stable_short_digest(
        {"name": clean_name, "summary": clean_summary, "body": clean_body, "library_id": library_id}
    )
    scope: SkillScope = "shared_library"
    return SkillRecord(
        skill_id=clean_shared_id,
        name=clean_name or "Shared Learned Skill",
        summary=clean_summary,
        body=clean_body,
        tags=clean_tags,
        triggers=clean_triggers,
        scope=scope,
        owner_project_id=None,
        library_id=library_id,
        version=f"{draft.version}.0.0",
        source_bundle_id=f"promoted-{digest}",
        permission_version=1,
        revoked=False,
    )


def _sanitize_trace(trace: WorkflowTrace, *, policy: SecretPolicy) -> tuple[WorkflowTrace, bool]:
    stripped = False
    clean_wf_key, f = _handle_secret_text(trace.workflow_key, policy, "workflow_key")
    stripped = stripped or f
    clean_summary, f = _handle_secret_text(trace.summary, policy, "summary")
    stripped = stripped or f
    clean_notes, f = _handle_secret_text(trace.notes, policy, "notes")
    stripped = stripped or f
    clean_tags: list[str] = []
    for tag in trace.tags:
        ct, f = _handle_secret_text(tag, policy, "tags")
        stripped = stripped or f
        clean_tags.append(ct)
    clean_steps: list[WorkflowStep] = []
    for idx, step in enumerate(trace.steps):
        ca, f = _handle_secret_text(step.action, policy, f"steps[{idx}].action")
        stripped = stripped or f
        cb, f = _handle_secret_text(step.branch, policy, f"steps[{idx}].branch")
        stripped = stripped or f
        ctool, f = _handle_secret_text(step.tool_name, policy, f"steps[{idx}].tool_name")
        stripped = stripped or f
        cp, f = _sanitize_parameters(step.parameters, policy, f"steps[{idx}].parameters")
        stripped = stripped or f
        clean_steps.append(
            WorkflowStep(
                action=ca,
                parameters=cp,
                branch=cb,
                tool_name=ctool,
                requires_judgment=step.requires_judgment,
                requires_transform=step.requires_transform,
            )
        )
    return (
        WorkflowTrace(
            trace_id=trace.trace_id,
            project_id=trace.project_id,
            workflow_key=clean_wf_key,
            steps=tuple(clean_steps),
            recording_consented=trace.recording_consented,
            summary=clean_summary,
            tags=tuple(clean_tags),
            notes=clean_notes,
            recorded_at=trace.recorded_at,
            actor_kind=trace.actor_kind,
        ),
        stripped,
    )


def mine_skill_drafts(
    traces: Sequence[WorkflowTrace],
    *,
    project_id: str,
    min_occurrences: int = DEFAULT_MIN_OCCURRENCES,
    on_secret: SecretPolicy = "reject",
    existing_versions: Mapping[str, int] | None = None,
) -> tuple[SkillDraft, ...]:
    """Validate consented traces and mine candidate ``SkillDraft`` entries."""
    _validate_identifier(project_id, "project_id")
    if isinstance(min_occurrences, bool) or not isinstance(min_occurrences, int) or min_occurrences < 1:
        raise SkillLearningError("invalid_argument", "min_occurrences must be an integer >= 1")
    if not traces:
        return ()

    # Fail-closed gate: verify consent and project ownership on ALL traces before mining.
    sanitized_traces: list[tuple[WorkflowTrace, bool]] = []
    for trace in traces:
        if not trace.recording_consented:
            raise ConsentRequiredError(
                f"Trace '{trace.trace_id}' does not have recording_consented=True; refusing to mine."
            )
        if trace.project_id != project_id:
            raise ConsentRequiredError(
                f"Trace '{trace.trace_id}' belongs to project '{trace.project_id}', not '{project_id}'."
            )
        sanitized_traces.append(_sanitize_trace(trace, policy=on_secret))

    grouped: dict[str, list[tuple[WorkflowTrace, bool]]] = {}
    for item in sanitized_traces:
        key = item[0].workflow_key.casefold()
        grouped.setdefault(key, []).append(item)

    now = utc_now_iso()
    drafts: list[SkillDraft] = []
    for group_key in sorted(grouped.keys()):
        group = grouped[group_key]
        if len(group) < min_occurrences:
            continue
        group_traces = [item[0] for item in group]
        any_secret_stripped = any(item[1] for item in group)
        recommendation = explain_automation_choice(group_traces)
        all_actions = _normalize_str_tuple(
            step.action for trace in group_traces for step in trace.steps
        )
        all_tags = _normalize_str_tuple(tag for trace in group_traces for tag in trace.tags)
        wf_key = group_traces[0].workflow_key
        skill_id = _validate_identifier(f"learned-{_sanitize_slug(wf_key, 'workflow')}", "skill_id")
        prior_ver = int((existing_versions or {}).get(skill_id, 0))
        version = prior_ver + 1
        signature = _compute_workflow_signature(wf_key, all_actions)
        draft_id = _validate_identifier(f"{skill_id}-v{version}-{signature[:8]}", "draft_id")
        name = wf_key.replace("_", " ").replace("-", " ").strip().title()
        summary = (
            next((t.summary.strip() for t in group_traces if t.summary.strip()), "")
            or f"Learned {recommendation.kind.value} candidate for {wf_key} from {len(group_traces)} consented traces."
        )
        body = _render_draft_body(name, wf_key, recommendation.kind, group_traces)
        drafts.append(
            SkillDraft(
                draft_id=draft_id,
                skill_id=skill_id,
                project_id=project_id,
                version=version,
                name=name,
                summary=summary,
                body=body,
                automation_kind=recommendation.kind,
                workflow_key=wf_key,
                signature=signature,
                tags=all_tags,
                triggers=(wf_key, name),
                step_actions=all_actions,
                source_trace_ids=tuple(t.trace_id for t in group_traces),
                merged_from_draft_ids=(),
                state=DraftLifecycleState.DRAFT,
                auto_execute=False,
                secrets_stripped=any_secret_stripped,
                created_at=now,
                updated_at=now,
            )
        )
    return tuple(drafts)


def draft_similarity(left: SkillDraft, right: SkillDraft) -> float:
    """Compute Jaccard similarity between two candidate drafts."""
    if left.signature == right.signature:
        return 1.0
    lt = _draft_signature_tokens(left)
    rt = _draft_signature_tokens(right)
    if not lt and not rt:
        return 1.0
    union = lt | rt
    if not union:
        return 0.0
    return len(lt & rt) / len(union)


def merge_duplicate_drafts(
    drafts: Sequence[SkillDraft],
    *,
    similarity_threshold: float = DEFAULT_MERGE_SIMILARITY_THRESHOLD,
) -> tuple[SkillDraft, ...]:
    """Deduplicate and merge overlapping drafts while preserving source trace provenance."""
    threshold = _validate_finite_float(similarity_threshold, "similarity_threshold", lo=0.0, hi=1.0)
    if len(drafts) <= 1:
        return tuple(drafts)
    project_ids = {d.project_id for d in drafts}
    if len(project_ids) > 1:
        raise SkillLearningError(
            "project_mismatch",
            "Refusing to merge drafts from multiple projects.",
        )

    ordered = sorted(drafts, key=lambda d: (d.created_at, d.draft_id))
    parent = list(range(len(ordered)))

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            if draft_similarity(ordered[i], ordered[j]) >= threshold:
                union(i, j)

    clusters: dict[int, list[SkillDraft]] = {}
    for idx, draft in enumerate(ordered):
        clusters.setdefault(find(idx), []).append(draft)

    now = utc_now_iso()
    merged_out: list[SkillDraft] = []
    for root_idx in sorted(clusters.keys()):
        group = clusters[root_idx]
        if len(group) == 1:
            merged_out.append(group[0])
            continue
        primary = max(group, key=lambda d: (d.version, len(d.source_trace_ids), d.created_at))
        strongest_kind = max(
            (d.automation_kind for d in group),
            key=lambda k: AUTOMATION_RANK[k],
        )
        all_trace_ids = tuple(sorted({tid for d in group for tid in d.source_trace_ids}))
        all_merged_ids = tuple(
            sorted(
                {
                    *(mid for d in group for mid in d.merged_from_draft_ids),
                    *(d.draft_id for d in group),
                }
            )
        )
        all_tags = _normalize_str_tuple(t for d in group for t in d.tags)
        all_triggers = _normalize_str_tuple(t for d in group for t in d.triggers)
        all_actions = _normalize_str_tuple(a for d in group for a in d.step_actions)
        extra_sections: list[str] = []
        primary_body_norm = primary.body.strip()
        for other in group:
            if other.draft_id == primary.draft_id:
                continue
            other_body = other.body.strip()
            if other_body and other_body != primary_body_norm and other_body not in extra_sections:
                extra_sections.append(f"### Merged From `{other.draft_id}`\n{other_body}")
        merged_body = primary_body_norm
        if extra_sections:
            merged_body = merged_body + "\n\n" + "\n\n".join(extra_sections)
        merged_sig = _compute_workflow_signature(primary.workflow_key, all_actions)
        merged_out.append(
            replace(
                primary,
                automation_kind=strongest_kind,
                signature=merged_sig,
                tags=all_tags,
                triggers=all_triggers,
                step_actions=all_actions,
                body=merged_body,
                source_trace_ids=all_trace_ids,
                merged_from_draft_ids=all_merged_ids,
                secrets_stripped=any(d.secrets_stripped for d in group),
                prior_version_id=primary.prior_version_id or (
                    next((d.draft_id for d in group if d.draft_id != primary.draft_id), None)
                ),
                updated_at=now,
            )
        )
    return tuple(merged_out)


def evaluate_skill_candidate(
    draft: SkillDraft,
    outcomes: Sequence[TaskEvalOutcome],
    *,
    max_accuracy_regression: float = DEFAULT_MAX_ACCURACY_REGRESSION,
    training_task_ids: Iterable[str] | None = None,
    cost_savings_weight: float = DEFAULT_COST_SAVINGS_WEIGHT,
) -> CandidateEvaluationResult:
    """Evaluate a draft on unseen held-out tasks across ``basic`` and ``strong`` tiers.

    Raises ``EvaluationLeakageError`` if any evaluation ``task_id`` overlaps with
    ``draft.source_trace_ids`` or optional ``training_task_ids``.
    """
    max_reg = _validate_finite_float(max_accuracy_regression, "max_accuracy_regression", lo=0.0, hi=1.0)
    weight = _validate_finite_float(cost_savings_weight, "cost_savings_weight", lo=0.0, hi=10.0)

    forbidden_ids = set(draft.source_trace_ids)
    if training_task_ids is not None:
        forbidden_ids.update(str(t) for t in training_task_ids)

    eval_ids = {o.task_id for o in outcomes}
    overlap = sorted(forbidden_ids & eval_ids)
    if overlap:
        raise EvaluationLeakageError(
            f"Held-out evaluation contains source/training task IDs: {', '.join(overlap)}"
        )

    by_tier_task: dict[CapabilityTier, dict[str, dict[EvalVariant, TaskEvalOutcome]]] = {}
    for outcome in outcomes:
        tier_bucket = by_tier_task.setdefault(outcome.tier, {})
        task_bucket = tier_bucket.setdefault(outcome.task_id, {})
        task_bucket[outcome.variant] = outcome

    tier_summaries: dict[CapabilityTier, TierEvalSummary] = {}
    missing_tiers: list[CapabilityTier] = []
    reasons: list[str] = []
    paired_task_ids: set[str] = set()

    for tier in REQUIRED_EVAL_TIERS:
        tier_tasks = by_tier_task.get(tier, {})
        paired = [
            (tid, pair["baseline"], pair["with_candidate"])
            for tid, pair in sorted(tier_tasks.items())
            if "baseline" in pair and "with_candidate" in pair
        ]
        if not paired:
            missing_tiers.append(tier)
            reasons.append(f"missing_paired_eval_for_tier:{tier.value}")
            continue
        count = len(paired)
        for tid, _, _ in paired:
            paired_task_ids.add(tid)
        base_acc = sum(b.accuracy for _, b, _ in paired) / count
        cand_acc = sum(c.accuracy for _, _, c in paired) / count
        acc_delta = cand_acc - base_acc
        base_pass = sum(1.0 for _, b, _ in paired if b.passed) / count
        cand_pass = sum(1.0 for _, _, c in paired if c.passed) / count
        pass_delta = cand_pass - base_pass
        base_cost = sum(b.cost_tokens for _, b, _ in paired) / count
        cand_cost = sum(c.cost_tokens for _, _, c in paired) / count
        cost_savings = base_cost - cand_cost
        base_lat = sum(b.latency_ms for _, b, _ in paired) / count
        cand_lat = sum(c.latency_ms for _, _, c in paired) / count
        rel_cost_savings = (cost_savings / base_cost) if base_cost > 0 else 0.0
        net_gain = acc_delta + weight * rel_cost_savings
        reg_exceeded = acc_delta < (-max_reg - _FLOAT_TOLERANCE)
        tier_summaries[tier] = TierEvalSummary(
            tier=tier,
            task_count=count,
            baseline_accuracy=base_acc,
            candidate_accuracy=cand_acc,
            accuracy_delta=acc_delta,
            baseline_pass_rate=base_pass,
            candidate_pass_rate=cand_pass,
            pass_rate_delta=pass_delta,
            baseline_avg_cost_tokens=base_cost,
            candidate_avg_cost_tokens=cand_cost,
            cost_token_savings=cost_savings,
            baseline_avg_latency_ms=base_lat,
            candidate_avg_latency_ms=cand_lat,
            net_gain=net_gain,
            regression_exceeded=reg_exceeded,
        )

    if missing_tiers:
        recommendation: EvalRecommendation = "insufficient_evidence"
    else:
        any_reg = any(summary.regression_exceeded for summary in tier_summaries.values())
        for tier, summary in tier_summaries.items():
            if summary.regression_exceeded:
                reasons.append(f"accuracy_regression_exceeded:{tier.value}")
        mean_net_gain = sum(s.net_gain for s in tier_summaries.values()) / len(tier_summaries)
        any_negative_net_gain = any(s.net_gain < -_FLOAT_TOLERANCE for s in tier_summaries.values())
        if any_reg:
            recommendation = "reject"
        elif any_negative_net_gain or mean_net_gain <= _FLOAT_TOLERANCE:
            recommendation = "reject"
            reasons.append("non_positive_net_gain")
        else:
            recommendation = "activate"
            reasons.append("positive_net_gain_within_regression_budget")

    return CandidateEvaluationResult(
        draft_id=draft.draft_id,
        skill_id=draft.skill_id,
        evaluated_at=utc_now_iso(),
        held_out_task_ids=tuple(sorted(paired_task_ids)),
        tier_summaries=tier_summaries,
        missing_tiers=tuple(missing_tiers),
        max_accuracy_regression=max_reg,
        recommendation=recommendation,
        reasons=tuple(reasons),
    )


def verify_shared_skill_access(
    index: SkillIndex,
    skill_id: str,
    *,
    project_id: str,
    grants: Sequence[LibraryGrant] = (),
    workspace: str | Path | None = None,
) -> bool:
    """Check whether ``project_id`` can fetch a promoted shared skill (fail-closed)."""
    try:
        index.fetch_skill(skill_id, project_id=project_id, grants=grants, workspace=workspace)
        return True
    except SkillAccessDeniedError:
        return False


class SkillLearningStore:
    """Project-isolated store for learned skill drafts, evaluations, promotion, and rollback."""

    def __init__(self, workspace: str | Path, *, project_id: str) -> None:
        _validate_identifier(project_id, "project_id")
        self._workspace = Path(workspace)
        self._project_id = project_id
        verify_project_target(
            self._workspace,
            expected_project_id=self._project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        root = self._workspace.resolve(strict=True)
        store_dir = root / SKILL_LEARNING_REL_DIR
        self._ledger_path = store_dir / f"{self._project_id}.json"
        self._lock_path = store_dir / f"{self._project_id}.lock"
        self._ensure_safe_paths()

    @property
    def project_id(self) -> str:
        return self._project_id

    @property
    def ledger_path(self) -> Path:
        return self._ledger_path

    def _ensure_safe_paths(self) -> None:
        verify_project_target(
            self._workspace,
            expected_project_id=self._project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        reject_link_ancestors(self._ledger_path.parent)
        for path in (self._ledger_path, self._lock_path):
            if path.exists() or path.is_symlink():
                meta = path.lstat()
                if is_link_metadata(meta) or not path.is_file():
                    raise SkillLearningError("unsafe_path", "Skill learning ledger path must be a regular file.")

    def _empty_ledger(self) -> dict[str, Any]:
        return {
            "schema_version": SKILL_LEARNING_SCHEMA_VERSION,
            "project_id": self._project_id,
            "drafts": {},
            "history": [],
        }

    def _load_unlocked(self) -> dict[str, Any]:
        self._ensure_safe_paths()
        if not self._ledger_path.exists():
            return self._empty_ledger()
        with open_artifact_file(self._ledger_path) as handle:
            raw = json.loads(handle.read().decode("utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != SKILL_LEARNING_SCHEMA_VERSION:
            raise SkillLearningError("corrupt_ledger", "Skill learning ledger schema is invalid.")
        if raw.get("project_id") != self._project_id:
            raise SkillLearningError(
                "project_mismatch",
                "Skill learning ledger project_id does not match authorized project.",
            )
        if not isinstance(raw.get("drafts"), dict) or not isinstance(raw.get("history"), list):
            raise SkillLearningError("corrupt_ledger", "Skill learning ledger structure is invalid.")
        return raw

    def _save_unlocked(self, ledger: dict[str, Any]) -> None:
        self._ensure_safe_paths()
        payload = json.dumps(ledger, ensure_ascii=False, sort_keys=True, indent=2)
        atomic_write_text(self._ledger_path, payload)

    def _append_event(
        self,
        ledger: dict[str, Any],
        event_type: str,
        *,
        actor_kind: ActorKind = "system",
        draft_id: str | None = None,
        skill_id: str | None = None,
        from_state: DraftLifecycleState | None = None,
        to_state: DraftLifecycleState | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> LifecycleEvent:
        seq = len(ledger["history"]) + 1
        event = LifecycleEvent(
            event_id=f"evt-{seq:06d}-{_stable_short_digest({'t': event_type, 'd': draft_id, 's': seq}, 8)}",
            event_type=event_type,
            timestamp=utc_now_iso(),
            project_id=self._project_id,
            actor_kind=actor_kind,
            draft_id=draft_id,
            skill_id=skill_id,
            from_state=from_state.value if from_state is not None else None,
            to_state=to_state.value if to_state is not None else None,
            details=dict(details) if details is not None else {},
        )
        ledger["history"].append(event.to_dict())
        return event

    def _get_draft_unlocked(self, ledger: dict[str, Any], draft_id: str) -> SkillDraft:
        raw = ledger["drafts"].get(draft_id)
        if not isinstance(raw, Mapping):
            raise DraftNotFoundError(f"Draft '{draft_id}' not found in project '{self._project_id}'.")
        return SkillDraft.from_dict(raw)

    def _put_draft_unlocked(self, ledger: dict[str, Any], draft: SkillDraft) -> None:
        if draft.project_id != self._project_id:
            raise SkillLearningError("project_mismatch", "Draft project_id does not match store project.")
        ledger["drafts"][draft.draft_id] = draft.to_dict()

    def _active_draft_for_skill_unlocked(self, ledger: dict[str, Any], skill_id: str) -> SkillDraft | None:
        candidates = [
            SkillDraft.from_dict(raw)
            for raw in ledger["drafts"].values()
            if isinstance(raw, Mapping) and raw.get("skill_id") == skill_id
        ]
        active = [d for d in candidates if d.is_active]
        if not active:
            return None
        return max(active, key=lambda d: (d.version, d.updated_at))

    def list_drafts(self, *, skill_id: str | None = None) -> tuple[SkillDraft, ...]:
        """Return all persisted drafts for this project, optionally filtered by ``skill_id``."""
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
        drafts = [SkillDraft.from_dict(raw) for raw in ledger["drafts"].values() if isinstance(raw, Mapping)]
        if skill_id is not None:
            drafts = [d for d in drafts if d.skill_id == skill_id]
        return tuple(sorted(drafts, key=lambda d: (d.skill_id, d.version, d.draft_id)))

    def get_draft(self, draft_id: str) -> SkillDraft:
        """Return a single draft by ID."""
        _validate_identifier(draft_id, "draft_id")
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            return self._get_draft_unlocked(ledger, draft_id)

    def get_history(self) -> tuple[LifecycleEvent, ...]:
        """Return the append-only audit history for this project."""
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
        return tuple(LifecycleEvent.from_dict(e) for e in ledger["history"] if isinstance(e, Mapping))

    def ingest_and_mine(
        self,
        traces: Sequence[WorkflowTrace],
        *,
        min_occurrences: int = DEFAULT_MIN_OCCURRENCES,
        on_secret: SecretPolicy = "reject",
        merge_duplicates: bool = True,
        similarity_threshold: float = DEFAULT_MERGE_SIMILARITY_THRESHOLD,
        actor_kind: ActorKind = "system",
    ) -> tuple[SkillDraft, ...]:
        """Ingest consent-gated traces, mine drafts, optionally merge duplicates, and persist."""
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            existing_versions: dict[str, int] = {}
            for raw in ledger["drafts"].values():
                if isinstance(raw, Mapping):
                    sid = str(raw.get("skill_id") or "")
                    ver = int(raw.get("version", 0))
                    if ver > existing_versions.get(sid, 0):
                        existing_versions[sid] = ver

            mined = mine_skill_drafts(
                traces,
                project_id=self._project_id,
                min_occurrences=min_occurrences,
                on_secret=on_secret,
                existing_versions=existing_versions,
            )
            if not mined:
                return ()
            final_drafts = (
                merge_duplicate_drafts(mined, similarity_threshold=similarity_threshold)
                if merge_duplicates
                else mined
            )
            for draft in final_drafts:
                self._put_draft_unlocked(ledger, draft)
                self._append_event(
                    ledger,
                    "draft_created",
                    actor_kind=actor_kind,
                    draft_id=draft.draft_id,
                    skill_id=draft.skill_id,
                    from_state=None,
                    to_state=draft.state,
                    details={
                        "version": draft.version,
                        "automation_kind": draft.automation_kind.value,
                        "source_trace_count": len(draft.source_trace_ids),
                        "secrets_stripped": draft.secrets_stripped,
                        "auto_execute": draft.auto_execute,
                    },
                )
            self._save_unlocked(ledger)
            return final_drafts

    def merge_existing_drafts(
        self,
        draft_ids: Sequence[str],
        *,
        similarity_threshold: float = DEFAULT_MERGE_SIMILARITY_THRESHOLD,
        actor_kind: ActorKind = "human",
    ) -> tuple[SkillDraft, ...]:
        """Merge overlapping stored drafts while preserving provenance."""
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            selected = [self._get_draft_unlocked(ledger, did) for did in draft_ids]
            merged = merge_duplicate_drafts(selected, similarity_threshold=similarity_threshold)
            for draft in merged:
                self._put_draft_unlocked(ledger, draft)
                if draft.merged_from_draft_ids:
                    self._append_event(
                        ledger,
                        "drafts_merged",
                        actor_kind=actor_kind,
                        draft_id=draft.draft_id,
                        skill_id=draft.skill_id,
                        from_state=draft.state,
                        to_state=draft.state,
                        details={
                            "merged_from_draft_ids": list(draft.merged_from_draft_ids),
                            "source_trace_ids": list(draft.source_trace_ids),
                        },
                    )
            self._save_unlocked(ledger)
            return merged

    def evaluate_draft(
        self,
        draft_id: str,
        outcomes: Sequence[TaskEvalOutcome],
        *,
        max_accuracy_regression: float = DEFAULT_MAX_ACCURACY_REGRESSION,
        training_task_ids: Iterable[str] | None = None,
        actor_kind: ActorKind = "system",
    ) -> tuple[SkillDraft, CandidateEvaluationResult]:
        """Run leakage-checked tier evaluation and transition ``DRAFT`` -> ``EVALUATED``."""
        _validate_identifier(draft_id, "draft_id")
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            draft = self._get_draft_unlocked(ledger, draft_id)
            _assert_transition(draft.state, DraftLifecycleState.EVALUATED, draft_id=draft.draft_id)
            result = evaluate_skill_candidate(
                draft,
                outcomes,
                max_accuracy_regression=max_accuracy_regression,
                training_task_ids=training_task_ids,
            )
            updated = replace(
                draft,
                state=DraftLifecycleState.EVALUATED,
                evaluation=result,
                updated_at=utc_now_iso(),
            )
            self._put_draft_unlocked(ledger, updated)
            self._append_event(
                ledger,
                "draft_evaluated",
                actor_kind=actor_kind,
                draft_id=updated.draft_id,
                skill_id=updated.skill_id,
                from_state=draft.state,
                to_state=updated.state,
                details={
                    "recommendation": result.recommendation,
                    "held_out_task_count": len(result.held_out_task_ids),
                    "missing_tiers": [t.value for t in result.missing_tiers],
                    "reasons": list(result.reasons),
                },
            )
            self._save_unlocked(ledger)
            return updated, result

    def activate_draft(
        self,
        draft_id: str,
        *,
        skill_index: SkillIndex | None = None,
        actor_kind: ActorKind = "human",
    ) -> SkillDraft:
        """Activate an evaluated draft with ``recommendation == 'activate'`` for this project."""
        _validate_identifier(draft_id, "draft_id")
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            draft = self._get_draft_unlocked(ledger, draft_id)
            _assert_transition(draft.state, DraftLifecycleState.ACTIVE_PROJECT, draft_id=draft.draft_id)
            if draft.evaluation is None or draft.evaluation.recommendation != "activate":
                rec = draft.evaluation.recommendation if draft.evaluation is not None else "missing"
                raise InvalidLifecycleTransitionError(
                    f"Cannot activate draft '{draft_id}' with evaluation recommendation '{rec}'."
                )

            now = utc_now_iso()
            prior_active = self._active_draft_for_skill_unlocked(ledger, draft.skill_id)
            prior_id: str | None = None
            if prior_active is not None and prior_active.draft_id != draft.draft_id:
                prior_id = prior_active.draft_id
                superseded = replace(prior_active, superseded_by=draft.draft_id, updated_at=now)
                self._put_draft_unlocked(ledger, superseded)

            activated = replace(
                draft,
                state=DraftLifecycleState.ACTIVE_PROJECT,
                prior_version_id=prior_id or draft.prior_version_id,
                superseded_by=None,
                updated_at=now,
            )
            if skill_index is not None:
                skill_index.upsert_skill(activated.to_skill_record(revoked=False))
            self._put_draft_unlocked(ledger, activated)
            self._append_event(
                ledger,
                "draft_activated",
                actor_kind=actor_kind,
                draft_id=activated.draft_id,
                skill_id=activated.skill_id,
                from_state=draft.state,
                to_state=activated.state,
                details={"version": activated.version, "prior_version_id": prior_id},
            )
            self._save_unlocked(ledger)
            return activated

    def reject_draft(
        self,
        draft_id: str,
        *,
        reason: str = "",
        actor_kind: ActorKind = "human",
    ) -> SkillDraft:
        """Reject a draft or evaluated candidate without activating it."""
        _validate_identifier(draft_id, "draft_id")
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            draft = self._get_draft_unlocked(ledger, draft_id)
            _assert_transition(draft.state, DraftLifecycleState.REJECTED, draft_id=draft.draft_id)
            rejected = replace(
                draft,
                state=DraftLifecycleState.REJECTED,
                status_reason=reason,
                updated_at=utc_now_iso(),
            )
            self._put_draft_unlocked(ledger, rejected)
            self._append_event(
                ledger,
                "draft_rejected",
                actor_kind=actor_kind,
                draft_id=rejected.draft_id,
                skill_id=rejected.skill_id,
                from_state=draft.state,
                to_state=rejected.state,
                details={"reason": reason},
            )
            self._save_unlocked(ledger)
            return rejected

    def promote_draft_to_shared(
        self,
        draft_id: str,
        *,
        library_id: str,
        actor_kind: ActorKind,
        user_confirmed: bool,
        shared_skill_id: str | None = None,
        skill_index: SkillIndex | None = None,
    ) -> tuple[SkillDraft, SkillRecord]:
        """Explicit user-only promotion of an active project draft to a shared library.

        Never auto-promotes: requires ``actor_kind == 'human'`` and ``user_confirmed is True``.
        Copies only a sanitized ``SkillRecord`` with private paths, IDs, and secrets removed.
        """
        _validate_identifier(draft_id, "draft_id")
        _validate_identifier(library_id, "library_id")
        if actor_kind != "human" or user_confirmed is not True:
            raise PromotionDeniedError(
                "Shared-library promotion requires actor_kind='human' and user_confirmed=True."
            )
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            draft = self._get_draft_unlocked(ledger, draft_id)
            _assert_transition(draft.state, DraftLifecycleState.PROMOTED_SHARED, draft_id=draft.draft_id)
            if draft.superseded_by is not None:
                raise InvalidLifecycleTransitionError(
                    f"Cannot promote superseded draft '{draft_id}'."
                )
            shared_record = sanitize_draft_for_shared_library(
                draft,
                library_id=library_id,
                shared_skill_id=shared_skill_id,
            )
            if skill_index is not None:
                skill_index.upsert_skill(shared_record)
            promoted = replace(
                draft,
                state=DraftLifecycleState.PROMOTED_SHARED,
                promoted_library_id=library_id,
                promoted_skill_id=shared_record.skill_id,
                updated_at=utc_now_iso(),
            )
            self._put_draft_unlocked(ledger, promoted)
            self._append_event(
                ledger,
                "draft_promoted_shared",
                actor_kind=actor_kind,
                draft_id=promoted.draft_id,
                skill_id=promoted.skill_id,
                from_state=draft.state,
                to_state=promoted.state,
                details={
                    "library_id": library_id,
                    "shared_skill_id": shared_record.skill_id,
                    "user_confirmed": True,
                },
            )
            self._save_unlocked(ledger)
            return promoted, shared_record

    def revoke_skill_version(
        self,
        skill_id: str,
        *,
        version: int | None = None,
        draft_id: str | None = None,
        reason: str = "",
        skill_index: SkillIndex | None = None,
        actor_kind: ActorKind = "human",
    ) -> SkillDraft:
        """Revoke a specific version (or the currently active version) of a skill immediately."""
        _validate_identifier(skill_id, "skill_id")
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            target: SkillDraft | None = None
            if draft_id is not None:
                target = self._get_draft_unlocked(ledger, draft_id)
                if target.skill_id != skill_id:
                    raise DraftNotFoundError(
                        f"Draft '{draft_id}' does not belong to skill '{skill_id}'."
                    )
            elif version is not None:
                for raw in ledger["drafts"].values():
                    if (
                        isinstance(raw, Mapping)
                        and raw.get("skill_id") == skill_id
                        and int(raw.get("version", -1)) == version
                    ):
                        target = SkillDraft.from_dict(raw)
                        break
            else:
                target = self._active_draft_for_skill_unlocked(ledger, skill_id)

            if target is None:
                raise DraftNotFoundError(f"No matching version found to revoke for skill '{skill_id}'.")

            _assert_transition(target.state, DraftLifecycleState.REVOKED, draft_id=target.draft_id)
            was_active = target.is_active
            revoked = replace(
                target,
                state=DraftLifecycleState.REVOKED,
                status_reason=reason,
                updated_at=utc_now_iso(),
            )
            if skill_index is not None:
                if was_active:
                    skill_index.revoke_skill(target.skill_id, bump_permission_version=True)
                if target.promoted_skill_id is not None:
                    skill_index.revoke_skill(target.promoted_skill_id, bump_permission_version=True)
            self._put_draft_unlocked(ledger, revoked)
            self._append_event(
                ledger,
                "draft_revoked",
                actor_kind=actor_kind,
                draft_id=revoked.draft_id,
                skill_id=revoked.skill_id,
                from_state=target.state,
                to_state=revoked.state,
                details={
                    "version": revoked.version,
                    "was_active": was_active,
                    "reason": reason,
                },
            )
            self._save_unlocked(ledger)
            return revoked

    def rollback_skill(
        self,
        skill_id: str,
        *,
        reason: str = "",
        skill_index: SkillIndex | None = None,
        actor_kind: ActorKind = "human",
    ) -> tuple[SkillDraft, SkillDraft | None]:
        """Roll back the active version of ``skill_id`` and atomically restore its prior active version."""
        _validate_identifier(skill_id, "skill_id")
        with LocalFileLock(self._lock_path, timeout=10):
            ledger = self._load_unlocked()
            current = self._active_draft_for_skill_unlocked(ledger, skill_id)
            if current is None:
                raise DraftNotFoundError(f"No active version found to roll back for skill '{skill_id}'.")
            _assert_transition(current.state, DraftLifecycleState.ROLLED_BACK, draft_id=current.draft_id)

            # Walk prior_version_id chain to find the most recent eligible non-revoked, non-rolled-back version.
            restored: SkillDraft | None = None
            cursor_id = current.prior_version_id
            visited: set[str] = {current.draft_id}
            while cursor_id and cursor_id not in visited:
                visited.add(cursor_id)
                raw = ledger["drafts"].get(cursor_id)
                if not isinstance(raw, Mapping):
                    break
                candidate = SkillDraft.from_dict(raw)
                if candidate.state in (
                    DraftLifecycleState.ACTIVE_PROJECT,
                    DraftLifecycleState.PROMOTED_SHARED,
                ):
                    restored = candidate
                    break
                cursor_id = candidate.prior_version_id

            now = utc_now_iso()
            rolled_back = replace(
                current,
                state=DraftLifecycleState.ROLLED_BACK,
                status_reason=reason,
                updated_at=now,
            )
            if restored is not None:
                restored = replace(restored, superseded_by=None, updated_at=now)
                if skill_index is not None:
                    skill_index.upsert_skill(restored.to_skill_record(revoked=False))
                self._put_draft_unlocked(ledger, restored)
            elif skill_index is not None:
                skill_index.revoke_skill(current.skill_id, bump_permission_version=True)

            if skill_index is not None and current.promoted_skill_id is not None:
                skill_index.revoke_skill(current.promoted_skill_id, bump_permission_version=True)

            self._put_draft_unlocked(ledger, rolled_back)
            self._append_event(
                ledger,
                "skill_rolled_back",
                actor_kind=actor_kind,
                draft_id=rolled_back.draft_id,
                skill_id=skill_id,
                from_state=current.state,
                to_state=rolled_back.state,
                details={
                    "rolled_back_version": rolled_back.version,
                    "restored_draft_id": restored.draft_id if restored is not None else None,
                    "restored_version": restored.version if restored is not None else None,
                    "reason": reason,
                },
            )
            self._save_unlocked(ledger)
            return rolled_back, restored
