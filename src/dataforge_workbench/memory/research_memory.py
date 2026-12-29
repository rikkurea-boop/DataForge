"""Long-term project-scoped research memory ledger and reconsideration matcher (DF-157).

Extends DF-129 (``memory/project.py``) with an immutable append-only ledger at
``<workspace>/memory/research_memory.json`` covering experiments from every source
(Paper2Exec, Studio, Hypothesis Lab, manual runs, Eval Lab, and external imports).

Core invariants:
- Project-scoped fail-closed access via ``verify_project_target`` (DF-123).
- Symlink/reparse-point refusal and descriptor-pinned reads via ``security.paths``.
- Atomic durable writes via ``atomic_write_text`` under ``LocalFileLock``.
- ``TECHNICAL_ERROR`` (including ``OOM``) and ``INSUFFICIENT_EVIDENCE`` NEVER set
  ``hypothesis_falsified=True``.
- Completed ``WORSE`` runs stay strictly distinct from ``TECHNICAL_ERROR`` and are
  never silently reopened by memory-reduction or hardware-upgrade events.
- Records are immutable; follow-ups link via ``followup_of`` with explicit
  comparability deltas.
- Reconsideration proposals never auto-execute, always require user approval,
  and deduplicate per ``(record_id, event_id)`` via persisted ``seen_proposal_keys``.
- Retrieval returns compact reference-only summaries without raw chat transcripts,
  secrets, API keys, or holdout data.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..security.paths import is_link_metadata, open_artifact_file, reject_link_ancestors
from ..security.project_gate import ProjectGateError, verify_project_target
from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text

RESEARCH_MEMORY_SCHEMA_VERSION = 1
RESEARCH_MEMORY_DIR_NAME = "memory"
RESEARCH_MEMORY_FILE_NAME = "research_memory.json"
RESEARCH_MEMORY_LOCK_NAME = ".research_memory.lock"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|credential|private[_-]?key|"
    r"transcript|chat|holdout|raw[_-]?output|prompt|authorization)",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"(sk-[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AIza[0-9A-Za-z\-_]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"BEGIN [A-Z0-9 ]*PRIVATE KEY)"
)
_MAX_TEXT_CHARS = 4096
_MAX_TAG_CHARS = 64
_MAX_TAGS = 64
_MAX_EVIDENCE_REFS = 128
_MAX_COMPARABILITY_NOTES = 64
_MAX_METRICS = 128

_COMPARABILITY_FIELDS: tuple[str, ...] = (
    "hardware_label",
    "vram_mb",
    "dataset_version",
    "base_model_id",
    "base_model_digest",
    "config_digest",
    "branch",
    "baseline_ref",
)


class ExperimentSource(StrEnum):
    """Supported origins for recorded research experiments."""

    PAPER2EXEC = "paper2exec"
    STUDIO = "studio"
    HYPOTHESIS_LAB = "hypothesis_lab"
    MANUAL = "manual"
    EVAL_LAB = "eval_lab"
    EXTERNAL_IMPORT = "external_import"


class ExperimentOutcome(StrEnum):
    """Strict scientific/execution outcome taxonomy."""

    BETTER = "BETTER"
    NO_IMPROVEMENT = "NO_IMPROVEMENT"
    WORSE = "WORSE"
    TECHNICAL_ERROR = "TECHNICAL_ERROR"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class ErrorClass(StrEnum):
    """Execution failure class for non-completed runs."""

    NONE = "NONE"
    OOM = "OOM"
    TIMEOUT = "TIMEOUT"
    NAN_LOSS = "NAN_LOSS"
    RUNTIME_CRASH = "RUNTIME_CRASH"
    MISSING_DEPENDENCY = "MISSING_DEPENDENCY"
    OTHER = "OTHER"


class ChangeEventType(StrEnum):
    """Types of new evidence/context events checked against history."""

    NEW_PAPER = "NEW_PAPER"
    HARDWARE_UPGRADE = "HARDWARE_UPGRADE"
    DATASET_UPDATE = "DATASET_UPDATE"
    MODEL_UPDATE = "MODEL_UPDATE"


class ProposalDecision(StrEnum):
    """Classification of a reconsideration matcher evaluation."""

    PROPOSED = "proposed"
    NOT_REOPENED_QUALITY_REGRESSION = "not_reopened_quality_regression"


_NON_FALSIFYING_OUTCOMES: frozenset[ExperimentOutcome] = frozenset(
    {
        ExperimentOutcome.TECHNICAL_ERROR,
        ExperimentOutcome.INSUFFICIENT_EVIDENCE,
    }
)
_COMPLETED_OUTCOMES: frozenset[ExperimentOutcome] = frozenset(
    {
        ExperimentOutcome.BETTER,
        ExperimentOutcome.NO_IMPROVEMENT,
        ExperimentOutcome.WORSE,
    }
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_iso_timestamp(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp string")
    cleaned = value.strip()
    if "\x00" in cleaned or len(cleaned) > 64:
        raise ValueError(f"{field_name} is malformed")
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone offset or trailing 'Z'")
    return cleaned


def _validate_safe_id(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not _SAFE_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid {field_name}: must match safe identifier pattern")
    return cleaned


def _validate_bounded_text(
    value: object,
    field_name: str,
    *,
    required: bool = True,
    max_chars: int = _MAX_TEXT_CHARS,
    reject_secrets: bool = True,
) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    cleaned = value.strip()
    if "\x00" in cleaned or len(cleaned) > max_chars:
        raise ValueError(f"{field_name} exceeds bounds or contains NUL bytes")
    if required and not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    if reject_secrets and _SECRET_VALUE_RE.search(cleaned):
        raise ValueError(f"{field_name} must not contain secret credentials or private keys")
    return cleaned


def _validate_optional_int(value: object, field_name: str, *, allow_zero: bool = True) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer or None")
    if value < 0 or (not allow_zero and value == 0):
        comparator = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{field_name} must be {comparator}")
    return value


def _normalize_tags(raw: Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError("method_tags must be a sequence of strings")
    dedup: dict[str, None] = {}
    for item in raw:
        cleaned = _validate_bounded_text(item, "method_tag", required=True, max_chars=_MAX_TAG_CHARS)
        dedup[cleaned.casefold()] = None
    if len(dedup) > _MAX_TAGS:
        raise ValueError(f"method_tags supports at most {_MAX_TAGS} unique entries")
    return tuple(sorted(dedup))


def _normalize_str_tuple(
    raw: Sequence[str] | None,
    field_name: str,
    *,
    max_items: int,
    max_chars: int = 512,
) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(f"{field_name} must be a sequence of strings")
    dedup: dict[str, None] = {}
    for item in raw:
        cleaned = _validate_bounded_text(item, field_name, required=True, max_chars=max_chars)
        dedup[cleaned] = None
    if len(dedup) > max_items:
        raise ValueError(f"{field_name} supports at most {max_items} unique entries")
    return tuple(dedup)


def _validate_scalar_mapping(raw: Mapping[str, Any] | None, field_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"{field_name} must be a mapping")
    if len(raw) > _MAX_METRICS:
        raise ValueError(f"{field_name} supports at most {_MAX_METRICS} entries")
    cleaned: dict[str, Any] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 128 or "\x00" in key:
            raise ValueError(f"{field_name} contains an invalid key")
        clean_key = key.strip()
        if isinstance(val, (bool, int)) or val is None:
            cleaned[clean_key] = val
        elif isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(f"{field_name}[{clean_key!r}] must be finite")
            cleaned[clean_key] = val
        elif isinstance(val, str):
            if "\x00" in val or len(val) > 512:
                raise ValueError(f"{field_name}[{clean_key!r}] string exceeds bounds")
            cleaned[clean_key] = val
        else:
            raise ValueError(f"{field_name}[{clean_key!r}] must be a JSON scalar")
    return cleaned


def _coerce_enum(enum_cls: type[StrEnum], value: object, field_name: str) -> Any:
    if isinstance(value, enum_cls):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a {enum_cls.__name__} value")
    try:
        return enum_cls(value)
    except ValueError as exc:
        valid = ", ".join(member.value for member in enum_cls)
        raise ValueError(f"Invalid {field_name}: {value!r}; expected one of: {valid}") from exc


def _proposal_key(record_id: str, event_id: str) -> str:
    return f"{record_id}::{event_id}"


def _stable_proposal_id(project_id: str, record_id: str, event_id: str) -> str:
    digest = hashlib.sha256(f"{project_id}\x00{record_id}\x00{event_id}".encode()).hexdigest()[:16]
    return f"prop-{digest}"


def _safe_text_for_summary(value: str) -> str:
    if _SECRET_VALUE_RE.search(value):
        return "[redacted]"
    return value


def _safe_metrics_for_summary(metrics: Mapping[str, Any]) -> dict[str, int | float | bool | None]:
    safe: dict[str, int | float | bool | None] = {}
    for key, val in sorted(metrics.items()):
        if _SENSITIVE_KEY_RE.search(key):
            continue
        if isinstance(val, (bool, int, float)) or val is None:
            safe[key] = val
    return safe


def _safe_evidence_refs(refs: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        ref
        for ref in refs
        if not _SECRET_VALUE_RE.search(ref) and "holdout" not in ref.casefold()
    )


@dataclass(frozen=True)
class ExperimentConditions:
    """Reproducibility conditions captured alongside an experiment record."""

    hardware_label: str = ""
    vram_mb: int | None = None
    dataset_version: str = ""
    base_model_id: str = ""
    base_model_digest: str = ""
    config_digest: str = ""
    branch: str = ""
    baseline_ref: str = ""
    peak_vram_required_mb: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr in (
            "hardware_label",
            "dataset_version",
            "base_model_id",
            "base_model_digest",
            "config_digest",
            "branch",
            "baseline_ref",
        ):
            object.__setattr__(
                self,
                attr,
                _validate_bounded_text(getattr(self, attr), attr, required=False, max_chars=256),
            )
        object.__setattr__(self, "vram_mb", _validate_optional_int(self.vram_mb, "vram_mb"))
        object.__setattr__(
            self,
            "peak_vram_required_mb",
            _validate_optional_int(self.peak_vram_required_mb, "peak_vram_required_mb"),
        )
        object.__setattr__(self, "extra", _validate_scalar_mapping(self.extra, "conditions.extra"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware_label": self.hardware_label,
            "vram_mb": self.vram_mb,
            "dataset_version": self.dataset_version,
            "base_model_id": self.base_model_id,
            "base_model_digest": self.base_model_digest,
            "config_digest": self.config_digest,
            "branch": self.branch,
            "baseline_ref": self.baseline_ref,
            "peak_vram_required_mb": self.peak_vram_required_mb,
            "extra": dict(self.extra),
        }

    def to_summary_dict(self) -> dict[str, Any]:
        """Reference-only subset of conditions; omits free-form ``extra``."""
        return {
            "hardware_label": self.hardware_label,
            "vram_mb": self.vram_mb,
            "dataset_version": self.dataset_version,
            "base_model_id": self.base_model_id,
            "base_model_digest": self.base_model_digest,
            "config_digest": self.config_digest,
            "branch": self.branch,
            "baseline_ref": self.baseline_ref,
            "peak_vram_required_mb": self.peak_vram_required_mb,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> ExperimentConditions:
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise TypeError("conditions must be a mapping")
        return cls(
            hardware_label=raw.get("hardware_label", ""),
            vram_mb=raw.get("vram_mb"),
            dataset_version=raw.get("dataset_version", ""),
            base_model_id=raw.get("base_model_id", ""),
            base_model_digest=raw.get("base_model_digest", ""),
            config_digest=raw.get("config_digest", ""),
            branch=raw.get("branch", ""),
            baseline_ref=raw.get("baseline_ref", ""),
            peak_vram_required_mb=raw.get("peak_vram_required_mb"),
            extra=raw.get("extra") or {},
        )


@dataclass(frozen=True)
class ExperimentRecord:
    """Immutable append-only record of a single experiment attempt."""

    record_id: str
    project_id: str
    source: ExperimentSource
    hypothesis: str
    outcome: ExperimentOutcome
    method_tags: tuple[str, ...] = ()
    conditions: ExperimentConditions = field(default_factory=ExperimentConditions)
    metrics: dict[str, Any] = field(default_factory=dict)
    error_class: ErrorClass = ErrorClass.NONE
    hypothesis_falsified: bool = False
    evidence_refs: tuple[str, ...] = ()
    recorded_at: str = field(default_factory=_utc_now_iso)
    agent_id: str = "unknown"
    followup_of: str | None = None
    comparability_limits: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        record_id = _validate_safe_id(self.record_id, "record_id")
        project_id = _validate_safe_id(self.project_id, "project_id")
        source = _coerce_enum(ExperimentSource, self.source, "source")
        hypothesis = _validate_bounded_text(self.hypothesis, "hypothesis", required=True)
        outcome = _coerce_enum(ExperimentOutcome, self.outcome, "outcome")
        error_class = _coerce_enum(ErrorClass, self.error_class, "error_class")
        if not isinstance(self.hypothesis_falsified, bool):
            raise TypeError("hypothesis_falsified must be a boolean")
        if outcome in _NON_FALSIFYING_OUTCOMES and self.hypothesis_falsified:
            raise ValueError(
                f"{outcome.value} cannot set hypothesis_falsified=True; "
                "technical errors (including OOM) and insufficient evidence do not falsify hypotheses"
            )
        if outcome == ExperimentOutcome.TECHNICAL_ERROR and error_class == ErrorClass.NONE:
            raise ValueError("TECHNICAL_ERROR outcome requires a non-NONE error_class")
        if outcome in _COMPLETED_OUTCOMES and error_class != ErrorClass.NONE:
            raise ValueError(
                f"Completed outcome {outcome.value} must have error_class=NONE "
                f"(got {error_class.value})"
            )
        if outcome == ExperimentOutcome.BETTER and self.hypothesis_falsified:
            raise ValueError("BETTER outcome cannot set hypothesis_falsified=True")
        if not isinstance(self.conditions, ExperimentConditions):
            raise TypeError("conditions must be an ExperimentConditions instance")
        followup_of = None
        if self.followup_of is not None:
            followup_of = _validate_safe_id(self.followup_of, "followup_of")
            if followup_of == record_id:
                raise ValueError("followup_of cannot reference the record itself")

        object.__setattr__(self, "record_id", record_id)
        object.__setattr__(self, "project_id", project_id)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "hypothesis", hypothesis)
        object.__setattr__(self, "outcome", outcome)
        object.__setattr__(self, "error_class", error_class)
        object.__setattr__(self, "method_tags", _normalize_tags(self.method_tags))
        object.__setattr__(self, "metrics", _validate_scalar_mapping(self.metrics, "metrics"))
        object.__setattr__(
            self,
            "evidence_refs",
            _normalize_str_tuple(self.evidence_refs, "evidence_refs", max_items=_MAX_EVIDENCE_REFS),
        )
        object.__setattr__(self, "recorded_at", _validate_iso_timestamp(self.recorded_at, "recorded_at"))
        object.__setattr__(self, "agent_id", _validate_safe_id(self.agent_id, "agent_id"))
        object.__setattr__(self, "followup_of", followup_of)
        object.__setattr__(
            self,
            "comparability_limits",
            _normalize_str_tuple(
                self.comparability_limits,
                "comparability_limits",
                max_items=_MAX_COMPARABILITY_NOTES,
                max_chars=512,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "project_id": self.project_id,
            "source": self.source.value,
            "hypothesis": self.hypothesis,
            "method_tags": list(self.method_tags),
            "conditions": self.conditions.to_dict(),
            "metrics": dict(self.metrics),
            "outcome": self.outcome.value,
            "error_class": self.error_class.value,
            "hypothesis_falsified": self.hypothesis_falsified,
            "evidence_refs": list(self.evidence_refs),
            "recorded_at": self.recorded_at,
            "agent_id": self.agent_id,
            "followup_of": self.followup_of,
            "comparability_limits": list(self.comparability_limits),
        }

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact reference-only representation safe for cross-agent handoff."""
        return {
            "record_id": self.record_id,
            "source": self.source.value,
            "hypothesis": _safe_text_for_summary(self.hypothesis),
            "method_tags": list(self.method_tags),
            "conditions": self.conditions.to_summary_dict(),
            "metrics": _safe_metrics_for_summary(self.metrics),
            "outcome": self.outcome.value,
            "error_class": self.error_class.value,
            "hypothesis_falsified": self.hypothesis_falsified,
            "evidence_refs": list(_safe_evidence_refs(self.evidence_refs)),
            "recorded_at": self.recorded_at,
            "agent_id": self.agent_id,
            "followup_of": self.followup_of,
            "comparability_limits": list(self.comparability_limits),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ExperimentRecord:
        if not isinstance(raw, Mapping):
            raise TypeError("Experiment record entry must be a mapping")
        return cls(
            record_id=raw.get("record_id"),  # type: ignore[arg-type]
            project_id=raw.get("project_id"),  # type: ignore[arg-type]
            source=raw.get("source"),  # type: ignore[arg-type]
            hypothesis=raw.get("hypothesis"),  # type: ignore[arg-type]
            outcome=raw.get("outcome"),  # type: ignore[arg-type]
            method_tags=tuple(raw.get("method_tags") or ()),
            conditions=ExperimentConditions.from_dict(raw.get("conditions")),
            metrics=raw.get("metrics") or {},
            error_class=raw.get("error_class", ErrorClass.NONE.value),  # type: ignore[arg-type]
            hypothesis_falsified=raw.get("hypothesis_falsified", False),
            evidence_refs=tuple(raw.get("evidence_refs") or ()),
            recorded_at=raw.get("recorded_at"),  # type: ignore[arg-type]
            agent_id=raw.get("agent_id", "unknown"),
            followup_of=raw.get("followup_of"),
            comparability_limits=tuple(raw.get("comparability_limits") or ()),
        )


@dataclass(frozen=True)
class ChangeEvent:
    """New paper, hardware upgrade, dataset update, or model update event."""

    event_id: str
    event_type: ChangeEventType
    title: str
    method_tags: tuple[str, ...] = ()
    reduces_vram_mb: int | None = None
    vram_reduction_ratio: float | None = None
    new_vram_mb: int | None = None
    new_dataset_version: str | None = None
    new_base_model_id: str | None = None
    summary: str = ""
    recorded_at: str = field(default_factory=_utc_now_iso)
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        event_id = _validate_safe_id(self.event_id, "event_id")
        event_type = _coerce_enum(ChangeEventType, self.event_type, "event_type")
        title = _validate_bounded_text(self.title, "title", required=True, max_chars=512)
        reduces_vram_mb = _validate_optional_int(self.reduces_vram_mb, "reduces_vram_mb")
        new_vram_mb = _validate_optional_int(self.new_vram_mb, "new_vram_mb", allow_zero=False)
        ratio = self.vram_reduction_ratio
        if ratio is not None:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                raise ValueError("vram_reduction_ratio must be a float in (0, 1)")
            ratio = float(ratio)
            if not math.isfinite(ratio) or not (0.0 < ratio < 1.0):
                raise ValueError("vram_reduction_ratio must be finite and strictly between 0 and 1")
        new_dataset = (
            _validate_bounded_text(self.new_dataset_version, "new_dataset_version", required=True, max_chars=256)
            if self.new_dataset_version is not None
            else None
        )
        new_model = (
            _validate_bounded_text(self.new_base_model_id, "new_base_model_id", required=True, max_chars=256)
            if self.new_base_model_id is not None
            else None
        )
        object.__setattr__(self, "event_id", event_id)
        object.__setattr__(self, "event_type", event_type)
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "method_tags", _normalize_tags(self.method_tags))
        object.__setattr__(self, "reduces_vram_mb", reduces_vram_mb)
        object.__setattr__(self, "vram_reduction_ratio", ratio)
        object.__setattr__(self, "new_vram_mb", new_vram_mb)
        object.__setattr__(self, "new_dataset_version", new_dataset)
        object.__setattr__(self, "new_base_model_id", new_model)
        object.__setattr__(self, "summary", _validate_bounded_text(self.summary, "summary", required=False))
        object.__setattr__(self, "recorded_at", _validate_iso_timestamp(self.recorded_at, "recorded_at"))
        object.__setattr__(
            self,
            "evidence_refs",
            _normalize_str_tuple(self.evidence_refs, "evidence_refs", max_items=_MAX_EVIDENCE_REFS),
        )

    def has_vram_reduction(self) -> bool:
        return (self.reduces_vram_mb is not None and self.reduces_vram_mb > 0) or (
            self.vram_reduction_ratio is not None
        )


@dataclass(frozen=True)
class ReconsiderationProposal:
    """Human-approval-gated reconsideration assessment linking a record and event."""

    proposal_id: str
    project_id: str
    record_id: str
    event_id: str
    event_type: ChangeEventType
    decision: ProposalDecision
    previous_outcome: ExperimentOutcome
    previous_error_class: ErrorClass
    changed_conditions: tuple[str, ...]
    rationale: str
    created_at: str
    auto_execute: bool = False
    requires_user_approval: bool = True
    estimated_vram_mb: int | None = None
    available_vram_mb: int | None = None

    def __post_init__(self) -> None:
        if self.auto_execute is not False:
            raise ValueError("Reconsideration proposals must never set auto_execute=True")
        if self.requires_user_approval is not True:
            raise ValueError("Reconsideration proposals must always require user approval")
        object.__setattr__(self, "proposal_id", _validate_safe_id(self.proposal_id, "proposal_id"))
        object.__setattr__(self, "project_id", _validate_safe_id(self.project_id, "project_id"))
        object.__setattr__(self, "record_id", _validate_safe_id(self.record_id, "record_id"))
        object.__setattr__(self, "event_id", _validate_safe_id(self.event_id, "event_id"))
        object.__setattr__(self, "event_type", _coerce_enum(ChangeEventType, self.event_type, "event_type"))
        object.__setattr__(self, "decision", _coerce_enum(ProposalDecision, self.decision, "decision"))
        object.__setattr__(
            self, "previous_outcome", _coerce_enum(ExperimentOutcome, self.previous_outcome, "previous_outcome")
        )
        object.__setattr__(
            self, "previous_error_class", _coerce_enum(ErrorClass, self.previous_error_class, "previous_error_class")
        )
        object.__setattr__(
            self,
            "changed_conditions",
            _normalize_str_tuple(self.changed_conditions, "changed_conditions", max_items=32, max_chars=512),
        )
        object.__setattr__(self, "rationale", _validate_bounded_text(self.rationale, "rationale", required=True))
        object.__setattr__(self, "created_at", _validate_iso_timestamp(self.created_at, "created_at"))
        object.__setattr__(
            self, "estimated_vram_mb", _validate_optional_int(self.estimated_vram_mb, "estimated_vram_mb")
        )
        object.__setattr__(
            self, "available_vram_mb", _validate_optional_int(self.available_vram_mb, "available_vram_mb")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "project_id": self.project_id,
            "record_id": self.record_id,
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "decision": self.decision.value,
            "previous_outcome": self.previous_outcome.value,
            "previous_error_class": self.previous_error_class.value,
            "changed_conditions": list(self.changed_conditions),
            "rationale": self.rationale,
            "created_at": self.created_at,
            "auto_execute": self.auto_execute,
            "requires_user_approval": self.requires_user_approval,
            "estimated_vram_mb": self.estimated_vram_mb,
            "available_vram_mb": self.available_vram_mb,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReconsiderationProposal:
        if not isinstance(raw, Mapping):
            raise TypeError("Proposal entry must be a mapping")
        return cls(
            proposal_id=raw.get("proposal_id"),  # type: ignore[arg-type]
            project_id=raw.get("project_id"),  # type: ignore[arg-type]
            record_id=raw.get("record_id"),  # type: ignore[arg-type]
            event_id=raw.get("event_id"),  # type: ignore[arg-type]
            event_type=raw.get("event_type"),  # type: ignore[arg-type]
            decision=raw.get("decision"),  # type: ignore[arg-type]
            previous_outcome=raw.get("previous_outcome"),  # type: ignore[arg-type]
            previous_error_class=raw.get("previous_error_class"),  # type: ignore[arg-type]
            changed_conditions=tuple(raw.get("changed_conditions") or ()),
            rationale=raw.get("rationale"),  # type: ignore[arg-type]
            created_at=raw.get("created_at"),  # type: ignore[arg-type]
            auto_execute=raw.get("auto_execute", False),
            requires_user_approval=raw.get("requires_user_approval", True),
            estimated_vram_mb=raw.get("estimated_vram_mb"),
            available_vram_mb=raw.get("available_vram_mb"),
        )


def research_memory_path(workspace: str | Path) -> Path:
    """Return the canonical path for the project's research memory ledger."""
    return Path(workspace) / RESEARCH_MEMORY_DIR_NAME / RESEARCH_MEMORY_FILE_NAME


def _lock_path(workspace: Path) -> Path:
    return workspace / RESEARCH_MEMORY_DIR_NAME / RESEARCH_MEMORY_LOCK_NAME


def _assert_safe_ledger_paths(root: Path, ledger_path: Path) -> None:
    parent = ledger_path.parent
    if parent.exists() or parent.is_symlink():
        reject_link_ancestors(parent)
        meta = parent.lstat()
        if is_link_metadata(meta) or not parent.is_dir():
            raise ValueError("Research memory directory is not a safe regular directory")
    else:
        reject_link_ancestors(root)
    if ledger_path.exists() or ledger_path.is_symlink():
        meta = ledger_path.lstat()
        if is_link_metadata(meta) or not ledger_path.is_file():
            raise ValueError("Research memory ledger must be a regular file, not a symlink")
        reject_link_ancestors(ledger_path)


def _empty_ledger(project_id: str) -> dict[str, Any]:
    return {
        "schema_version": RESEARCH_MEMORY_SCHEMA_VERSION,
        "project_id": project_id,
        "records": [],
        "proposals": [],
        "seen_proposal_keys": [],
    }


def _load_ledger_unlocked(
    root: Path,
    project_id: str,
) -> tuple[list[ExperimentRecord], list[ReconsiderationProposal], list[str]]:
    ledger_path = research_memory_path(root)
    _assert_safe_ledger_paths(root, ledger_path)
    if not ledger_path.exists():
        return [], [], []
    with open_artifact_file(ledger_path) as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict) or raw.get("schema_version") != RESEARCH_MEMORY_SCHEMA_VERSION:
        raise ValueError("Research memory ledger schema is invalid or unsupported")
    ledger_pid = raw.get("project_id")
    if ledger_pid != project_id:
        raise ProjectGateError(
            "project_mismatch",
            "Research memory ledger belongs to a different project.",
            expected_project_id=project_id,
            actual_project_id=str(ledger_pid) if ledger_pid is not None else None,
        )
    raw_records = raw.get("records")
    raw_proposals = raw.get("proposals")
    raw_seen = raw.get("seen_proposal_keys")
    if not isinstance(raw_records, list) or not isinstance(raw_proposals, list) or not isinstance(raw_seen, list):
        raise TypeError("Research memory ledger structure is malformed")
    records: list[ExperimentRecord] = []
    seen_record_ids: set[str] = set()
    for item in raw_records:
        rec = ExperimentRecord.from_dict(item)
        if rec.project_id != project_id:
            raise ProjectGateError(
                "project_mismatch",
                "Research memory ledger contains a record from another project.",
                expected_project_id=project_id,
                actual_project_id=rec.project_id,
            )
        if rec.record_id in seen_record_ids:
            raise ValueError(f"Corrupt research memory ledger: duplicate record_id {rec.record_id!r}")
        seen_record_ids.add(rec.record_id)
        records.append(rec)
    proposals: list[ReconsiderationProposal] = []
    for item in raw_proposals:
        prop = ReconsiderationProposal.from_dict(item)
        if prop.project_id != project_id:
            raise ProjectGateError(
                "project_mismatch",
                "Research memory ledger contains a proposal from another project.",
                expected_project_id=project_id,
                actual_project_id=prop.project_id,
            )
        proposals.append(prop)
    seen_keys = [str(key) for key in raw_seen if isinstance(key, str)]
    return records, proposals, seen_keys


def _write_ledger_unlocked(
    root: Path,
    project_id: str,
    records: Sequence[ExperimentRecord],
    proposals: Sequence[ReconsiderationProposal],
    seen_keys: Sequence[str],
) -> None:
    ledger_path = research_memory_path(root)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    _assert_safe_ledger_paths(root, ledger_path)
    payload = _empty_ledger(project_id)
    payload["records"] = [rec.to_dict() for rec in records]
    payload["proposals"] = [prop.to_dict() for prop in proposals]
    payload["seen_proposal_keys"] = sorted(dict.fromkeys(seen_keys))
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
    atomic_write_text(ledger_path, encoded)


def compute_comparability_limits(
    prior: ExperimentConditions,
    followup: ExperimentConditions,
) -> tuple[str, ...]:
    """Identify condition deltas that limit direct comparison with a prior run."""
    notes: list[str] = []
    for field_name in _COMPARABILITY_FIELDS:
        old_val = getattr(prior, field_name)
        new_val = getattr(followup, field_name)
        if old_val != new_val:
            notes.append(f"{field_name} changed: {old_val!r} -> {new_val!r}")
    return tuple(notes)


def record_experiment(
    workspace: str | Path,
    project_id: str,
    record: ExperimentRecord,
) -> ExperimentRecord:
    """Append an immutable experiment record to the project's research memory ledger."""
    if not isinstance(record, ExperimentRecord):
        raise TypeError("record must be an ExperimentRecord instance")
    root = Path(workspace)
    identity = verify_project_target(
        root,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    if record.project_id != identity.project_id:
        raise ProjectGateError(
            "project_mismatch",
            "ExperimentRecord.project_id does not match the authorized project.",
            expected_project_id=identity.project_id,
            actual_project_id=record.project_id,
        )
    lock_file = _lock_path(root)
    if lock_file.parent.exists() or lock_file.parent.is_symlink():
        reject_link_ancestors(lock_file.parent)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with LocalFileLock(lock_file, timeout=10):
        records, proposals, seen_keys = _load_ledger_unlocked(root, identity.project_id)
        by_id = {rec.record_id: rec for rec in records}
        if record.record_id in by_id:
            raise ValueError(
                f"Record {record.record_id!r} already exists; research memory ledger is immutable append-only"
            )
        final_record = record
        if record.followup_of is not None:
            prior = by_id.get(record.followup_of)
            if prior is None:
                raise ValueError(
                    f"followup_of target {record.followup_of!r} not found in project {identity.project_id!r}"
                )
            computed = compute_comparability_limits(prior.conditions, record.conditions)
            merged = tuple(dict.fromkeys([*computed, *record.comparability_limits]))
            if merged != record.comparability_limits:
                final_record = ExperimentRecord(
                    record_id=record.record_id,
                    project_id=record.project_id,
                    source=record.source,
                    hypothesis=record.hypothesis,
                    outcome=record.outcome,
                    method_tags=record.method_tags,
                    conditions=record.conditions,
                    metrics=record.metrics,
                    error_class=record.error_class,
                    hypothesis_falsified=record.hypothesis_falsified,
                    evidence_refs=record.evidence_refs,
                    recorded_at=record.recorded_at,
                    agent_id=record.agent_id,
                    followup_of=record.followup_of,
                    comparability_limits=merged,
                )
        records.append(final_record)
        verify_project_target(
            root,
            expected_project_id=project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        _write_ledger_unlocked(root, identity.project_id, records, proposals, seen_keys)
    return final_record


def list_experiments(workspace: str | Path, project_id: str) -> list[ExperimentRecord]:
    """Return all immutable experiment records for ``project_id``."""
    root = Path(workspace)
    identity = verify_project_target(
        root,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    records, _proposals, _seen = _load_ledger_unlocked(root, identity.project_id)
    verify_project_target(
        root,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    return records


def get_experiment(workspace: str | Path, project_id: str, record_id: str) -> ExperimentRecord | None:
    """Look up a single experiment record by ``record_id`` within ``project_id``."""
    target_id = _validate_safe_id(record_id, "record_id")
    for rec in list_experiments(workspace, project_id):
        if rec.record_id == target_id:
            return rec
    return None


def _estimate_reduced_vram_mb(peak_vram_mb: int, event: ChangeEvent) -> int:
    estimated = peak_vram_mb
    if event.vram_reduction_ratio is not None:
        estimated = math.ceil(estimated * (1.0 - event.vram_reduction_ratio))
    if event.reduces_vram_mb is not None:
        estimated = max(0, estimated - event.reduces_vram_mb)
    return estimated


def _tag_overlap(record_tags: tuple[str, ...], event_tags: tuple[str, ...]) -> tuple[str, ...]:
    if not record_tags or not event_tags:
        return ()
    return tuple(sorted(set(record_tags) & set(event_tags)))


def _evaluate_record_against_event(
    project_id: str,
    record: ExperimentRecord,
    event: ChangeEvent,
    created_at: str,
) -> ReconsiderationProposal | None:
    overlap = _tag_overlap(record.method_tags, event.method_tags)
    tags_match = bool(overlap) if event.method_tags else True
    cond = record.conditions

    if event.event_type == ChangeEventType.NEW_PAPER:
        if not event.has_vram_reduction():
            return None
        if event.method_tags and not overlap:
            return None
        if record.outcome == ExperimentOutcome.WORSE:
            return ReconsiderationProposal(
                proposal_id=_stable_proposal_id(project_id, record.record_id, event.event_id),
                project_id=project_id,
                record_id=record.record_id,
                event_id=event.event_id,
                event_type=event.event_type,
                decision=ProposalDecision.NOT_REOPENED_QUALITY_REGRESSION,
                previous_outcome=record.outcome,
                previous_error_class=record.error_class,
                changed_conditions=(),
                rationale=(
                    f"Completed run {record.record_id} ended with WORSE (quality regression, "
                    f"hypothesis_falsified={record.hypothesis_falsified}); memory-reducing paper "
                    f"{event.title!r} does not claim to reverse a quality regression."
                ),
                created_at=created_at,
                auto_execute=False,
                requires_user_approval=True,
                available_vram_mb=cond.vram_mb,
            )
        if record.outcome == ExperimentOutcome.TECHNICAL_ERROR and record.error_class == ErrorClass.OOM:
            peak = cond.peak_vram_required_mb
            avail = cond.vram_mb
            if peak is not None and avail is not None:
                estimated = _estimate_reduced_vram_mb(peak, event)
                if estimated > avail:
                    return None
                changes = [
                    (
                        f"peak_vram_required_mb reduced from {peak} MB to ~{estimated} MB "
                        f"(fits within available vram_mb={avail} MB)"
                    )
                ]
                if overlap:
                    changes.append(f"matching method_tags: {', '.join(overlap)}")
                return ReconsiderationProposal(
                    proposal_id=_stable_proposal_id(project_id, record.record_id, event.event_id),
                    project_id=project_id,
                    record_id=record.record_id,
                    event_id=event.event_id,
                    event_type=event.event_type,
                    decision=ProposalDecision.PROPOSED,
                    previous_outcome=record.outcome,
                    previous_error_class=record.error_class,
                    changed_conditions=tuple(changes),
                    rationale=(
                        f"Prior OOM run {record.record_id} did not falsify the hypothesis. "
                        f"Paper {event.title!r} reduces estimated peak VRAM from {peak} MB to "
                        f"~{estimated} MB, below available {avail} MB. Requires user approval to retry."
                    ),
                    created_at=created_at,
                    auto_execute=False,
                    requires_user_approval=True,
                    estimated_vram_mb=estimated,
                    available_vram_mb=avail,
                )
            changes = ["paper reports VRAM reduction for an OOM run with unknown peak_vram_required_mb"]
            if event.reduces_vram_mb is not None:
                changes.append(f"reduces_vram_mb={event.reduces_vram_mb}")
            if event.vram_reduction_ratio is not None:
                changes.append(f"vram_reduction_ratio={event.vram_reduction_ratio:.2f}")
            if overlap:
                changes.append(f"matching method_tags: {', '.join(overlap)}")
            return ReconsiderationProposal(
                proposal_id=_stable_proposal_id(project_id, record.record_id, event.event_id),
                project_id=project_id,
                record_id=record.record_id,
                event_id=event.event_id,
                event_type=event.event_type,
                decision=ProposalDecision.PROPOSED,
                previous_outcome=record.outcome,
                previous_error_class=record.error_class,
                changed_conditions=tuple(changes),
                rationale=(
                    f"Prior OOM run {record.record_id} did not falsify the hypothesis. "
                    f"Paper {event.title!r} reports memory savings that may resolve the OOM. "
                    "Requires user approval to retry."
                ),
                created_at=created_at,
                auto_execute=False,
                requires_user_approval=True,
                available_vram_mb=avail,
            )
        return None

    if event.event_type == ChangeEventType.HARDWARE_UPGRADE:
        if not tags_match:
            return None
        new_vram = event.new_vram_mb
        if new_vram is None:
            return None
        if record.outcome == ExperimentOutcome.WORSE:
            return ReconsiderationProposal(
                proposal_id=_stable_proposal_id(project_id, record.record_id, event.event_id),
                project_id=project_id,
                record_id=record.record_id,
                event_id=event.event_id,
                event_type=event.event_type,
                decision=ProposalDecision.NOT_REOPENED_QUALITY_REGRESSION,
                previous_outcome=record.outcome,
                previous_error_class=record.error_class,
                changed_conditions=(),
                rationale=(
                    f"Completed run {record.record_id} ended with WORSE (quality regression, "
                    f"hypothesis_falsified={record.hypothesis_falsified}); hardware upgrade "
                    f"to {new_vram} MB VRAM does not address a quality regression."
                ),
                created_at=created_at,
                auto_execute=False,
                requires_user_approval=True,
                available_vram_mb=new_vram,
            )
        if record.outcome == ExperimentOutcome.TECHNICAL_ERROR and record.error_class == ErrorClass.OOM:
            old_vram = cond.vram_mb
            peak = cond.peak_vram_required_mb
            if old_vram is not None and new_vram <= old_vram:
                return None
            if peak is not None and new_vram < peak:
                return None
            desc = (
                f"vram_mb increased from {old_vram} MB to {new_vram} MB"
                if old_vram is not None
                else f"vram_mb upgraded to {new_vram} MB"
            )
            if peak is not None:
                desc += f" (meets peak_vram_required_mb={peak} MB)"
            return ReconsiderationProposal(
                proposal_id=_stable_proposal_id(project_id, record.record_id, event.event_id),
                project_id=project_id,
                record_id=record.record_id,
                event_id=event.event_id,
                event_type=event.event_type,
                decision=ProposalDecision.PROPOSED,
                previous_outcome=record.outcome,
                previous_error_class=record.error_class,
                changed_conditions=(desc,),
                rationale=(
                    f"Prior OOM run {record.record_id} did not falsify the hypothesis. "
                    f"Hardware upgrade {event.title!r}: {desc}. Requires user approval to retry."
                ),
                created_at=created_at,
                auto_execute=False,
                requires_user_approval=True,
                estimated_vram_mb=peak,
                available_vram_mb=new_vram,
            )
        return None

    if event.event_type == ChangeEventType.DATASET_UPDATE:
        if not tags_match or event.new_dataset_version is None:
            return None
        if cond.dataset_version == event.new_dataset_version:
            return None
        if record.outcome == ExperimentOutcome.BETTER:
            return None
        old_ds = cond.dataset_version or "unspecified"
        return ReconsiderationProposal(
            proposal_id=_stable_proposal_id(project_id, record.record_id, event.event_id),
            project_id=project_id,
            record_id=record.record_id,
            event_id=event.event_id,
            event_type=event.event_type,
            decision=ProposalDecision.PROPOSED,
            previous_outcome=record.outcome,
            previous_error_class=record.error_class,
            changed_conditions=(f"dataset_version changed from {old_ds} to {event.new_dataset_version}",),
            rationale=(
                f"Dataset updated ({old_ds} -> {event.new_dataset_version}) under event {event.title!r}. "
                f"Prior record {record.record_id} ({record.outcome.value}) remains immutable; "
                "a follow-up requires user approval."
            ),
            created_at=created_at,
            auto_execute=False,
            requires_user_approval=True,
        )

    if event.event_type == ChangeEventType.MODEL_UPDATE:
        if not tags_match or event.new_base_model_id is None:
            return None
        if cond.base_model_id == event.new_base_model_id:
            return None
        if record.outcome == ExperimentOutcome.BETTER:
            return None
        old_model = cond.base_model_id or "unspecified"
        return ReconsiderationProposal(
            proposal_id=_stable_proposal_id(project_id, record.record_id, event.event_id),
            project_id=project_id,
            record_id=record.record_id,
            event_id=event.event_id,
            event_type=event.event_type,
            decision=ProposalDecision.PROPOSED,
            previous_outcome=record.outcome,
            previous_error_class=record.error_class,
            changed_conditions=(f"base_model_id changed from {old_model} to {event.new_base_model_id}",),
            rationale=(
                f"Base model updated ({old_model} -> {event.new_base_model_id}) under event {event.title!r}. "
                f"Prior record {record.record_id} ({record.outcome.value}) remains immutable; "
                "a follow-up requires user approval."
            ),
            created_at=created_at,
            auto_execute=False,
            requires_user_approval=True,
        )

    return None


def propose_reconsiderations(
    workspace: str | Path,
    project_id: str,
    event: ChangeEvent,
    *,
    include_skipped: bool = False,
) -> list[ReconsiderationProposal]:
    """Match a ``ChangeEvent`` against project history and persist deduplicated proposals.

    Never auto-executes retries (``auto_execute=False``, ``requires_user_approval=True``).
    Calling again with the same ``event.event_id`` produces zero duplicate proposals.
    """
    if not isinstance(event, ChangeEvent):
        raise TypeError("event must be a ChangeEvent instance")
    root = Path(workspace)
    identity = verify_project_target(
        root,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    lock_file = _lock_path(root)
    if lock_file.parent.exists() or lock_file.parent.is_symlink():
        reject_link_ancestors(lock_file.parent)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with LocalFileLock(lock_file, timeout=10):
        records, proposals, seen_keys = _load_ledger_unlocked(root, identity.project_id)
        if not records:
            return []
        seen_set = set(seen_keys)
        new_proposals: list[ReconsiderationProposal] = []
        created_at = _utc_now_iso()
        for record in records:
            key = _proposal_key(record.record_id, event.event_id)
            if key in seen_set:
                continue
            proposal = _evaluate_record_against_event(identity.project_id, record, event, created_at)
            if proposal is None:
                continue
            seen_set.add(key)
            seen_keys.append(key)
            proposals.append(proposal)
            new_proposals.append(proposal)
        if new_proposals:
            verify_project_target(
                root,
                expected_project_id=project_id,
                require_expected=True,
                require_persisted_identity=True,
            )
            _write_ledger_unlocked(root, identity.project_id, records, proposals, seen_keys)
    if include_skipped:
        return new_proposals
    return [prop for prop in new_proposals if prop.decision == ProposalDecision.PROPOSED]


def list_reconsideration_proposals(
    workspace: str | Path,
    project_id: str,
    *,
    include_skipped: bool = False,
) -> list[ReconsiderationProposal]:
    """Return persisted reconsideration proposals for ``project_id``."""
    root = Path(workspace)
    identity = verify_project_target(
        root,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    _records, proposals, _seen = _load_ledger_unlocked(root, identity.project_id)
    verify_project_target(
        root,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    if include_skipped:
        return proposals
    return [prop for prop in proposals if prop.decision == ProposalDecision.PROPOSED]


def query_research_memory(
    workspace: str | Path,
    project_id: str,
    *,
    query: str = "",
    sources: Sequence[ExperimentSource | str] | None = None,
    outcomes: Sequence[ExperimentOutcome | str] | None = None,
    error_classes: Sequence[ErrorClass | str] | None = None,
    method_tags: Sequence[str] | None = None,
    recorded_by: str | None = None,
    caller_agent_id: str | None = None,
    include_skipped_proposals: bool = False,
    limit: int = 20,
) -> dict[str, Any]:
    """Retrieve compact reference-only summaries scoped strictly to ``project_id``.

    Callable seamlessly by any ``caller_agent_id`` without filtering out prior agents'
    records. Never returns raw chat transcripts, secrets, API keys, or holdout data.
    """
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Invalid research memory limit")
    if caller_agent_id is not None:
        _validate_safe_id(caller_agent_id, "caller_agent_id")
    source_filter = (
        {_coerce_enum(ExperimentSource, item, "sources") for item in sources} if sources is not None else None
    )
    outcome_filter = (
        {_coerce_enum(ExperimentOutcome, item, "outcomes") for item in outcomes}
        if outcomes is not None
        else None
    )
    error_filter = (
        {_coerce_enum(ErrorClass, item, "error_classes") for item in error_classes}
        if error_classes is not None
        else None
    )
    tag_filter = set(_normalize_tags(method_tags)) if method_tags is not None else None
    recorded_by_filter = _validate_safe_id(recorded_by, "recorded_by") if recorded_by is not None else None

    root = Path(workspace)
    identity = verify_project_target(
        root,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    records, proposals, _seen = _load_ledger_unlocked(root, identity.project_id)
    needle = query.strip().casefold()

    matched_records: list[dict[str, Any]] = []
    for rec in sorted(records, key=lambda r: (r.recorded_at, r.record_id), reverse=True):
        if source_filter is not None and rec.source not in source_filter:
            continue
        if outcome_filter is not None and rec.outcome not in outcome_filter:
            continue
        if error_filter is not None and rec.error_class not in error_filter:
            continue
        if tag_filter is not None and not tag_filter.issubset(set(rec.method_tags)):
            continue
        if recorded_by_filter is not None and rec.agent_id != recorded_by_filter:
            continue
        summary = rec.to_summary_dict()
        if needle:
            haystack = " ".join(
                [
                    summary["record_id"],
                    summary["source"],
                    summary["hypothesis"],
                    summary["outcome"],
                    summary["error_class"],
                    summary["agent_id"],
                    *summary["method_tags"],
                    *summary["evidence_refs"],
                    str(summary["conditions"]["hardware_label"]),
                    str(summary["conditions"]["base_model_id"]),
                    str(summary["conditions"]["dataset_version"]),
                ]
            ).casefold()
            if needle not in haystack:
                continue
        matched_records.append(summary)

    matched_proposals: list[dict[str, Any]] = []
    for prop in sorted(proposals, key=lambda p: (p.created_at, p.proposal_id), reverse=True):
        if not include_skipped_proposals and prop.decision != ProposalDecision.PROPOSED:
            continue
        if needle:
            haystack = " ".join(
                [
                    prop.proposal_id,
                    prop.record_id,
                    prop.event_id,
                    prop.event_type.value,
                    prop.decision.value,
                    prop.rationale,
                    *prop.changed_conditions,
                ]
            ).casefold()
            if needle not in haystack:
                continue
        matched_proposals.append(prop.to_dict())

    verify_project_target(
        root,
        expected_project_id=project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    return {
        "schema_version": RESEARCH_MEMORY_SCHEMA_VERSION,
        "project_id": identity.project_id,
        "records": matched_records[:limit],
        "proposals": matched_proposals[:limit],
        "total_records": len(matched_records),
        "total_proposals": len(matched_proposals),
        "truncated": len(matched_records) > limit or len(matched_proposals) > limit,
    }


__all__ = [
    "RESEARCH_MEMORY_DIR_NAME",
    "RESEARCH_MEMORY_FILE_NAME",
    "RESEARCH_MEMORY_SCHEMA_VERSION",
    "ChangeEvent",
    "ChangeEventType",
    "ErrorClass",
    "ExperimentConditions",
    "ExperimentOutcome",
    "ExperimentRecord",
    "ExperimentSource",
    "ProposalDecision",
    "ReconsiderationProposal",
    "compute_comparability_limits",
    "get_experiment",
    "list_experiments",
    "list_reconsideration_proposals",
    "propose_reconsiderations",
    "query_research_memory",
    "record_experiment",
    "research_memory_path",
]
