"""Opt-in cross-project knowledge transfer governance (DF-147, Option C).

Enforces default-deny isolation across DataForge projects with explicit,
human-controlled, revocable grants and proposal-only transfer workflows:

- **Default-deny:** No grant means zero access. Same-project self-grants are
  rejected. Only human actors may create or revoke grants.
- **Zero scanning without active grant:** ``discover_transferable_candidates``
  and ``propose_knowledge_transfer`` verify an active, non-expired, non-revoked
  grant covering the requested category *before* opening, stat'ing, or scanning
  any source project workspace or ledger. Denied attempts emit a metadata-only
  audit event containing zero source record contents.
- **Proposal-only (no auto-copy):** Proposals enforce ``auto_copy=False`` and
  ``requires_user_approval=True``, carrying redacted summary-only payloads and
  explicit source provenance. Raw dataset rows, holdout data, secrets, and
  local filesystem paths are stripped or rejected. Negative/``WORSE`` lessons
  are preserved faithfully.
- **Human decision & instant revocation:** Approvals require
  ``actor_kind == "human"`` and re-verify at approval time that the grant is
  still active and matches the proposal's ``grant_version`` before writing a
  reference-only entry into the target project ledger. Revoking a grant
  immediately bumps the monotonic version, invalidates all pending proposals
  from that grant (``REVOKED_INVALIDATED``), and blocks future reads/approvals.
- **Atomic durable persistence:** Uses ``LocalFileLock``, symlink refusal via
  ``security.paths``, and atomic sibling temp-file replacement. Audit events
  are append-only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..security.paths import (
    atomic_write_text,
    is_link_metadata,
    open_artifact_file,
    reject_link_ancestors,
)
from ..security.project_gate import ProjectGateError, verify_project_target
from ..state.locks import LocalFileLock
from .local_long_memory import default_redact_text
from .research_memory import (
    _SECRET_VALUE_RE,
    _SENSITIVE_KEY_RE,
    RESEARCH_MEMORY_DIR_NAME,
    ErrorClass,
    ExperimentOutcome,
    ExperimentRecord,
    _coerce_enum,
    _utc_now_iso,
    _validate_bounded_text,
    _validate_iso_timestamp,
    _validate_safe_id,
    get_experiment,
    list_experiments,
)

TRANSFER_GOVERNANCE_SCHEMA_VERSION = 1
TRANSFER_LEDGER_SCHEMA_VERSION = 1
TRANSFER_GOVERNANCE_FILE_NAME = "transfer_governance.json"
TRANSFER_GOVERNANCE_LOCK_NAME = ".transfer_governance.lock"
TRANSFER_TARGET_LEDGER_FILE_NAME = "cross_project_transfers.json"
TRANSFER_TARGET_LEDGER_LOCK_NAME = ".cross_project_transfers.lock"

_MAX_REASON_CHARS = 512
_MAX_EVIDENCE_REFS = 64
_MAX_TAGS = 64
_MAX_COMPARABILITY_NOTES = 64

_TRANSFER_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|credential|private[_-]?key|"
    r"transcript|chat|holdout|raw[_-]?row|raw[_-]?data|dataset[_-]?row|"
    r"sample[_-]?text|validation[_-]?row|eval[_-]?row|raw[_-]?output|prompt|"
    r"authorization|local[_-]?path|file[_-]?path|workspace|source[_-]?path|"
    r"target[_-]?path|data[_-]?path|dir(?:ectory)?$)",
    re.IGNORECASE,
)

_ALLOWED_HYPERPARAM_KEYS: frozenset[str] = frozenset(
    {
        "alpha",
        "batch_size",
        "beta1",
        "beta2",
        "dropout",
        "epochs",
        "eval_steps",
        "grad_accum",
        "grad_clip",
        "gradient_accumulation_steps",
        "gradient_checkpointing",
        "kv_cache_bits",
        "learning_rate",
        "lora_alpha",
        "lora_dropout",
        "lora_r",
        "lr",
        "max_grad_norm",
        "max_seq_len",
        "max_steps",
        "micro_batch_size",
        "num_epochs",
        "peak_vram_required_mb",
        "quant_bits",
        "rank",
        "save_steps",
        "seed",
        "seq_len",
        "temperature",
        "top_k",
        "top_p",
        "vram_mb",
        "warmup_ratio",
        "warmup_steps",
        "weight_decay",
    }
)

_LOCAL_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"file://[^\s\"'`),;\]]+", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9.])/(?:Users|home|private|tmp|var|opt|etc|mnt|media|root)/[^\s\"'`),;\]]+"),
    re.compile(r"(?<![A-Za-z0-9_.-])~/[^\s\"'`),;\]]+"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\[^\s\"'`),;\]]+"),
    re.compile(
        r"(?<![A-Za-z0-9_])[A-Za-z]:/(?:Users|home|tmp|var|data|projects|workspace)/[^\s\"'`),;\]]+",
        re.IGNORECASE,
    ),
)

_RAW_DATA_FRAGMENT_RE = re.compile(
    r"""(?i)(?:"?(?:raw_row|raw_data|dataset_row|holdout_row|holdout_data|sample_text|transcript)"?\s*[:=]\s*(?:\{[^}]*\}|\[[^\]]*\]|"[^"]*"|'[^']*'|[^\s,;]+))"""
)

_FORBIDDEN_REF_SUBSTRINGS: tuple[str, ...] = (
    "holdout",
    "raw_row",
    "raw_data",
    "dataset_row",
    "sample_text",
    "transcript",
    "secret",
    "credential",
    "private_key",
)


class TransferCategory(StrEnum):
    """Explicit allowlist of transferable knowledge summary categories."""

    LESSON_SUMMARY = "lesson_summary"
    HYPERPARAM_RANGE = "hyperparam_range"
    FAILURE_PATTERN = "failure_pattern"


ALLOWED_TRANSFER_CATEGORIES: frozenset[TransferCategory] = frozenset(TransferCategory)

FORBIDDEN_TRANSFER_CATEGORIES: frozenset[str] = frozenset(
    {
        "raw_dataset",
        "raw_rows",
        "raw_data",
        "dataset_rows",
        "holdout",
        "holdout_data",
        "holdout_rows",
        "secret",
        "secrets",
        "credential",
        "credentials",
        "local_path",
        "local_paths",
        "transcript",
        "chat_transcript",
    }
)


class TransferProposalStatus(StrEnum):
    """Lifecycle states for a cross-project knowledge transfer proposal."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    REVOKED_INVALIDATED = "REVOKED_INVALIDATED"


class TransferAuditEventType(StrEnum):
    """Append-only governance audit event categories."""

    GRANT_CREATED = "grant_created"
    GRANT_DENIED = "grant_denied"
    GRANT_REVOKED = "grant_revoked"
    REVOCATION_DENIED = "revocation_denied"
    DISCOVERY_ALLOWED = "discovery_allowed"
    DISCOVERY_DENIED = "discovery_denied"
    PROPOSAL_CREATED = "proposal_created"
    PROPOSAL_DENIED = "proposal_denied"
    PROPOSAL_APPROVED = "proposal_approved"
    PROPOSAL_APPROVAL_DENIED = "proposal_approval_denied"
    PROPOSAL_REJECTED = "proposal_rejected"
    PROPOSAL_REJECTION_DENIED = "proposal_rejection_denied"
    PROPOSAL_INVALIDATED = "proposal_invalidated"


class TransferPermissionDeniedError(PermissionError):
    """Fail-closed authorization error raised when cross-project access is denied."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        source_project_id: str | None = None,
        target_project_id: str | None = None,
        grant_id: str | None = None,
        category: str | None = None,
    ) -> None:
        self.code = code
        self.source_project_id = source_project_id
        self.target_project_id = target_project_id
        self.grant_id = grant_id
        self.category = category
        super().__init__(message)


def _normalize_timestamp(value: str | datetime | None) -> str:
    if value is None:
        return _utc_now_iso()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("datetime timestamp must be timezone-aware")
        return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return _validate_iso_timestamp(value, "timestamp")


def _parse_utc(value: str) -> datetime:
    cleaned = _validate_iso_timestamp(value, "timestamp")
    return datetime.fromisoformat(cleaned).astimezone(UTC)


def _validate_actor_kind(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("actor_kind must be a string")
    cleaned = value.strip().lower()
    if not cleaned or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", cleaned):
        raise ValueError("Invalid actor_kind")
    return cleaned


def _contains_local_path(text: str) -> bool:
    return any(pattern.search(text) for pattern in _LOCAL_PATH_PATTERNS)


def redact_transfer_text(text: str) -> str:
    """Redact secrets, credentials, raw-data fragments, and local paths from text."""
    cleaned = default_redact_text(str(text or ""))
    cleaned = _SECRET_VALUE_RE.sub("[REDACTED_SECRET]", cleaned)
    cleaned = _RAW_DATA_FRAGMENT_RE.sub("[REDACTED_RAW_DATA]", cleaned)
    for pattern in _LOCAL_PATH_PATTERNS:
        cleaned = pattern.sub("[REDACTED_PATH]", cleaned)
    return cleaned


def filter_transfer_evidence_refs(refs: Sequence[str]) -> tuple[str, ...]:
    """Keep only safe, opaque evidence references free of secrets, holdouts, and paths."""
    safe: list[str] = []
    for ref in refs:
        if not isinstance(ref, str):
            continue
        cleaned = ref.strip()
        if not cleaned or "\x00" in cleaned:
            continue
        lowered = cleaned.casefold()
        if any(marker in lowered for marker in _FORBIDDEN_REF_SUBSTRINGS):
            continue
        if _SECRET_VALUE_RE.search(cleaned) or _contains_local_path(cleaned):
            continue
        if default_redact_text(cleaned) != cleaned:
            continue
        safe.append(cleaned)
        if len(safe) >= _MAX_EVIDENCE_REFS:
            break
    return tuple(dict.fromkeys(safe))


def _coerce_categories(
    raw: Iterable[TransferCategory | str],
    *,
    field_name: str = "allowed_categories",
    source_project_id: str | None = None,
    target_project_id: str | None = None,
) -> frozenset[TransferCategory]:
    if isinstance(raw, (str, bytes)):
        raise TypeError(f"{field_name} must be a collection of TransferCategory values")
    items = list(raw)
    if not items:
        raise ValueError(f"{field_name} must not be empty")
    categories: set[TransferCategory] = set()
    for item in items:
        if isinstance(item, TransferCategory):
            categories.add(item)
            continue
        if not isinstance(item, str):
            raise TypeError(f"{field_name} entries must be strings or TransferCategory values")
        normalized = item.strip().lower()
        if normalized in FORBIDDEN_TRANSFER_CATEGORIES:
            raise TransferPermissionDeniedError(
                "forbidden_category",
                f"Category {normalized!r} is strictly forbidden from cross-project transfer.",
                source_project_id=source_project_id,
                target_project_id=target_project_id,
                category=normalized,
            )
        try:
            categories.add(TransferCategory(normalized))
        except ValueError as exc:
            valid = ", ".join(c.value for c in TransferCategory)
            raise TransferPermissionDeniedError(
                "invalid_category",
                f"Category {normalized!r} is not transferable; allowed categories: {valid}.",
                source_project_id=source_project_id,
                target_project_id=target_project_id,
                category=normalized,
            ) from exc
    return frozenset(categories)


def _safe_tags(tags: Sequence[str]) -> list[str]:
    result: list[str] = []
    for tag in tags:
        redacted = redact_transfer_text(tag).strip()
        if not redacted or "[REDACTED" in redacted:
            continue
        lowered = redacted.casefold()
        if any(marker in lowered for marker in _FORBIDDEN_REF_SUBSTRINGS):
            continue
        result.append(redacted)
        if len(result) >= _MAX_TAGS:
            break
    return list(dict.fromkeys(result))


def _safe_conditions_summary(record: ExperimentRecord) -> dict[str, Any]:
    cond = record.conditions
    summary: dict[str, Any] = {
        "hardware_label": redact_transfer_text(cond.hardware_label),
        "vram_mb": cond.vram_mb,
        "peak_vram_required_mb": cond.peak_vram_required_mb,
        "base_model_id": redact_transfer_text(cond.base_model_id),
        "dataset_version": redact_transfer_text(cond.dataset_version),
    }
    return {k: v for k, v in summary.items() if v not in ("", None)}


def _safe_numeric_metrics(metrics: Mapping[str, Any]) -> dict[str, int | float | bool]:
    safe: dict[str, int | float | bool] = {}
    for key, val in sorted(metrics.items()):
        if not isinstance(key, str) or _SENSITIVE_KEY_RE.search(key) or _TRANSFER_SENSITIVE_KEY_RE.search(key):
            continue
        if isinstance(val, (bool, int)) or (isinstance(val, float) and math.isfinite(val)):
            safe[key] = val
    return safe


def _extract_safe_hyperparameters(record: ExperimentRecord) -> dict[str, int | float | bool]:
    params: dict[str, int | float | bool] = {}
    cond = record.conditions
    if cond.vram_mb is not None:
        params["vram_mb"] = cond.vram_mb
    if cond.peak_vram_required_mb is not None:
        params["peak_vram_required_mb"] = cond.peak_vram_required_mb
    for mapping in (cond.extra, record.metrics):
        for key, val in sorted(mapping.items()):
            if not isinstance(key, str):
                continue
            normalized = key.strip().lower()
            if normalized not in _ALLOWED_HYPERPARAM_KEYS:
                continue
            if _SENSITIVE_KEY_RE.search(normalized) or _TRANSFER_SENSITIVE_KEY_RE.search(normalized):
                continue
            if isinstance(val, (bool, int)) or (isinstance(val, float) and math.isfinite(val)):
                params[normalized] = val
    return dict(sorted(params.items()))


def _build_redacted_payload(record: ExperimentRecord, category: TransferCategory) -> dict[str, Any]:
    """Project an ExperimentRecord into a redacted, summary-only payload for a category."""
    limits = [redact_transfer_text(note) for note in record.comparability_limits[:_MAX_COMPARABILITY_NOTES]]
    tags = _safe_tags(record.method_tags)
    base_negative = record.outcome in {ExperimentOutcome.WORSE, ExperimentOutcome.NO_IMPROVEMENT}

    if category == TransferCategory.LESSON_SUMMARY:
        return {
            "category": category.value,
            "lesson_summary": redact_transfer_text(record.hypothesis),
            "outcome": record.outcome.value,
            "error_class": record.error_class.value,
            "hypothesis_falsified": record.hypothesis_falsified,
            "negative_lesson": base_negative,
            "method_tags": tags,
            "conditions_summary": _safe_conditions_summary(record),
            "metrics_summary": _safe_numeric_metrics(record.metrics),
            "comparability_limits": limits,
        }

    if category == TransferCategory.HYPERPARAM_RANGE:
        return {
            "category": category.value,
            "outcome": record.outcome.value,
            "error_class": record.error_class.value,
            "hypothesis_falsified": record.hypothesis_falsified,
            "negative_lesson": base_negative,
            "method_tags": tags,
            "hyperparameters": _extract_safe_hyperparameters(record),
            "conditions_summary": _safe_conditions_summary(record),
        }

    # TransferCategory.FAILURE_PATTERN
    return {
        "category": category.value,
        "pattern_summary": redact_transfer_text(record.hypothesis),
        "outcome": record.outcome.value,
        "error_class": record.error_class.value,
        "hypothesis_falsified": record.hypothesis_falsified,
        "is_technical_failure": record.outcome == ExperimentOutcome.TECHNICAL_ERROR,
        "is_quality_regression": record.outcome == ExperimentOutcome.WORSE,
        "negative_lesson": record.outcome
        in {
            ExperimentOutcome.WORSE,
            ExperimentOutcome.NO_IMPROVEMENT,
            ExperimentOutcome.TECHNICAL_ERROR,
            ExperimentOutcome.INSUFFICIENT_EVIDENCE,
        },
        "method_tags": tags,
        "comparability_limits": limits,
    }


def _assert_safe_json_file(root: Path, file_path: Path, label: str) -> None:
    parent = file_path.parent
    if parent.exists() or parent.is_symlink():
        reject_link_ancestors(parent)
        meta = parent.lstat()
        if is_link_metadata(meta) or not parent.is_dir():
            raise ValueError(f"{label} directory is not a safe regular directory")
    elif root.exists() or root.is_symlink():
        reject_link_ancestors(root)
    if file_path.exists() or file_path.is_symlink():
        meta = file_path.lstat()
        if is_link_metadata(meta) or not file_path.is_file():
            raise ValueError(f"{label} must be a regular file, not a symlink")
        reject_link_ancestors(file_path)


def _stable_proposal_id(
    grant_id: str,
    source_project_id: str,
    source_record_id: str,
    target_project_id: str,
    category: TransferCategory,
) -> str:
    raw = f"{grant_id}\x00{source_project_id}\x00{source_record_id}\x00{target_project_id}\x00{category.value}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"xprop-{digest}"


def _stable_transfer_id(proposal_id: str) -> str:
    digest = hashlib.sha256(f"transfer\x00{proposal_id}".encode()).hexdigest()[:16]
    return f"xref-{digest}"


def _next_audit_event_id(seq: int, occurred_at: str, event_type: TransferAuditEventType) -> str:
    digest = hashlib.sha256(f"{seq}\x00{occurred_at}\x00{event_type.value}".encode()).hexdigest()[:12]
    return f"xaud-{seq:06d}-{digest}"


def _safe_audit_details(details: Mapping[str, Any] | None) -> dict[str, Any]:
    if not details:
        return {}
    safe: dict[str, Any] = {}
    for key, val in sorted(details.items()):
        if not isinstance(key, str) or _TRANSFER_SENSITIVE_KEY_RE.search(key) or _SENSITIVE_KEY_RE.search(key):
            continue
        if isinstance(val, (bool, int)) or val is None or (isinstance(val, float) and math.isfinite(val)):
            safe[key] = val
        elif isinstance(val, str):
            safe[key] = redact_transfer_text(val)[:256]
    return safe


@dataclass(frozen=True)
class TransferGrant:
    """Explicit opt-in grant authorizing bounded summary discovery from source to target."""

    grant_id: str
    source_project_id: str
    target_project_id: str
    allowed_categories: frozenset[TransferCategory]
    actor: str
    created_at: str
    actor_kind: str = "human"
    expires_at: str | None = None
    revoked_at: str | None = None
    revoked_by: str | None = None
    revocation_reason: str | None = None
    version: int = 1

    def __post_init__(self) -> None:
        grant_id = _validate_safe_id(self.grant_id, "grant_id")
        source_pid = _validate_safe_id(self.source_project_id, "source_project_id")
        target_pid = _validate_safe_id(self.target_project_id, "target_project_id")
        if source_pid == target_pid:
            raise ValueError("source_project_id and target_project_id must differ for cross-project transfer")
        actor = _validate_safe_id(self.actor, "actor")
        actor_kind = _validate_actor_kind(self.actor_kind)
        if actor_kind != "human":
            raise TransferPermissionDeniedError(
                "non_human_actor",
                "Only human actors may hold or create a TransferGrant.",
                source_project_id=source_pid,
                target_project_id=target_pid,
                grant_id=grant_id,
            )
        categories = _coerce_categories(
            self.allowed_categories,
            source_project_id=source_pid,
            target_project_id=target_pid,
        )
        created_at = _validate_iso_timestamp(self.created_at, "created_at")
        expires_at = _validate_iso_timestamp(self.expires_at, "expires_at") if self.expires_at is not None else None
        if expires_at is not None and _parse_utc(expires_at) <= _parse_utc(created_at):
            raise ValueError("expires_at must be strictly after created_at")
        revoked_at = _validate_iso_timestamp(self.revoked_at, "revoked_at") if self.revoked_at is not None else None
        revoked_by = _validate_safe_id(self.revoked_by, "revoked_by") if self.revoked_by is not None else None
        revocation_reason = (
            _validate_bounded_text(
                redact_transfer_text(self.revocation_reason),
                "revocation_reason",
                required=False,
                max_chars=_MAX_REASON_CHARS,
                reject_secrets=False,
            )
            if self.revocation_reason is not None
            else None
        )
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("version must be a positive integer")

        object.__setattr__(self, "grant_id", grant_id)
        object.__setattr__(self, "source_project_id", source_pid)
        object.__setattr__(self, "target_project_id", target_pid)
        object.__setattr__(self, "allowed_categories", categories)
        object.__setattr__(self, "actor", actor)
        object.__setattr__(self, "actor_kind", actor_kind)
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "expires_at", expires_at)
        object.__setattr__(self, "revoked_at", revoked_at)
        object.__setattr__(self, "revoked_by", revoked_by)
        object.__setattr__(self, "revocation_reason", revocation_reason)

    def is_expired(self, now: str | datetime | None = None) -> bool:
        if self.expires_at is None:
            return False
        return _parse_utc(_normalize_timestamp(now)) >= _parse_utc(self.expires_at)

    def is_active(self, now: str | datetime | None = None) -> bool:
        return self.revoked_at is None and not self.is_expired(now)

    def allows_category(self, category: TransferCategory | str) -> bool:
        if isinstance(category, TransferCategory):
            return category in self.allowed_categories
        if not isinstance(category, str):
            return False
        try:
            return TransferCategory(category.strip().lower()) in self.allowed_categories
        except ValueError:
            return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "grant_id": self.grant_id,
            "source_project_id": self.source_project_id,
            "target_project_id": self.target_project_id,
            "allowed_categories": sorted(c.value for c in self.allowed_categories),
            "actor": self.actor,
            "actor_kind": self.actor_kind,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "revoked_at": self.revoked_at,
            "revoked_by": self.revoked_by,
            "revocation_reason": self.revocation_reason,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TransferGrant:
        if not isinstance(raw, Mapping):
            raise TypeError("TransferGrant entry must be a mapping")
        return cls(
            grant_id=raw.get("grant_id"),  # type: ignore[arg-type]
            source_project_id=raw.get("source_project_id"),  # type: ignore[arg-type]
            target_project_id=raw.get("target_project_id"),  # type: ignore[arg-type]
            allowed_categories=raw.get("allowed_categories") or (),  # type: ignore[arg-type]
            actor=raw.get("actor"),  # type: ignore[arg-type]
            actor_kind=raw.get("actor_kind", "human"),
            created_at=raw.get("created_at"),  # type: ignore[arg-type]
            expires_at=raw.get("expires_at"),
            revoked_at=raw.get("revoked_at"),
            revoked_by=raw.get("revoked_by"),
            revocation_reason=raw.get("revocation_reason"),
            version=raw.get("version", 1),
        )


@dataclass(frozen=True)
class TransferProposal:
    """Proposal-only summary transfer awaiting explicit human approval."""

    proposal_id: str
    grant_id: str
    grant_version: int
    source_project_id: str
    source_record_id: str
    target_project_id: str
    category: TransferCategory
    payload: dict[str, Any]
    source_outcome: ExperimentOutcome
    source_error_class: ErrorClass
    source_hypothesis_falsified: bool
    source_evidence_refs: tuple[str, ...]
    created_at: str
    status: TransferProposalStatus = TransferProposalStatus.PENDING
    auto_copy: bool = False
    requires_user_approval: bool = True
    decided_at: str | None = None
    decided_by: str | None = None
    decision_reason: str | None = None

    def __post_init__(self) -> None:
        if self.auto_copy is not False:
            raise ValueError("TransferProposal must never set auto_copy=True")
        if self.requires_user_approval is not True:
            raise ValueError("TransferProposal must always set requires_user_approval=True")
        if not isinstance(self.source_hypothesis_falsified, bool):
            raise TypeError("source_hypothesis_falsified must be a boolean")
        if isinstance(self.grant_version, bool) or not isinstance(self.grant_version, int) or self.grant_version < 1:
            raise ValueError("grant_version must be a positive integer")
        if not isinstance(self.payload, Mapping):
            raise TypeError("payload must be a mapping")
        object.__setattr__(self, "proposal_id", _validate_safe_id(self.proposal_id, "proposal_id"))
        object.__setattr__(self, "grant_id", _validate_safe_id(self.grant_id, "grant_id"))
        source_pid = _validate_safe_id(self.source_project_id, "source_project_id")
        target_pid = _validate_safe_id(self.target_project_id, "target_project_id")
        if source_pid == target_pid:
            raise ValueError("source_project_id and target_project_id must differ")
        object.__setattr__(self, "source_project_id", source_pid)
        object.__setattr__(self, "target_project_id", target_pid)
        object.__setattr__(self, "source_record_id", _validate_safe_id(self.source_record_id, "source_record_id"))
        object.__setattr__(self, "category", _coerce_enum(TransferCategory, self.category, "category"))
        object.__setattr__(self, "status", _coerce_enum(TransferProposalStatus, self.status, "status"))
        object.__setattr__(
            self,
            "source_outcome",
            _coerce_enum(ExperimentOutcome, self.source_outcome, "source_outcome"),
        )
        object.__setattr__(
            self,
            "source_error_class",
            _coerce_enum(ErrorClass, self.source_error_class, "source_error_class"),
        )
        object.__setattr__(self, "source_evidence_refs", filter_transfer_evidence_refs(self.source_evidence_refs))
        object.__setattr__(self, "payload", json.loads(json.dumps(dict(self.payload), allow_nan=False)))
        object.__setattr__(self, "created_at", _validate_iso_timestamp(self.created_at, "created_at"))
        object.__setattr__(
            self,
            "decided_at",
            _validate_iso_timestamp(self.decided_at, "decided_at") if self.decided_at is not None else None,
        )
        object.__setattr__(
            self,
            "decided_by",
            _validate_safe_id(self.decided_by, "decided_by") if self.decided_by is not None else None,
        )
        object.__setattr__(
            self,
            "decision_reason",
            _validate_bounded_text(
                redact_transfer_text(self.decision_reason),
                "decision_reason",
                required=False,
                max_chars=_MAX_REASON_CHARS,
                reject_secrets=False,
            )
            if self.decision_reason is not None
            else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "grant_id": self.grant_id,
            "grant_version": self.grant_version,
            "source_project_id": self.source_project_id,
            "source_record_id": self.source_record_id,
            "target_project_id": self.target_project_id,
            "category": self.category.value,
            "payload": json.loads(json.dumps(self.payload, allow_nan=False)),
            "source_outcome": self.source_outcome.value,
            "source_error_class": self.source_error_class.value,
            "source_hypothesis_falsified": self.source_hypothesis_falsified,
            "source_evidence_refs": list(self.source_evidence_refs),
            "created_at": self.created_at,
            "status": self.status.value,
            "auto_copy": self.auto_copy,
            "requires_user_approval": self.requires_user_approval,
            "decided_at": self.decided_at,
            "decided_by": self.decided_by,
            "decision_reason": self.decision_reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TransferProposal:
        if not isinstance(raw, Mapping):
            raise TypeError("TransferProposal entry must be a mapping")
        return cls(
            proposal_id=raw.get("proposal_id"),  # type: ignore[arg-type]
            grant_id=raw.get("grant_id"),  # type: ignore[arg-type]
            grant_version=raw.get("grant_version", 1),
            source_project_id=raw.get("source_project_id"),  # type: ignore[arg-type]
            source_record_id=raw.get("source_record_id"),  # type: ignore[arg-type]
            target_project_id=raw.get("target_project_id"),  # type: ignore[arg-type]
            category=raw.get("category"),  # type: ignore[arg-type]
            payload=raw.get("payload") or {},
            source_outcome=raw.get("source_outcome"),  # type: ignore[arg-type]
            source_error_class=raw.get("source_error_class", ErrorClass.NONE.value),  # type: ignore[arg-type]
            source_hypothesis_falsified=raw.get("source_hypothesis_falsified", False),
            source_evidence_refs=tuple(raw.get("source_evidence_refs") or ()),
            created_at=raw.get("created_at"),  # type: ignore[arg-type]
            status=raw.get("status", TransferProposalStatus.PENDING.value),  # type: ignore[arg-type]
            auto_copy=raw.get("auto_copy", False),
            requires_user_approval=raw.get("requires_user_approval", True),
            decided_at=raw.get("decided_at"),
            decided_by=raw.get("decided_by"),
            decision_reason=raw.get("decision_reason"),
        )


@dataclass(frozen=True)
class TransferredKnowledgeRef:
    """Reference-only entry persisted into a target project after human approval."""

    transfer_id: str
    proposal_id: str
    grant_id: str
    grant_version: int
    source_project_id: str
    source_record_id: str
    target_project_id: str
    category: TransferCategory
    source_outcome: ExperimentOutcome
    source_error_class: ErrorClass
    source_hypothesis_falsified: bool
    source_evidence_refs: tuple[str, ...]
    summary_payload: dict[str, Any]
    approved_by: str
    approved_at: str
    reason: str = ""
    reference_only: bool = True

    def __post_init__(self) -> None:
        if self.reference_only is not True:
            raise ValueError("TransferredKnowledgeRef must always have reference_only=True")
        if isinstance(self.grant_version, bool) or not isinstance(self.grant_version, int) or self.grant_version < 1:
            raise ValueError("grant_version must be a positive integer")
        if not isinstance(self.source_hypothesis_falsified, bool):
            raise TypeError("source_hypothesis_falsified must be a boolean")
        object.__setattr__(self, "transfer_id", _validate_safe_id(self.transfer_id, "transfer_id"))
        object.__setattr__(self, "proposal_id", _validate_safe_id(self.proposal_id, "proposal_id"))
        object.__setattr__(self, "grant_id", _validate_safe_id(self.grant_id, "grant_id"))
        object.__setattr__(self, "source_project_id", _validate_safe_id(self.source_project_id, "source_project_id"))
        object.__setattr__(self, "source_record_id", _validate_safe_id(self.source_record_id, "source_record_id"))
        object.__setattr__(self, "target_project_id", _validate_safe_id(self.target_project_id, "target_project_id"))
        object.__setattr__(self, "category", _coerce_enum(TransferCategory, self.category, "category"))
        object.__setattr__(
            self,
            "source_outcome",
            _coerce_enum(ExperimentOutcome, self.source_outcome, "source_outcome"),
        )
        object.__setattr__(
            self,
            "source_error_class",
            _coerce_enum(ErrorClass, self.source_error_class, "source_error_class"),
        )
        object.__setattr__(self, "source_evidence_refs", filter_transfer_evidence_refs(self.source_evidence_refs))
        object.__setattr__(
            self,
            "summary_payload",
            json.loads(json.dumps(dict(self.summary_payload), allow_nan=False)),
        )
        object.__setattr__(self, "approved_by", _validate_safe_id(self.approved_by, "approved_by"))
        object.__setattr__(self, "approved_at", _validate_iso_timestamp(self.approved_at, "approved_at"))
        object.__setattr__(
            self,
            "reason",
            _validate_bounded_text(
                redact_transfer_text(self.reason),
                "reason",
                required=False,
                max_chars=_MAX_REASON_CHARS,
                reject_secrets=False,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "transfer_id": self.transfer_id,
            "proposal_id": self.proposal_id,
            "grant_id": self.grant_id,
            "grant_version": self.grant_version,
            "source_project_id": self.source_project_id,
            "source_record_id": self.source_record_id,
            "target_project_id": self.target_project_id,
            "category": self.category.value,
            "source_outcome": self.source_outcome.value,
            "source_error_class": self.source_error_class.value,
            "source_hypothesis_falsified": self.source_hypothesis_falsified,
            "source_evidence_refs": list(self.source_evidence_refs),
            "summary_payload": json.loads(json.dumps(self.summary_payload, allow_nan=False)),
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "reason": self.reason,
            "reference_only": self.reference_only,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TransferredKnowledgeRef:
        if not isinstance(raw, Mapping):
            raise TypeError("TransferredKnowledgeRef entry must be a mapping")
        return cls(
            transfer_id=raw.get("transfer_id"),  # type: ignore[arg-type]
            proposal_id=raw.get("proposal_id"),  # type: ignore[arg-type]
            grant_id=raw.get("grant_id"),  # type: ignore[arg-type]
            grant_version=raw.get("grant_version", 1),
            source_project_id=raw.get("source_project_id"),  # type: ignore[arg-type]
            source_record_id=raw.get("source_record_id"),  # type: ignore[arg-type]
            target_project_id=raw.get("target_project_id"),  # type: ignore[arg-type]
            category=raw.get("category"),  # type: ignore[arg-type]
            source_outcome=raw.get("source_outcome"),  # type: ignore[arg-type]
            source_error_class=raw.get("source_error_class", ErrorClass.NONE.value),  # type: ignore[arg-type]
            source_hypothesis_falsified=raw.get("source_hypothesis_falsified", False),
            source_evidence_refs=tuple(raw.get("source_evidence_refs") or ()),
            summary_payload=raw.get("summary_payload") or {},
            approved_by=raw.get("approved_by"),  # type: ignore[arg-type]
            approved_at=raw.get("approved_at"),  # type: ignore[arg-type]
            reason=raw.get("reason", ""),
            reference_only=raw.get("reference_only", True),
        )


@dataclass(frozen=True)
class TransferAuditEvent:
    """Append-only metadata-only audit entry (never leaks source record contents)."""

    event_id: str
    event_type: TransferAuditEventType
    occurred_at: str
    actor: str
    actor_kind: str
    allowed: bool
    source_project_id: str | None = None
    target_project_id: str | None = None
    grant_id: str | None = None
    grant_version: int | None = None
    proposal_id: str | None = None
    categories: tuple[str, ...] = ()
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.allowed, bool):
            raise TypeError("allowed must be a boolean")
        object.__setattr__(self, "event_id", _validate_safe_id(self.event_id, "event_id"))
        object.__setattr__(self, "event_type", _coerce_enum(TransferAuditEventType, self.event_type, "event_type"))
        object.__setattr__(self, "occurred_at", _validate_iso_timestamp(self.occurred_at, "occurred_at"))
        object.__setattr__(self, "actor", _validate_safe_id(self.actor, "actor"))
        object.__setattr__(self, "actor_kind", _validate_actor_kind(self.actor_kind))
        for attr in ("source_project_id", "target_project_id", "grant_id", "proposal_id"):
            val = getattr(self, attr)
            if val is not None:
                object.__setattr__(self, attr, _validate_safe_id(val, attr))
        if self.grant_version is not None and (
            isinstance(self.grant_version, bool) or not isinstance(self.grant_version, int) or self.grant_version < 1
        ):
            raise ValueError("grant_version must be a positive integer or None")
        clean_cats = tuple(
            dict.fromkeys(
                redact_transfer_text(str(c)).strip().lower()[:64]
                for c in self.categories
                if str(c).strip()
            )
        )
        object.__setattr__(self, "categories", clean_cats)
        object.__setattr__(
            self,
            "reason",
            _validate_bounded_text(
                redact_transfer_text(self.reason),
                "reason",
                required=False,
                max_chars=_MAX_REASON_CHARS,
                reject_secrets=False,
            ),
        )
        object.__setattr__(self, "details", _safe_audit_details(self.details))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "occurred_at": self.occurred_at,
            "actor": self.actor,
            "actor_kind": self.actor_kind,
            "allowed": self.allowed,
            "source_project_id": self.source_project_id,
            "target_project_id": self.target_project_id,
            "grant_id": self.grant_id,
            "grant_version": self.grant_version,
            "proposal_id": self.proposal_id,
            "categories": list(self.categories),
            "reason": self.reason,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TransferAuditEvent:
        if not isinstance(raw, Mapping):
            raise TypeError("TransferAuditEvent entry must be a mapping")
        return cls(
            event_id=raw.get("event_id"),  # type: ignore[arg-type]
            event_type=raw.get("event_type"),  # type: ignore[arg-type]
            occurred_at=raw.get("occurred_at"),  # type: ignore[arg-type]
            actor=raw.get("actor"),  # type: ignore[arg-type]
            actor_kind=raw.get("actor_kind", "system"),
            allowed=raw.get("allowed", False),
            source_project_id=raw.get("source_project_id"),
            target_project_id=raw.get("target_project_id"),
            grant_id=raw.get("grant_id"),
            grant_version=raw.get("grant_version"),
            proposal_id=raw.get("proposal_id"),
            categories=tuple(raw.get("categories") or ()),
            reason=raw.get("reason", ""),
            details=raw.get("details") or {},
        )


def transfer_governance_path(registry_dir: str | Path) -> Path:
    """Return canonical path to the cross-project transfer governance registry."""
    return Path(registry_dir) / TRANSFER_GOVERNANCE_FILE_NAME


def _governance_lock_path(registry_dir: Path) -> Path:
    return registry_dir / TRANSFER_GOVERNANCE_LOCK_NAME


def target_transfer_ledger_path(target_workspace: str | Path) -> Path:
    """Return canonical path to a target project's reference-only transfer ledger."""
    return Path(target_workspace) / RESEARCH_MEMORY_DIR_NAME / TRANSFER_TARGET_LEDGER_FILE_NAME


def _target_ledger_lock_path(target_workspace: Path) -> Path:
    return target_workspace / RESEARCH_MEMORY_DIR_NAME / TRANSFER_TARGET_LEDGER_LOCK_NAME


@dataclass
class _RegistryState:
    next_version: int
    grants: list[TransferGrant]
    proposals: list[TransferProposal]
    audit_events: list[TransferAuditEvent]


def _load_registry_unlocked(root: Path) -> _RegistryState:
    path = transfer_governance_path(root)
    _assert_safe_json_file(root, path, "Transfer governance registry")
    if not path.exists():
        return _RegistryState(next_version=1, grants=[], proposals=[], audit_events=[])
    with open_artifact_file(path) as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict) or raw.get("schema_version") != TRANSFER_GOVERNANCE_SCHEMA_VERSION:
        raise ValueError("Transfer governance registry schema is invalid or unsupported")
    next_version = raw.get("next_version", 1)
    if isinstance(next_version, bool) or not isinstance(next_version, int) or next_version < 1:
        raise ValueError("Transfer governance registry next_version is invalid")
    raw_grants = raw.get("grants")
    raw_proposals = raw.get("proposals")
    raw_audit = raw.get("audit_events")
    if not isinstance(raw_grants, list) or not isinstance(raw_proposals, list) or not isinstance(raw_audit, list):
        raise TypeError("Transfer governance registry structure is malformed")
    grants = [TransferGrant.from_dict(item) for item in raw_grants]
    proposals = [TransferProposal.from_dict(item) for item in raw_proposals]
    audit_events = [TransferAuditEvent.from_dict(item) for item in raw_audit]
    seen_grants = set()
    max_version = 0
    for grant in grants:
        if grant.grant_id in seen_grants:
            raise ValueError(f"Corrupt transfer registry: duplicate grant_id {grant.grant_id!r}")
        seen_grants.add(grant.grant_id)
        max_version = max(max_version, grant.version)
    seen_proposals = set()
    for prop in proposals:
        if prop.proposal_id in seen_proposals:
            raise ValueError(f"Corrupt transfer registry: duplicate proposal_id {prop.proposal_id!r}")
        seen_proposals.add(prop.proposal_id)
    return _RegistryState(
        next_version=max(next_version, max_version + 1),
        grants=grants,
        proposals=proposals,
        audit_events=audit_events,
    )


def _save_registry_unlocked(root: Path, state: _RegistryState) -> None:
    path = transfer_governance_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_safe_json_file(root, path, "Transfer governance registry")
    payload = {
        "schema_version": TRANSFER_GOVERNANCE_SCHEMA_VERSION,
        "next_version": state.next_version,
        "grants": [g.to_dict() for g in state.grants],
        "proposals": [p.to_dict() for p in state.proposals],
        "audit_events": [e.to_dict() for e in state.audit_events],
    }
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
    atomic_write_text(path, encoded)


def _append_audit(
    state: _RegistryState,
    *,
    event_type: TransferAuditEventType,
    occurred_at: str,
    actor: str,
    actor_kind: str,
    allowed: bool,
    source_project_id: str | None = None,
    target_project_id: str | None = None,
    grant_id: str | None = None,
    grant_version: int | None = None,
    proposal_id: str | None = None,
    categories: Sequence[str] = (),
    reason: str = "",
    details: Mapping[str, Any] | None = None,
) -> TransferAuditEvent:
    seq = len(state.audit_events) + 1
    event = TransferAuditEvent(
        event_id=_next_audit_event_id(seq, occurred_at, event_type),
        event_type=event_type,
        occurred_at=occurred_at,
        actor=actor,
        actor_kind=actor_kind,
        allowed=allowed,
        source_project_id=source_project_id,
        target_project_id=target_project_id,
        grant_id=grant_id,
        grant_version=grant_version,
        proposal_id=proposal_id,
        categories=tuple(categories),
        reason=reason,
        details=dict(details or {}),
    )
    state.audit_events.append(event)
    return event


def _load_target_ledger_unlocked(root: Path, project_id: str) -> list[TransferredKnowledgeRef]:
    ledger_path = target_transfer_ledger_path(root)
    _assert_safe_json_file(root, ledger_path, "Target cross-project transfer ledger")
    if not ledger_path.exists():
        return []
    with open_artifact_file(ledger_path) as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict) or raw.get("schema_version") != TRANSFER_LEDGER_SCHEMA_VERSION:
        raise ValueError("Target cross-project transfer ledger schema is invalid or unsupported")
    ledger_pid = raw.get("project_id")
    if ledger_pid != project_id:
        raise ProjectGateError(
            "project_mismatch",
            "Target cross-project transfer ledger belongs to a different project.",
            expected_project_id=project_id,
            actual_project_id=str(ledger_pid) if ledger_pid is not None else None,
        )
    raw_entries = raw.get("transfers")
    if not isinstance(raw_entries, list):
        raise TypeError("Target cross-project transfer ledger entries must be a list")
    entries: list[TransferredKnowledgeRef] = []
    for item in raw_entries:
        ref = TransferredKnowledgeRef.from_dict(item)
        if ref.target_project_id != project_id:
            raise ProjectGateError(
                "project_mismatch",
                "Target cross-project transfer ledger contains an entry for another project.",
                expected_project_id=project_id,
                actual_project_id=ref.target_project_id,
            )
        entries.append(ref)
    return entries


def _write_target_ledger_unlocked(
    root: Path,
    project_id: str,
    entries: Sequence[TransferredKnowledgeRef],
) -> None:
    ledger_path = target_transfer_ledger_path(root)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    _assert_safe_json_file(root, ledger_path, "Target cross-project transfer ledger")
    payload = {
        "schema_version": TRANSFER_LEDGER_SCHEMA_VERSION,
        "project_id": project_id,
        "transfers": [entry.to_dict() for entry in entries],
    }
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
    atomic_write_text(ledger_path, encoded)


def _select_active_grant_unlocked(
    state: _RegistryState,
    *,
    source_project_id: str,
    target_project_id: str,
    requested_categories: frozenset[TransferCategory] | None,
    grant_id: str | None,
    now_iso: str,
) -> tuple[TransferGrant | None, str, str]:
    """Return ``(grant, error_code, error_message)`` without reading any source project."""
    if grant_id is not None:
        target_grant = next((g for g in state.grants if g.grant_id == grant_id), None)
        if target_grant is None:
            return None, "grant_not_found", f"No transfer grant found with grant_id={grant_id!r}."
        if target_grant.source_project_id != source_project_id or target_grant.target_project_id != target_project_id:
            return None, "grant_scope_mismatch", "Grant does not match the requested source/target project pair."
        if target_grant.revoked_at is not None:
            return None, "grant_revoked", f"Transfer grant {grant_id!r} has been revoked."
        if target_grant.is_expired(now_iso):
            return None, "grant_expired", f"Transfer grant {grant_id!r} has expired."
        if requested_categories is not None and not requested_categories.issubset(target_grant.allowed_categories):
            missing = sorted(c.value for c in (requested_categories - target_grant.allowed_categories))
            return (
                None,
                "category_not_permitted",
                f"Transfer grant {grant_id!r} does not permit categories: {', '.join(missing)}.",
            )
        return target_grant, "", ""

    pair_grants = [
        g
        for g in state.grants
        if g.source_project_id == source_project_id and g.target_project_id == target_project_id
    ]
    if not pair_grants:
        return (
            None,
            "grant_required",
            "Default-deny: no transfer grant exists for the requested source/target project pair.",
        )

    active_grants = [g for g in pair_grants if g.is_active(now_iso)]
    if not active_grants:
        if any(g.revoked_at is not None for g in pair_grants) and all(
            g.revoked_at is not None or g.is_expired(now_iso) for g in pair_grants
        ):
            latest = max(pair_grants, key=lambda g: g.version)
            if latest.revoked_at is not None:
                return None, "grant_revoked", f"Transfer grant {latest.grant_id!r} has been revoked."
        return None, "grant_expired", "All transfer grants for this project pair have expired."

    if requested_categories is None:
        return max(active_grants, key=lambda g: g.version), "", ""

    matching = [g for g in active_grants if requested_categories.issubset(g.allowed_categories)]
    if not matching:
        missing = sorted(
            c.value for c in (requested_categories - set().union(*(g.allowed_categories for g in active_grants)))
        )
        return (
            None,
            "category_not_permitted",
            f"Active transfer grant(s) do not permit requested categories: {', '.join(missing)}.",
        )
    return max(matching, key=lambda g: g.version), "", ""


def _with_registry_lock(registry_dir: str | Path) -> tuple[Path, LocalFileLock]:
    root = Path(registry_dir)
    lock_file = _governance_lock_path(root)
    if lock_file.parent.exists() or lock_file.parent.is_symlink():
        reject_link_ancestors(lock_file.parent)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    return root, LocalFileLock(lock_file, timeout=10)


def grant_transfer_permission(
    registry_dir: str | Path,
    *,
    grant_id: str,
    source_project_id: str,
    target_project_id: str,
    allowed_categories: Iterable[TransferCategory | str],
    actor: str,
    actor_kind: str = "human",
    expires_at: str | datetime | None = None,
    now: str | datetime | None = None,
) -> TransferGrant:
    """Create an explicit, human-authorized cross-project transfer grant."""
    clean_grant_id = _validate_safe_id(grant_id, "grant_id")
    clean_source = _validate_safe_id(source_project_id, "source_project_id")
    clean_target = _validate_safe_id(target_project_id, "target_project_id")
    clean_actor = _validate_safe_id(actor, "actor")
    clean_actor_kind = _validate_actor_kind(actor_kind)
    now_iso = _normalize_timestamp(now)
    expires_iso = _normalize_timestamp(expires_at) if expires_at is not None else None

    root, lock = _with_registry_lock(registry_dir)
    with lock:
        state = _load_registry_unlocked(root)
        if clean_actor_kind != "human":
            _append_audit(
                state,
                event_type=TransferAuditEventType.GRANT_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
                reason="Only human actors may create cross-project transfer grants.",
            )
            _save_registry_unlocked(root, state)
            raise TransferPermissionDeniedError(
                "non_human_actor",
                "Only human actors may create cross-project transfer grants.",
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
            )
        try:
            categories = _coerce_categories(
                allowed_categories,
                source_project_id=clean_source,
                target_project_id=clean_target,
            )
        except TransferPermissionDeniedError as exc:
            _append_audit(
                state,
                event_type=TransferAuditEventType.GRANT_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
                categories=[exc.category] if exc.category else (),
                reason=str(exc),
            )
            _save_registry_unlocked(root, state)
            raise
        if any(g.grant_id == clean_grant_id for g in state.grants):
            raise ValueError(f"Grant {clean_grant_id!r} already exists")
        version = state.next_version
        grant = TransferGrant(
            grant_id=clean_grant_id,
            source_project_id=clean_source,
            target_project_id=clean_target,
            allowed_categories=categories,
            actor=clean_actor,
            actor_kind=clean_actor_kind,
            created_at=now_iso,
            expires_at=expires_iso,
            version=version,
        )
        state.next_version = version + 1
        state.grants.append(grant)
        _append_audit(
            state,
            event_type=TransferAuditEventType.GRANT_CREATED,
            occurred_at=now_iso,
            actor=clean_actor,
            actor_kind=clean_actor_kind,
            allowed=True,
            source_project_id=grant.source_project_id,
            target_project_id=grant.target_project_id,
            grant_id=grant.grant_id,
            grant_version=grant.version,
            categories=sorted(c.value for c in grant.allowed_categories),
            reason="Explicit human transfer grant created.",
            details={"expires_at": grant.expires_at},
        )
        _save_registry_unlocked(root, state)
        return grant


def revoke_transfer_grant(
    registry_dir: str | Path,
    *,
    grant_id: str,
    actor: str,
    actor_kind: str = "human",
    reason: str = "",
    now: str | datetime | None = None,
) -> tuple[TransferGrant, int]:
    """Immediately revoke a grant, bump monotonic version, and invalidate pending proposals."""
    clean_grant_id = _validate_safe_id(grant_id, "grant_id")
    clean_actor = _validate_safe_id(actor, "actor")
    clean_actor_kind = _validate_actor_kind(actor_kind)
    clean_reason = redact_transfer_text(reason)[:_MAX_REASON_CHARS]
    now_iso = _normalize_timestamp(now)

    root, lock = _with_registry_lock(registry_dir)
    with lock:
        state = _load_registry_unlocked(root)
        idx = next((i for i, g in enumerate(state.grants) if g.grant_id == clean_grant_id), None)
        if idx is None:
            raise KeyError(f"Unknown grant_id: {clean_grant_id!r}")
        existing = state.grants[idx]
        if clean_actor_kind != "human":
            _append_audit(
                state,
                event_type=TransferAuditEventType.REVOCATION_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=existing.source_project_id,
                target_project_id=existing.target_project_id,
                grant_id=existing.grant_id,
                grant_version=existing.version,
                reason="Only human actors may revoke cross-project transfer grants.",
            )
            _save_registry_unlocked(root, state)
            raise TransferPermissionDeniedError(
                "non_human_actor",
                "Only human actors may revoke cross-project transfer grants.",
                source_project_id=existing.source_project_id,
                target_project_id=existing.target_project_id,
                grant_id=existing.grant_id,
            )
        if existing.revoked_at is not None:
            return existing, 0

        new_version = max(state.next_version, existing.version + 1)
        revoked = TransferGrant(
            grant_id=existing.grant_id,
            source_project_id=existing.source_project_id,
            target_project_id=existing.target_project_id,
            allowed_categories=existing.allowed_categories,
            actor=existing.actor,
            actor_kind=existing.actor_kind,
            created_at=existing.created_at,
            expires_at=existing.expires_at,
            revoked_at=now_iso,
            revoked_by=clean_actor,
            revocation_reason=clean_reason or "Revoked by human actor.",
            version=new_version,
        )
        state.grants[idx] = revoked
        state.next_version = new_version + 1

        invalidated_count = 0
        for p_idx, prop in enumerate(state.proposals):
            if prop.grant_id == clean_grant_id and prop.status == TransferProposalStatus.PENDING:
                invalidated = TransferProposal(
                    proposal_id=prop.proposal_id,
                    grant_id=prop.grant_id,
                    grant_version=prop.grant_version,
                    source_project_id=prop.source_project_id,
                    source_record_id=prop.source_record_id,
                    target_project_id=prop.target_project_id,
                    category=prop.category,
                    payload=prop.payload,
                    source_outcome=prop.source_outcome,
                    source_error_class=prop.source_error_class,
                    source_hypothesis_falsified=prop.source_hypothesis_falsified,
                    source_evidence_refs=prop.source_evidence_refs,
                    created_at=prop.created_at,
                    status=TransferProposalStatus.REVOKED_INVALIDATED,
                    auto_copy=False,
                    requires_user_approval=True,
                    decided_at=now_iso,
                    decided_by=clean_actor,
                    decision_reason=clean_reason or "Grant revoked; pending proposal invalidated.",
                )
                state.proposals[p_idx] = invalidated
                invalidated_count += 1
                _append_audit(
                    state,
                    event_type=TransferAuditEventType.PROPOSAL_INVALIDATED,
                    occurred_at=now_iso,
                    actor=clean_actor,
                    actor_kind=clean_actor_kind,
                    allowed=False,
                    source_project_id=prop.source_project_id,
                    target_project_id=prop.target_project_id,
                    grant_id=revoked.grant_id,
                    grant_version=revoked.version,
                    proposal_id=prop.proposal_id,
                    categories=(prop.category.value,),
                    reason="Pending proposal invalidated by grant revocation.",
                )

        _append_audit(
            state,
            event_type=TransferAuditEventType.GRANT_REVOKED,
            occurred_at=now_iso,
            actor=clean_actor,
            actor_kind=clean_actor_kind,
            allowed=True,
            source_project_id=revoked.source_project_id,
            target_project_id=revoked.target_project_id,
            grant_id=revoked.grant_id,
            grant_version=revoked.version,
            categories=sorted(c.value for c in revoked.allowed_categories),
            reason=revoked.revocation_reason or "Grant revoked.",
            details={"invalidated_proposals": invalidated_count},
        )
        _save_registry_unlocked(root, state)
        return revoked, invalidated_count


def discover_transferable_candidates(
    registry_dir: str | Path,
    *,
    source_workspace: str | Path,
    source_project_id: str,
    target_project_id: str,
    categories: Iterable[TransferCategory | str] | None = None,
    grant_id: str | None = None,
    actor: str = "system",
    actor_kind: str = "agent",
    now: str | datetime | None = None,
) -> list[dict[str, Any]]:
    """Discover redacted transferable candidate summaries ONLY when an active grant exists.

    Crucial invariant: no stat, open, or directory scan occurs on ``source_workspace``
    until an active, non-expired, non-revoked grant authorizing the requested
    categories has been verified in the governance registry.
    """
    clean_source = _validate_safe_id(source_project_id, "source_project_id")
    clean_target = _validate_safe_id(target_project_id, "target_project_id")
    clean_grant_id = _validate_safe_id(grant_id, "grant_id") if grant_id is not None else None
    clean_actor = _validate_safe_id(actor, "actor")
    clean_actor_kind = _validate_actor_kind(actor_kind)
    now_iso = _normalize_timestamp(now)

    root, lock = _with_registry_lock(registry_dir)
    with lock:
        state = _load_registry_unlocked(root)
        try:
            requested = (
                _coerce_categories(
                    categories,
                    field_name="categories",
                    source_project_id=clean_source,
                    target_project_id=clean_target,
                )
                if categories is not None
                else None
            )
        except TransferPermissionDeniedError as exc:
            _append_audit(
                state,
                event_type=TransferAuditEventType.DISCOVERY_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
                categories=[exc.category] if exc.category else (),
                reason=str(exc),
            )
            _save_registry_unlocked(root, state)
            raise

        grant, err_code, err_msg = _select_active_grant_unlocked(
            state,
            source_project_id=clean_source,
            target_project_id=clean_target,
            requested_categories=requested,
            grant_id=clean_grant_id,
            now_iso=now_iso,
        )
        if grant is None:
            _append_audit(
                state,
                event_type=TransferAuditEventType.DISCOVERY_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
                categories=sorted(c.value for c in requested) if requested else (),
                reason=err_msg,
                details={"denial_code": err_code},
            )
            _save_registry_unlocked(root, state)
            raise TransferPermissionDeniedError(
                err_code,
                err_msg,
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
            )

        effective_categories = sorted(requested if requested is not None else grant.allowed_categories)

        # Grant verified active: NOW it is permitted to verify and read the source ledger.
        verify_project_target(
            source_workspace,
            expected_project_id=clean_source,
            require_expected=True,
            require_persisted_identity=True,
        )
        records = list_experiments(source_workspace, clean_source)
        candidates: list[dict[str, Any]] = []
        for rec in records:
            for category in effective_categories:
                if category == TransferCategory.FAILURE_PATTERN and rec.outcome == ExperimentOutcome.BETTER:
                    continue
                if category == TransferCategory.HYPERPARAM_RANGE and not _extract_safe_hyperparameters(rec):
                    continue
                candidates.append(
                    {
                        "grant_id": grant.grant_id,
                        "grant_version": grant.version,
                        "source_project_id": clean_source,
                        "source_record_id": rec.record_id,
                        "target_project_id": clean_target,
                        "category": category.value,
                        "source_outcome": rec.outcome.value,
                        "source_error_class": rec.error_class.value,
                        "source_hypothesis_falsified": rec.hypothesis_falsified,
                        "source_evidence_refs": list(filter_transfer_evidence_refs(rec.evidence_refs)),
                        "payload": _build_redacted_payload(rec, category),
                    }
                )

        _append_audit(
            state,
            event_type=TransferAuditEventType.DISCOVERY_ALLOWED,
            occurred_at=now_iso,
            actor=clean_actor,
            actor_kind=clean_actor_kind,
            allowed=True,
            source_project_id=clean_source,
            target_project_id=clean_target,
            grant_id=grant.grant_id,
            grant_version=grant.version,
            categories=[c.value for c in effective_categories],
            reason="Authorized candidate summary discovery completed.",
            details={"candidate_count": len(candidates)},
        )
        _save_registry_unlocked(root, state)
        return candidates


def propose_knowledge_transfer(
    registry_dir: str | Path,
    *,
    source_workspace: str | Path,
    source_project_id: str,
    target_project_id: str,
    source_record_id: str,
    category: TransferCategory | str,
    actor: str = "system",
    actor_kind: str = "agent",
    grant_id: str | None = None,
    now: str | datetime | None = None,
) -> TransferProposal:
    """Create a proposal-only, redacted cross-project transfer awaiting human approval.

    Never writes to ``target_workspace`` and never reads ``source_workspace`` unless
    an active grant explicitly permits ``category``.
    """
    clean_source = _validate_safe_id(source_project_id, "source_project_id")
    clean_target = _validate_safe_id(target_project_id, "target_project_id")
    clean_record_id = _validate_safe_id(source_record_id, "source_record_id")
    clean_grant_id = _validate_safe_id(grant_id, "grant_id") if grant_id is not None else None
    clean_actor = _validate_safe_id(actor, "actor")
    clean_actor_kind = _validate_actor_kind(actor_kind)
    now_iso = _normalize_timestamp(now)

    root, lock = _with_registry_lock(registry_dir)
    with lock:
        state = _load_registry_unlocked(root)
        try:
            requested = _coerce_categories(
                (category,),
                field_name="category",
                source_project_id=clean_source,
                target_project_id=clean_target,
            )
        except TransferPermissionDeniedError as exc:
            _append_audit(
                state,
                event_type=TransferAuditEventType.PROPOSAL_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
                categories=[exc.category] if exc.category else (),
                reason=str(exc),
            )
            _save_registry_unlocked(root, state)
            raise
        target_category = next(iter(requested))

        grant, err_code, err_msg = _select_active_grant_unlocked(
            state,
            source_project_id=clean_source,
            target_project_id=clean_target,
            requested_categories=requested,
            grant_id=clean_grant_id,
            now_iso=now_iso,
        )
        if grant is None:
            _append_audit(
                state,
                event_type=TransferAuditEventType.PROPOSAL_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
                categories=(target_category.value,),
                reason=err_msg,
                details={"denial_code": err_code},
            )
            _save_registry_unlocked(root, state)
            raise TransferPermissionDeniedError(
                err_code,
                err_msg,
                source_project_id=clean_source,
                target_project_id=clean_target,
                grant_id=clean_grant_id,
                category=target_category.value,
            )

        proposal_id = _stable_proposal_id(
            grant.grant_id,
            clean_source,
            clean_record_id,
            clean_target,
            target_category,
        )
        existing = next((p for p in state.proposals if p.proposal_id == proposal_id), None)
        if existing is not None:
            return existing

        # Active grant confirmed: read ONLY the requested record from source_workspace.
        verify_project_target(
            source_workspace,
            expected_project_id=clean_source,
            require_expected=True,
            require_persisted_identity=True,
        )
        record = get_experiment(source_workspace, clean_source, clean_record_id)
        if record is None:
            raise LookupError(f"Record {clean_record_id!r} not found in source project {clean_source!r}")

        proposal = TransferProposal(
            proposal_id=proposal_id,
            grant_id=grant.grant_id,
            grant_version=grant.version,
            source_project_id=clean_source,
            source_record_id=record.record_id,
            target_project_id=clean_target,
            category=target_category,
            payload=_build_redacted_payload(record, target_category),
            source_outcome=record.outcome,
            source_error_class=record.error_class,
            source_hypothesis_falsified=record.hypothesis_falsified,
            source_evidence_refs=filter_transfer_evidence_refs(record.evidence_refs),
            created_at=now_iso,
            status=TransferProposalStatus.PENDING,
            auto_copy=False,
            requires_user_approval=True,
        )
        state.proposals.append(proposal)
        _append_audit(
            state,
            event_type=TransferAuditEventType.PROPOSAL_CREATED,
            occurred_at=now_iso,
            actor=clean_actor,
            actor_kind=clean_actor_kind,
            allowed=True,
            source_project_id=clean_source,
            target_project_id=clean_target,
            grant_id=grant.grant_id,
            grant_version=grant.version,
            proposal_id=proposal.proposal_id,
            categories=(target_category.value,),
            reason="Proposal-only transfer summary created; awaiting human approval.",
            details={
                "source_record_id": record.record_id,
                "source_outcome": record.outcome.value,
                "auto_copy": False,
            },
        )
        _save_registry_unlocked(root, state)
        return proposal


def approve_transfer_proposal(
    registry_dir: str | Path,
    *,
    target_workspace: str | Path,
    proposal_id: str,
    actor: str,
    actor_kind: str,
    reason: str = "",
    now: str | datetime | None = None,
) -> tuple[TransferProposal, TransferredKnowledgeRef]:
    """Approve a pending proposal (human only) after re-verifying the grant is still active.

    Lock ordering is strictly ``registry -> target_workspace``. Writes only a
    reference-only redacted entry to the target project transfer ledger.
    """
    clean_proposal_id = _validate_safe_id(proposal_id, "proposal_id")
    clean_actor = _validate_safe_id(actor, "actor")
    clean_actor_kind = _validate_actor_kind(actor_kind)
    clean_reason = redact_transfer_text(reason)[:_MAX_REASON_CHARS]
    now_iso = _normalize_timestamp(now)

    root, lock = _with_registry_lock(registry_dir)
    with lock:
        state = _load_registry_unlocked(root)
        p_idx = next((i for i, p in enumerate(state.proposals) if p.proposal_id == clean_proposal_id), None)
        if p_idx is None:
            raise KeyError(f"Unknown proposal_id: {clean_proposal_id!r}")
        prop = state.proposals[p_idx]

        if clean_actor_kind != "human":
            _append_audit(
                state,
                event_type=TransferAuditEventType.PROPOSAL_APPROVAL_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=prop.source_project_id,
                target_project_id=prop.target_project_id,
                grant_id=prop.grant_id,
                grant_version=prop.grant_version,
                proposal_id=prop.proposal_id,
                categories=(prop.category.value,),
                reason="Only human actors may approve cross-project knowledge transfers.",
                details={"denial_code": "non_human_actor"},
            )
            _save_registry_unlocked(root, state)
            raise TransferPermissionDeniedError(
                "non_human_actor",
                "Only human actors may approve cross-project knowledge transfers.",
                source_project_id=prop.source_project_id,
                target_project_id=prop.target_project_id,
                grant_id=prop.grant_id,
                category=prop.category.value,
            )

        if prop.status == TransferProposalStatus.APPROVED:
            target_root = Path(target_workspace)
            verify_project_target(
                target_root,
                expected_project_id=prop.target_project_id,
                require_expected=True,
                require_persisted_identity=True,
            )
            t_lock_path = _target_ledger_lock_path(target_root)
            t_lock_path.parent.mkdir(parents=True, exist_ok=True)
            with LocalFileLock(t_lock_path, timeout=10):
                entries = _load_target_ledger_unlocked(target_root, prop.target_project_id)
                transfer_id = _stable_transfer_id(prop.proposal_id)
                existing_ref = next((e for e in entries if e.transfer_id == transfer_id), None)
                if existing_ref is not None:
                    return prop, existing_ref
                ref = TransferredKnowledgeRef(
                    transfer_id=transfer_id,
                    proposal_id=prop.proposal_id,
                    grant_id=prop.grant_id,
                    grant_version=prop.grant_version,
                    source_project_id=prop.source_project_id,
                    source_record_id=prop.source_record_id,
                    target_project_id=prop.target_project_id,
                    category=prop.category,
                    source_outcome=prop.source_outcome,
                    source_error_class=prop.source_error_class,
                    source_hypothesis_falsified=prop.source_hypothesis_falsified,
                    source_evidence_refs=prop.source_evidence_refs,
                    summary_payload=prop.payload,
                    approved_by=prop.decided_by or clean_actor,
                    approved_at=prop.decided_at or now_iso,
                    reason=prop.decision_reason or clean_reason,
                    reference_only=True,
                )
                entries.append(ref)
                _write_target_ledger_unlocked(target_root, prop.target_project_id, entries)
                return prop, ref

        if prop.status == TransferProposalStatus.REJECTED:
            raise ValueError(f"Proposal {prop.proposal_id!r} was already rejected and cannot be approved")

        if prop.status == TransferProposalStatus.REVOKED_INVALIDATED:
            _append_audit(
                state,
                event_type=TransferAuditEventType.PROPOSAL_APPROVAL_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=prop.source_project_id,
                target_project_id=prop.target_project_id,
                grant_id=prop.grant_id,
                grant_version=prop.grant_version,
                proposal_id=prop.proposal_id,
                categories=(prop.category.value,),
                reason="Proposal was invalidated by grant revocation.",
                details={"denial_code": "proposal_invalidated"},
            )
            _save_registry_unlocked(root, state)
            raise TransferPermissionDeniedError(
                "proposal_invalidated",
                f"Proposal {prop.proposal_id!r} was invalidated by grant revocation.",
                source_project_id=prop.source_project_id,
                target_project_id=prop.target_project_id,
                grant_id=prop.grant_id,
                category=prop.category.value,
            )

        # Re-verify the grant is STILL active and unrevoked at approval time.
        grant, err_code, err_msg = _select_active_grant_unlocked(
            state,
            source_project_id=prop.source_project_id,
            target_project_id=prop.target_project_id,
            requested_categories=frozenset({prop.category}),
            grant_id=prop.grant_id,
            now_iso=now_iso,
        )
        if grant is None or grant.version != prop.grant_version:
            if grant is not None:
                err_code = "grant_version_mismatch"
                err_msg = "Grant version changed since proposal creation; re-proposal required."
            state.proposals[p_idx] = TransferProposal(
                proposal_id=prop.proposal_id,
                grant_id=prop.grant_id,
                grant_version=prop.grant_version,
                source_project_id=prop.source_project_id,
                source_record_id=prop.source_record_id,
                target_project_id=prop.target_project_id,
                category=prop.category,
                payload=prop.payload,
                source_outcome=prop.source_outcome,
                source_error_class=prop.source_error_class,
                source_hypothesis_falsified=prop.source_hypothesis_falsified,
                source_evidence_refs=prop.source_evidence_refs,
                created_at=prop.created_at,
                status=TransferProposalStatus.REVOKED_INVALIDATED,
                auto_copy=False,
                requires_user_approval=True,
                decided_at=now_iso,
                decided_by=clean_actor,
                decision_reason=err_msg,
            )
            _append_audit(
                state,
                event_type=TransferAuditEventType.PROPOSAL_APPROVAL_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=prop.source_project_id,
                target_project_id=prop.target_project_id,
                grant_id=prop.grant_id,
                grant_version=prop.grant_version,
                proposal_id=prop.proposal_id,
                categories=(prop.category.value,),
                reason=err_msg,
                details={"denial_code": err_code},
            )
            _save_registry_unlocked(root, state)
            raise TransferPermissionDeniedError(
                err_code,
                err_msg,
                source_project_id=prop.source_project_id,
                target_project_id=prop.target_project_id,
                grant_id=prop.grant_id,
                category=prop.category.value,
            )

        # Verify target project identity and write reference-only entry BEFORE committing approval.
        target_root = Path(target_workspace)
        verify_project_target(
            target_root,
            expected_project_id=prop.target_project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        transfer_id = _stable_transfer_id(prop.proposal_id)
        ref = TransferredKnowledgeRef(
            transfer_id=transfer_id,
            proposal_id=prop.proposal_id,
            grant_id=prop.grant_id,
            grant_version=grant.version,
            source_project_id=prop.source_project_id,
            source_record_id=prop.source_record_id,
            target_project_id=prop.target_project_id,
            category=prop.category,
            source_outcome=prop.source_outcome,
            source_error_class=prop.source_error_class,
            source_hypothesis_falsified=prop.source_hypothesis_falsified,
            source_evidence_refs=prop.source_evidence_refs,
            summary_payload=prop.payload,
            approved_by=clean_actor,
            approved_at=now_iso,
            reason=clean_reason,
            reference_only=True,
        )
        t_lock_path = _target_ledger_lock_path(target_root)
        if t_lock_path.parent.exists() or t_lock_path.parent.is_symlink():
            reject_link_ancestors(t_lock_path.parent)
        t_lock_path.parent.mkdir(parents=True, exist_ok=True)
        with LocalFileLock(t_lock_path, timeout=10):
            entries = _load_target_ledger_unlocked(target_root, prop.target_project_id)
            if not any(e.transfer_id == transfer_id for e in entries):
                entries.append(ref)
                verify_project_target(
                    target_root,
                    expected_project_id=prop.target_project_id,
                    require_expected=True,
                    require_persisted_identity=True,
                )
                _write_target_ledger_unlocked(target_root, prop.target_project_id, entries)

        approved = TransferProposal(
            proposal_id=prop.proposal_id,
            grant_id=prop.grant_id,
            grant_version=grant.version,
            source_project_id=prop.source_project_id,
            source_record_id=prop.source_record_id,
            target_project_id=prop.target_project_id,
            category=prop.category,
            payload=prop.payload,
            source_outcome=prop.source_outcome,
            source_error_class=prop.source_error_class,
            source_hypothesis_falsified=prop.source_hypothesis_falsified,
            source_evidence_refs=prop.source_evidence_refs,
            created_at=prop.created_at,
            status=TransferProposalStatus.APPROVED,
            auto_copy=False,
            requires_user_approval=True,
            decided_at=now_iso,
            decided_by=clean_actor,
            decision_reason=clean_reason,
        )
        state.proposals[p_idx] = approved
        _append_audit(
            state,
            event_type=TransferAuditEventType.PROPOSAL_APPROVED,
            occurred_at=now_iso,
            actor=clean_actor,
            actor_kind=clean_actor_kind,
            allowed=True,
            source_project_id=approved.source_project_id,
            target_project_id=approved.target_project_id,
            grant_id=approved.grant_id,
            grant_version=approved.grant_version,
            proposal_id=approved.proposal_id,
            categories=(approved.category.value,),
            reason=clean_reason or "Proposal approved by human actor; reference-only entry written.",
            details={"transfer_id": transfer_id, "reference_only": True},
        )
        _save_registry_unlocked(root, state)
        return approved, ref


def reject_transfer_proposal(
    registry_dir: str | Path,
    *,
    proposal_id: str,
    actor: str,
    actor_kind: str,
    reason: str = "",
    now: str | datetime | None = None,
) -> TransferProposal:
    """Reject a pending proposal (human only) with zero writes to the target workspace."""
    clean_proposal_id = _validate_safe_id(proposal_id, "proposal_id")
    clean_actor = _validate_safe_id(actor, "actor")
    clean_actor_kind = _validate_actor_kind(actor_kind)
    clean_reason = redact_transfer_text(reason)[:_MAX_REASON_CHARS]
    now_iso = _normalize_timestamp(now)

    root, lock = _with_registry_lock(registry_dir)
    with lock:
        state = _load_registry_unlocked(root)
        p_idx = next((i for i, p in enumerate(state.proposals) if p.proposal_id == clean_proposal_id), None)
        if p_idx is None:
            raise KeyError(f"Unknown proposal_id: {clean_proposal_id!r}")
        prop = state.proposals[p_idx]

        if clean_actor_kind != "human":
            _append_audit(
                state,
                event_type=TransferAuditEventType.PROPOSAL_REJECTION_DENIED,
                occurred_at=now_iso,
                actor=clean_actor,
                actor_kind=clean_actor_kind,
                allowed=False,
                source_project_id=prop.source_project_id,
                target_project_id=prop.target_project_id,
                grant_id=prop.grant_id,
                grant_version=prop.grant_version,
                proposal_id=prop.proposal_id,
                categories=(prop.category.value,),
                reason="Only human actors may reject cross-project knowledge transfer proposals.",
            )
            _save_registry_unlocked(root, state)
            raise TransferPermissionDeniedError(
                "non_human_actor",
                "Only human actors may reject cross-project knowledge transfer proposals.",
                source_project_id=prop.source_project_id,
                target_project_id=prop.target_project_id,
                grant_id=prop.grant_id,
                category=prop.category.value,
            )

        if prop.status == TransferProposalStatus.REJECTED:
            return prop
        if prop.status != TransferProposalStatus.PENDING:
            raise ValueError(f"Proposal {prop.proposal_id!r} in status {prop.status.value} cannot be rejected")

        rejected = TransferProposal(
            proposal_id=prop.proposal_id,
            grant_id=prop.grant_id,
            grant_version=prop.grant_version,
            source_project_id=prop.source_project_id,
            source_record_id=prop.source_record_id,
            target_project_id=prop.target_project_id,
            category=prop.category,
            payload=prop.payload,
            source_outcome=prop.source_outcome,
            source_error_class=prop.source_error_class,
            source_hypothesis_falsified=prop.source_hypothesis_falsified,
            source_evidence_refs=prop.source_evidence_refs,
            created_at=prop.created_at,
            status=TransferProposalStatus.REJECTED,
            auto_copy=False,
            requires_user_approval=True,
            decided_at=now_iso,
            decided_by=clean_actor,
            decision_reason=clean_reason or "Rejected by human actor.",
        )
        state.proposals[p_idx] = rejected
        _append_audit(
            state,
            event_type=TransferAuditEventType.PROPOSAL_REJECTED,
            occurred_at=now_iso,
            actor=clean_actor,
            actor_kind=clean_actor_kind,
            allowed=True,
            source_project_id=rejected.source_project_id,
            target_project_id=rejected.target_project_id,
            grant_id=rejected.grant_id,
            grant_version=rejected.grant_version,
            proposal_id=rejected.proposal_id,
            categories=(rejected.category.value,),
            reason=rejected.decision_reason or "Proposal rejected.",
            details={"copied": False},
        )
        _save_registry_unlocked(root, state)
        return rejected


def list_transfer_grants(
    registry_dir: str | Path,
    *,
    source_project_id: str | None = None,
    target_project_id: str | None = None,
    active_only: bool = False,
    now: str | datetime | None = None,
) -> list[TransferGrant]:
    """List grants from the governance registry."""
    now_iso = _normalize_timestamp(now)
    root = Path(registry_dir)
    state = _load_registry_unlocked(root)
    result = state.grants
    if source_project_id is not None:
        clean_src = _validate_safe_id(source_project_id, "source_project_id")
        result = [g for g in result if g.source_project_id == clean_src]
    if target_project_id is not None:
        clean_tgt = _validate_safe_id(target_project_id, "target_project_id")
        result = [g for g in result if g.target_project_id == clean_tgt]
    if active_only:
        result = [g for g in result if g.is_active(now_iso)]
    return list(result)


def list_transfer_proposals(
    registry_dir: str | Path,
    *,
    source_project_id: str | None = None,
    target_project_id: str | None = None,
    grant_id: str | None = None,
    status: TransferProposalStatus | str | None = None,
) -> list[TransferProposal]:
    """List transfer proposals from the governance registry."""
    root = Path(registry_dir)
    state = _load_registry_unlocked(root)
    result = state.proposals
    if source_project_id is not None:
        clean_src = _validate_safe_id(source_project_id, "source_project_id")
        result = [p for p in result if p.source_project_id == clean_src]
    if target_project_id is not None:
        clean_tgt = _validate_safe_id(target_project_id, "target_project_id")
        result = [p for p in result if p.target_project_id == clean_tgt]
    if grant_id is not None:
        clean_gid = _validate_safe_id(grant_id, "grant_id")
        result = [p for p in result if p.grant_id == clean_gid]
    if status is not None:
        target_status = _coerce_enum(TransferProposalStatus, status, "status")
        result = [p for p in result if p.status == target_status]
    return list(result)


def list_transfer_audit_events(
    registry_dir: str | Path,
    *,
    grant_id: str | None = None,
    source_project_id: str | None = None,
    target_project_id: str | None = None,
    allowed: bool | None = None,
) -> list[TransferAuditEvent]:
    """List append-only audit events from the governance registry."""
    root = Path(registry_dir)
    state = _load_registry_unlocked(root)
    result = state.audit_events
    if grant_id is not None:
        clean_gid = _validate_safe_id(grant_id, "grant_id")
        result = [e for e in result if e.grant_id == clean_gid]
    if source_project_id is not None:
        clean_src = _validate_safe_id(source_project_id, "source_project_id")
        result = [e for e in result if e.source_project_id == clean_src]
    if target_project_id is not None:
        clean_tgt = _validate_safe_id(target_project_id, "target_project_id")
        result = [e for e in result if e.target_project_id == clean_tgt]
    if allowed is not None:
        result = [e for e in result if e.allowed is allowed]
    return list(result)


def list_approved_transfers(
    target_workspace: str | Path,
    target_project_id: str,
) -> list[TransferredKnowledgeRef]:
    """Return all reference-only entries approved into ``target_project_id``."""
    root = Path(target_workspace)
    identity = verify_project_target(
        root,
        expected_project_id=target_project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    entries = _load_target_ledger_unlocked(root, identity.project_id)
    verify_project_target(
        root,
        expected_project_id=target_project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    return entries


__all__ = [
    "ALLOWED_TRANSFER_CATEGORIES",
    "FORBIDDEN_TRANSFER_CATEGORIES",
    "TRANSFER_GOVERNANCE_FILE_NAME",
    "TRANSFER_GOVERNANCE_SCHEMA_VERSION",
    "TRANSFER_LEDGER_SCHEMA_VERSION",
    "TRANSFER_TARGET_LEDGER_FILE_NAME",
    "TransferAuditEvent",
    "TransferAuditEventType",
    "TransferCategory",
    "TransferGrant",
    "TransferPermissionDeniedError",
    "TransferProposal",
    "TransferProposalStatus",
    "TransferredKnowledgeRef",
    "approve_transfer_proposal",
    "discover_transferable_candidates",
    "filter_transfer_evidence_refs",
    "grant_transfer_permission",
    "list_approved_transfers",
    "list_transfer_audit_events",
    "list_transfer_grants",
    "list_transfer_proposals",
    "propose_knowledge_transfer",
    "redact_transfer_text",
    "reject_transfer_proposal",
    "revoke_transfer_grant",
    "target_transfer_ledger_path",
    "transfer_governance_path",
]
