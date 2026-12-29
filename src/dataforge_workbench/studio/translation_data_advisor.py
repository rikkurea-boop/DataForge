"""Error-cluster-guided translation data advisor with leak guards (DF-133).

Provides a pure-stdlib, project-scoped workflow that turns approved non-holdout
translation failures into auditable data proposals:

1. Error clustering strictly excludes unapproved and ``holdout`` records without
   exposing holdout text in clusters, examples, or exported proposals.
2. Domain confirmation follows an explicit state machine
   (``NEEDS_EXAMPLES`` -> ``AWAITING_CONFIRMATION`` -> ``CONFIRMED`` | ``REJECTED``)
   and refuses to lock a domain plan without concrete approved examples and
   explicit user confirmation.
3. Candidate data sources are separated fail-closed into
   ``PERMITTED_COLLECTIBLE`` and ``USER_SUPPLIED_REQUIRED``.
4. Pair quality screening, near-duplicate quarantine, and strict disjoint
   ``train`` / ``val`` / ``holdout`` enforcement reuse ``pair_quality``,
   ``bundle_dedup``, and ``split_guard``.
5. Dual-metric evaluation requires both target-domain and general-translation
   scores with baselines and flags regressions even when domain metrics improve.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import is_link_metadata, reject_link_ancestors
from dataforge_workbench.security.project_gate import (
    ProjectGateError,
    verify_project_target,
)
from dataforge_workbench.studio.bundle_dedup import (
    NEAR_DUPLICATE_BITS,
    TEXT_JACCARD_THRESHOLD,
    hamming_distance,
    jaccard_similarity,
    text_shingles,
    text_simhash,
)
from dataforge_workbench.studio.models import (
    StudioError,
    atomic_write_text,
    stable_digest,
    utc_now_iso,
)
from dataforge_workbench.studio.pair_quality import (
    PairQualityGate,
    normalize_pair_text,
)
from dataforge_workbench.studio.split_guard import assert_disjoint_splits

ADVISOR_SCHEMA_VERSION = 1
ADVISOR_LEDGER_SUBDIR = Path("studio") / "translation_data_advisor"
DEFAULT_MAX_GENERAL_REGRESSION = 0.01
DEFAULT_MIN_SIMHASH_SHINGLES = 3
_FLOAT_EPS = 1e-12
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VALID_SPLITS = frozenset({"train", "val", "holdout"})
_SPLIT_ALIASES = {"validation": "val"}

PERMITTED_LICENSES: frozenset[str] = frozenset(
    {
        "cc0",
        "cc0-1.0",
        "cc-by",
        "cc-by-4.0",
        "cc-by-3.0",
        "cc-by-2.0",
        "apache-2.0",
        "mit",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "public-domain",
        "public domain",
        "unlicense",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}\b"),
)


class DomainConfirmationState(StrEnum):
    """Explicit lifecycle states for confirming a target translation domain."""

    NEEDS_EXAMPLES = "NEEDS_EXAMPLES"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"


class SourceClassification(StrEnum):
    """Fail-closed source eligibility classification."""

    PERMITTED_COLLECTIBLE = "PERMITTED_COLLECTIBLE"
    USER_SUPPLIED_REQUIRED = "USER_SUPPLIED_REQUIRED"


class DualMetricVerdict(StrEnum):
    """Verdict from paired domain + general translation evaluation."""

    IMPROVED = "IMPROVED"
    REGRESSION_DETECTED = "REGRESSION_DETECTED"
    NO_IMPROVEMENT = "NO_IMPROVEMENT"
    WORSE = "WORSE"
    UNVERIFIED = "UNVERIFIED"


_ALLOWED_DOMAIN_TRANSITIONS: dict[DomainConfirmationState, frozenset[DomainConfirmationState]] = {
    DomainConfirmationState.NEEDS_EXAMPLES: frozenset(
        {DomainConfirmationState.AWAITING_CONFIRMATION}
    ),
    DomainConfirmationState.AWAITING_CONFIRMATION: frozenset(
        {DomainConfirmationState.CONFIRMED, DomainConfirmationState.REJECTED}
    ),
    DomainConfirmationState.CONFIRMED: frozenset(),
    DomainConfirmationState.REJECTED: frozenset(
        {DomainConfirmationState.AWAITING_CONFIRMATION}
    ),
}


class AdvisorStateError(ValueError):
    """Raised when domain confirmation preconditions or transitions fail."""

    def __init__(self, message: str, *, code: str = "DF618") -> None:
        self.code = code
        super().__init__(message)


class SplitLeakageError(ValueError):
    """Fail-closed error raised on exact or near-duplicate cross-split overlap."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "DF618",
        split_pair: str = "",
        overlap_count: int = 0,
        method: str = "exact",
        pair_ids: tuple[str, ...] = (),
    ) -> None:
        self.code = code
        self.split_pair = split_pair
        self.overlap_count = overlap_count
        self.method = method
        self.pair_ids = pair_ids
        super().__init__(message)


def _redact_secrets(text: str) -> str:
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
    return cleaned


def _digest_key(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _normalize_split(split: str) -> str:
    if not isinstance(split, str):
        raise TypeError("split must be a string")
    raw = split.strip().casefold()
    canonical = _SPLIT_ALIASES.get(raw, raw)
    if canonical not in _VALID_SPLITS:
        raise ValueError(f"Unsupported split '{split}'; expected one of train, val, holdout")
    return canonical


def _normalize_license(value: str | None) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().casefold().split())


def _normalize_tags(tags: Sequence[str]) -> tuple[str, ...]:
    cleaned = sorted(
        {
            " ".join(tag.strip().casefold().split())
            for tag in tags
            if isinstance(tag, str) and tag.strip()
        }
    )
    return tuple(cleaned)


def _validate_safe_project_id(project_id: str) -> str:
    if not isinstance(project_id, str) or not _SAFE_ID_RE.fullmatch(project_id) or ".." in project_id:
        raise ProjectGateError("project_mismatch", "Invalid project_id identifier.")
    return project_id


def _validate_score(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number or None")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


def _validate_non_negative_threshold(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a non-negative finite number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return numeric


@dataclass(frozen=True)
class TranslationFailureRecord:
    """Single translation failure candidate passed into error clustering."""

    case_id: str
    source_text: str
    expected_text: str
    actual_text: str
    error_tags: tuple[str, ...] = ()
    domain_hint: str | None = None
    status: str = "pending"
    split: str = "train"


@dataclass(frozen=True)
class DomainExample:
    """Sanitized approved non-holdout example shown for domain confirmation."""

    case_id: str
    source_text: str
    expected_text: str
    actual_text: str = ""
    error_tags: tuple[str, ...] = ()
    domain_hint: str = "unspecified"
    approved: bool = False
    split: str = "train"

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "source_text": _redact_secrets(self.source_text),
            "expected_text": _redact_secrets(self.expected_text),
            "actual_text": _redact_secrets(self.actual_text),
            "error_tags": list(self.error_tags),
            "domain_hint": self.domain_hint,
            "approved": self.approved,
            "split": self.split,
        }


@dataclass(frozen=True)
class ErrorCluster:
    """Deterministic group of approved non-holdout translation failures."""

    cluster_id: str
    domain_hint: str
    error_tags: tuple[str, ...]
    case_ids: tuple[str, ...]
    case_count: int
    examples: tuple[DomainExample, ...]

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "domain_hint": self.domain_hint,
            "error_tags": list(self.error_tags),
            "case_ids": list(self.case_ids),
            "case_count": self.case_count,
            "examples": [example.to_export_dict() for example in self.examples],
        }


@dataclass(frozen=True)
class ErrorClusterReport:
    """Clustering output plus transparent exclusion counts."""

    clusters: tuple[ErrorCluster, ...]
    total_records: int
    included_count: int
    excluded_unapproved_count: int
    excluded_holdout_count: int

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "included_count": self.included_count,
            "excluded_unapproved_count": self.excluded_unapproved_count,
            "excluded_holdout_count": self.excluded_holdout_count,
            "clusters": [cluster.to_export_dict() for cluster in self.clusters],
        }


@dataclass(frozen=True)
class DomainConfirmationSession:
    """Immutable state record for example-backed domain confirmation."""

    domain: str
    state: DomainConfirmationState = DomainConfirmationState.NEEDS_EXAMPLES
    examples: tuple[DomainExample, ...] = ()
    examples_shown_to_user: bool = False
    confirmed_by: str | None = None
    confirmation_note: str | None = None
    locked: bool = False
    updated_at: str = ""

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "state": self.state.value,
            "examples_shown_to_user": self.examples_shown_to_user,
            "locked": self.locked,
            "confirmed_by": self.confirmed_by,
            "confirmation_note": _redact_secrets(self.confirmation_note)
            if self.confirmation_note
            else None,
            "updated_at": self.updated_at,
            "examples": [example.to_export_dict() for example in self.examples],
        }


@dataclass(frozen=True)
class CandidateSource:
    """Candidate external or private translation data source."""

    source_id: str
    name: str
    domain: str
    license: str | None = None
    opt_in: bool = False
    robots_or_tos_ok: bool = False
    private_domain: bool = False
    proprietary: bool = False
    user_supplied_only: bool = False
    notes: str = ""


@dataclass(frozen=True)
class ClassifiedSource:
    """Result of fail-closed source eligibility classification."""

    source_id: str
    name: str
    domain: str
    classification: SourceClassification
    license: str | None
    reasons: tuple[str, ...]
    notes: str = ""

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "name": self.name,
            "domain": self.domain,
            "classification": self.classification.value,
            "license": self.license,
            "reasons": list(self.reasons),
            "notes": _redact_secrets(self.notes),
        }


@dataclass(frozen=True)
class SourceSeparationPlan:
    """Separated lists of collectible vs user-supplied-required sources."""

    permitted_collectible: tuple[ClassifiedSource, ...]
    user_supplied_required: tuple[ClassifiedSource, ...]

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "permitted_collectible": [item.to_export_dict() for item in self.permitted_collectible],
            "user_supplied_required": [
                item.to_export_dict() for item in self.user_supplied_required
            ],
        }


@dataclass(frozen=True)
class TranslationPair:
    """Normalized translation pair assigned to a strict dataset split."""

    pair_id: str
    source_text: str
    target_text: str
    split: str = "train"
    domain: str | None = None
    source_id: str | None = None
    rejected_text: str | None = None


@dataclass(frozen=True)
class QuarantinedPair:
    """Audit record for a pair removed by quality or deduplication checks."""

    pair_id: str
    split: str
    reason: str
    matched_pair_id: str | None = None
    similarity_score: float | None = None
    simhash_distance: int | None = None

    def to_export_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "pair_id": self.pair_id,
            "split": self.split,
            "reason": self.reason,
        }
        if self.matched_pair_id is not None:
            payload["matched_pair_id"] = self.matched_pair_id
        if self.similarity_score is not None:
            payload["similarity_score"] = self.similarity_score
        if self.simhash_distance is not None:
            payload["simhash_distance"] = self.simhash_distance
        return payload


@dataclass(frozen=True)
class SanitizedSplitReport:
    """Accepted splits and quarantine audit log after dedup and leak checks."""

    accepted_train: tuple[TranslationPair, ...]
    accepted_val: tuple[TranslationPair, ...]
    accepted_holdout: tuple[TranslationPair, ...]
    quarantined: tuple[QuarantinedPair, ...]
    reversed_pair_count: int
    split_leakage_count: int

    def to_export_dict(self) -> dict[str, Any]:
        """Export split counts and quarantine metadata without raw holdout text."""
        return {
            "accepted_train_count": len(self.accepted_train),
            "accepted_val_count": len(self.accepted_val),
            "accepted_holdout_count": len(self.accepted_holdout),
            "quarantined_count": len(self.quarantined),
            "reversed_pair_count": self.reversed_pair_count,
            "split_leakage_count": self.split_leakage_count,
            "quarantined": [item.to_export_dict() for item in self.quarantined],
        }


@dataclass(frozen=True)
class DualMetricEvaluation:
    """Dual target-domain and general-translation regression verdict."""

    verdict: DualMetricVerdict
    domain_metric_name: str
    general_metric_name: str
    domain_baseline: float | None
    domain_candidate: float | None
    domain_delta: float | None
    general_baseline: float | None
    general_candidate: float | None
    general_delta: float | None
    max_general_regression: float
    min_domain_gain: float
    reasons: tuple[str, ...]

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "domain_metric_name": self.domain_metric_name,
            "general_metric_name": self.general_metric_name,
            "domain_baseline": self.domain_baseline,
            "domain_candidate": self.domain_candidate,
            "domain_delta": self.domain_delta,
            "general_baseline": self.general_baseline,
            "general_candidate": self.general_candidate,
            "general_delta": self.general_delta,
            "max_general_regression": self.max_general_regression,
            "min_domain_gain": self.min_domain_gain,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class TranslationDataProposal:
    """Project-scoped exportable proposal containing zero raw holdout text."""

    schema_version: int
    project_id: str
    created_at: str
    error_report: ErrorClusterReport
    domain_confirmation: DomainConfirmationSession
    sources: SourceSeparationPlan
    split_report: SanitizedSplitReport | None
    evaluation: DualMetricEvaluation

    def to_export_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "created_at": self.created_at,
            "error_report": self.error_report.to_export_dict(),
            "domain_confirmation": self.domain_confirmation.to_export_dict(),
            "sources": self.sources.to_export_dict(),
            "split_report": self.split_report.to_export_dict()
            if self.split_report is not None
            else None,
            "evaluation": self.evaluation.to_export_dict(),
        }


def cluster_translation_errors(
    records: Sequence[TranslationFailureRecord],
    *,
    max_examples_per_cluster: int = 3,
) -> ErrorClusterReport:
    """Cluster approved non-holdout translation failures by domain and error tags.

    Holdout records are skipped before inspecting any text, tag, or domain hint.
    """
    if max_examples_per_cluster < 1:
        raise ValueError("max_examples_per_cluster must be >= 1")

    excluded_holdout_count = 0
    excluded_unapproved_count = 0
    grouped: dict[tuple[str, tuple[str, ...]], list[DomainExample]] = {}

    for record in records:
        split_norm = (record.split or "").strip().casefold()
        if split_norm == "holdout":
            excluded_holdout_count += 1
            continue
        status_norm = (record.status or "").strip().casefold()
        if status_norm != "approved":
            excluded_unapproved_count += 1
            continue

        canonical_split = _SPLIT_ALIASES.get(split_norm, split_norm) or "train"
        domain_norm = (
            " ".join(record.domain_hint.strip().casefold().split())
            if isinstance(record.domain_hint, str) and record.domain_hint.strip()
            else "unspecified"
        )
        tags_norm = _normalize_tags(record.error_tags)
        example = DomainExample(
            case_id=record.case_id.strip(),
            source_text=_redact_secrets(normalize_pair_text(record.source_text)),
            expected_text=_redact_secrets(normalize_pair_text(record.expected_text)),
            actual_text=_redact_secrets(normalize_pair_text(record.actual_text)),
            error_tags=tags_norm,
            domain_hint=domain_norm,
            approved=True,
            split=canonical_split,
        )
        grouped.setdefault((domain_norm, tags_norm), []).append(example)

    clusters: list[ErrorCluster] = []
    for (domain_norm, tags_norm), items in grouped.items():
        case_ids = tuple(item.case_id for item in items)
        cluster_id = stable_digest(
            "cluster",
            {"domain_hint": domain_norm, "error_tags": list(tags_norm)},
        )
        clusters.append(
            ErrorCluster(
                cluster_id=cluster_id,
                domain_hint=domain_norm,
                error_tags=tags_norm,
                case_ids=case_ids,
                case_count=len(items),
                examples=tuple(items[:max_examples_per_cluster]),
            )
        )

    clusters.sort(key=lambda item: (-item.case_count, item.cluster_id))
    included_count = sum(cluster.case_count for cluster in clusters)
    return ErrorClusterReport(
        clusters=tuple(clusters),
        total_records=len(records),
        included_count=included_count,
        excluded_unapproved_count=excluded_unapproved_count,
        excluded_holdout_count=excluded_holdout_count,
    )


def _validate_domain_examples(examples: Sequence[DomainExample]) -> tuple[DomainExample, ...]:
    if not examples:
        raise AdvisorStateError("At least one concrete approved example is required.")
    sanitized: list[DomainExample] = []
    for item in examples:
        split_norm = (item.split or "").strip().casefold()
        if split_norm == "holdout":
            raise AdvisorStateError("Holdout examples cannot be used for domain confirmation.")
        if not item.approved:
            raise AdvisorStateError(
                f"Example '{item.case_id}' is not approved for domain confirmation."
            )
        case_id = item.case_id.strip()
        source_text = normalize_pair_text(item.source_text)
        expected_text = normalize_pair_text(item.expected_text)
        if not case_id or not source_text or not expected_text:
            raise AdvisorStateError("Domain confirmation examples must have non-empty text fields.")
        sanitized.append(
            DomainExample(
                case_id=case_id,
                source_text=_redact_secrets(source_text),
                expected_text=_redact_secrets(expected_text),
                actual_text=_redact_secrets(normalize_pair_text(item.actual_text)),
                error_tags=_normalize_tags(item.error_tags),
                domain_hint=(
                    " ".join(item.domain_hint.strip().casefold().split())
                    if item.domain_hint and item.domain_hint.strip()
                    else "unspecified"
                ),
                approved=True,
                split=_SPLIT_ALIASES.get(split_norm, split_norm) or "train",
            )
        )
    return tuple(sanitized)


def _require_transition(
    current: DomainConfirmationState, target: DomainConfirmationState
) -> None:
    if target not in _ALLOWED_DOMAIN_TRANSITIONS[current]:
        raise AdvisorStateError(
            f"Invalid domain confirmation transition: {current.value} -> {target.value}"
        )


def create_domain_confirmation(
    domain: str,
    *,
    examples: Sequence[DomainExample] = (),
) -> DomainConfirmationSession:
    """Create a domain confirmation session starting in ``NEEDS_EXAMPLES``."""
    clean_domain = " ".join(domain.strip().casefold().split()) if isinstance(domain, str) else ""
    if not clean_domain:
        raise AdvisorStateError("domain must be a non-empty string.")
    session = DomainConfirmationSession(
        domain=clean_domain,
        state=DomainConfirmationState.NEEDS_EXAMPLES,
        updated_at=utc_now_iso(),
    )
    if examples:
        return present_domain_examples(session, examples)
    return session


def present_domain_examples(
    session: DomainConfirmationSession,
    examples: Sequence[DomainExample],
) -> DomainConfirmationSession:
    """Attach approved non-holdout examples and move to ``AWAITING_CONFIRMATION``."""
    _require_transition(session.state, DomainConfirmationState.AWAITING_CONFIRMATION)
    validated = _validate_domain_examples(examples)
    return DomainConfirmationSession(
        domain=session.domain,
        state=DomainConfirmationState.AWAITING_CONFIRMATION,
        examples=validated,
        examples_shown_to_user=True,
        confirmed_by=None,
        confirmation_note=None,
        locked=False,
        updated_at=utc_now_iso(),
    )


def confirm_domain(
    session: DomainConfirmationSession,
    *,
    user_confirmed: bool,
    confirmed_by: str | None = None,
    note: str | None = None,
) -> DomainConfirmationSession:
    """Lock a domain plan only after concrete approved examples were shown and confirmed."""
    _require_transition(session.state, DomainConfirmationState.CONFIRMED)
    validated = _validate_domain_examples(session.examples)
    if not session.examples_shown_to_user:
        raise AdvisorStateError("Examples must be shown to the user before confirmation.")
    if user_confirmed is not True:
        raise AdvisorStateError("Explicit user confirmation is required to lock a domain plan.")
    clean_actor = confirmed_by.strip() if isinstance(confirmed_by, str) and confirmed_by.strip() else None
    clean_note = _redact_secrets(note.strip()) if isinstance(note, str) and note.strip() else None
    return DomainConfirmationSession(
        domain=session.domain,
        state=DomainConfirmationState.CONFIRMED,
        examples=validated,
        examples_shown_to_user=True,
        confirmed_by=clean_actor,
        confirmation_note=clean_note,
        locked=True,
        updated_at=utc_now_iso(),
    )


def reject_domain(
    session: DomainConfirmationSession,
    *,
    reason: str | None = None,
) -> DomainConfirmationSession:
    """Reject a proposed domain confirmation and keep the domain unlocked."""
    _require_transition(session.state, DomainConfirmationState.REJECTED)
    clean_reason = (
        _redact_secrets(reason.strip()) if isinstance(reason, str) and reason.strip() else None
    )
    return DomainConfirmationSession(
        domain=session.domain,
        state=DomainConfirmationState.REJECTED,
        examples=session.examples,
        examples_shown_to_user=session.examples_shown_to_user,
        confirmed_by=None,
        confirmation_note=clean_reason,
        locked=False,
        updated_at=utc_now_iso(),
    )


def assert_domain_plan_locked(session: DomainConfirmationSession) -> None:
    """Fail closed unless a domain confirmation session is locked with examples."""
    if session.state != DomainConfirmationState.CONFIRMED or not session.locked:
        raise AdvisorStateError(
            f"Domain plan is not locked (state={session.state.value})."
        )
    if not session.examples_shown_to_user:
        raise AdvisorStateError("Domain plan cannot be locked without showing examples.")
    _validate_domain_examples(session.examples)


def classify_data_source(source: CandidateSource) -> ClassifiedSource:
    """Classify a candidate data source fail-closed by license, opt-in, and TOS."""
    reasons: list[str] = []
    norm_license = _normalize_license(source.license)

    if source.user_supplied_only:
        reasons.append("user_supplied_only")
    if source.proprietary:
        reasons.append("proprietary")
    if source.private_domain:
        reasons.append("private_domain")
    if not norm_license:
        reasons.append("missing_license")
    elif norm_license not in PERMITTED_LICENSES:
        reasons.append(f"unapproved_license:{norm_license}")
    if source.opt_in is not True:
        reasons.append("missing_opt_in")
    if source.robots_or_tos_ok is not True:
        reasons.append("missing_robots_or_tos_approval")

    classification = (
        SourceClassification.USER_SUPPLIED_REQUIRED
        if reasons
        else SourceClassification.PERMITTED_COLLECTIBLE
    )
    return ClassifiedSource(
        source_id=source.source_id.strip(),
        name=source.name.strip(),
        domain=" ".join(source.domain.strip().casefold().split()) or "unspecified",
        classification=classification,
        license=norm_license or None,
        reasons=tuple(reasons) if reasons else ("permitted_license_and_opt_in_verified",),
        notes=_redact_secrets(source.notes),
    )


def separate_data_sources(sources: Sequence[CandidateSource]) -> SourceSeparationPlan:
    """Partition candidate data sources into collectible vs user-supplied-required."""
    permitted: list[ClassifiedSource] = []
    user_supplied: list[ClassifiedSource] = []
    for source in sources:
        classified = classify_data_source(source)
        if classified.classification == SourceClassification.PERMITTED_COLLECTIBLE:
            permitted.append(classified)
        else:
            user_supplied.append(classified)
    permitted.sort(key=lambda item: item.source_id)
    user_supplied.sort(key=lambda item: item.source_id)
    return SourceSeparationPlan(
        permitted_collectible=tuple(permitted),
        user_supplied_required=tuple(user_supplied),
    )


@dataclass(frozen=True)
class _PreparedPair:
    pair: TranslationPair
    norm_source: str
    norm_target: str
    norm_rejected: str | None
    source_key: bytes
    shingles: frozenset[int]
    simhash: str


def _assert_no_exact_cross_split_overlap(
    left_name: str,
    left_items: Sequence[_PreparedPair],
    right_name: str,
    right_items: Sequence[_PreparedPair],
) -> None:
    split_pair = f"{left_name}/{right_name}"
    try:
        assert_disjoint_splits(
            [item.norm_source for item in left_items],
            [item.norm_source for item in right_items],
        )
        assert_disjoint_splits(
            [f"{item.norm_source}\t{item.norm_target}" for item in left_items],
            [f"{item.norm_source}\t{item.norm_target}" for item in right_items],
        )
    except StudioError as exc:
        raise SplitLeakageError(
            f"Exact cross-split leakage detected between {split_pair}",
            code=exc.code,
            split_pair=split_pair,
            overlap_count=1,
            method="exact",
        ) from None


def _check_near_duplicate(
    candidate: _PreparedPair,
    existing: _PreparedPair,
    *,
    jaccard_threshold: float,
    simhash_max_bits: int,
    min_simhash_shingles: int,
) -> tuple[str | None, float, int | None]:
    if not candidate.shingles or not existing.shingles:
        return None, 0.0, None
    jac = jaccard_similarity(candidate.shingles, existing.shingles)
    dist: int | None = None
    if (
        len(candidate.shingles) >= min_simhash_shingles
        and len(existing.shingles) >= min_simhash_shingles
    ):
        dist = hamming_distance(candidate.simhash, existing.simhash)
    if jac >= jaccard_threshold:
        return "near_duplicate_jaccard", round(jac, 4), dist
    if dist is not None and dist <= simhash_max_bits:
        return "near_duplicate_simhash", round(jac, 4), dist
    return None, round(jac, 4), dist


def deduplicate_and_guard_splits(
    pairs: Sequence[TranslationPair],
    *,
    jaccard_threshold: float = TEXT_JACCARD_THRESHOLD,
    simhash_max_bits: int = NEAR_DUPLICATE_BITS,
    min_simhash_shingles: int = DEFAULT_MIN_SIMHASH_SHINGLES,
) -> SanitizedSplitReport:
    """Normalize, screen quality, quarantine near-duplicates, and enforce disjoint splits.

    Any exact or near-duplicate overlap across ``train``, ``val``, and ``holdout``
    raises :class:`SplitLeakageError` without exposing raw ``val``/``holdout`` text.
    """
    if not 0.0 < jaccard_threshold <= 1.0:
        raise ValueError("jaccard_threshold must be in (0, 1]")
    if simhash_max_bits < 0:
        raise ValueError("simhash_max_bits must be >= 0")
    if min_simhash_shingles < 1:
        raise ValueError("min_simhash_shingles must be >= 1")

    gate = PairQualityGate()
    quarantined: list[QuarantinedPair] = []
    by_split: dict[str, list[_PreparedPair]] = {"train": [], "val": [], "holdout": []}

    for pair in pairs:
        canonical_split = _normalize_split(pair.split)
        norm_source = normalize_pair_text(pair.source_text)
        norm_target = normalize_pair_text(pair.target_text)
        norm_rejected = (
            normalize_pair_text(pair.rejected_text) if pair.rejected_text is not None else None
        )
        if not norm_source or not norm_target:
            quarantined.append(
                QuarantinedPair(
                    pair_id=pair.pair_id,
                    split=canonical_split,
                    reason="empty_text",
                )
            )
            continue

        shingles = text_shingles(norm_source)
        prepared = _PreparedPair(
            pair=TranslationPair(
                pair_id=pair.pair_id,
                source_text=norm_source,
                target_text=norm_target,
                split=canonical_split,
                domain=pair.domain,
                source_id=pair.source_id,
                rejected_text=norm_rejected,
            ),
            norm_source=norm_source,
            norm_target=norm_target,
            norm_rejected=norm_rejected,
            source_key=_digest_key(norm_source),
            shingles=shingles,
            simhash=text_simhash(shingles) if shingles else "0" * 16,
        )
        by_split[canonical_split].append(prepared)

    # 1. Fail closed on exact cross-split overlaps (reusing split_guard.assert_disjoint_splits).
    split_comparisons = (
        ("train", "val"),
        ("train", "holdout"),
        ("val", "holdout"),
    )
    for left_name, right_name in split_comparisons:
        _assert_no_exact_cross_split_overlap(
            left_name,
            by_split[left_name],
            right_name,
            by_split[right_name],
        )

    # Also register prompts in PairQualityGate to track split leakage count deterministically.
    for split_name in ("train", "val", "holdout"):
        for item in by_split[split_name]:
            if gate.check_split(item.source_key, split_name):
                raise SplitLeakageError(
                    f"Cross-split prompt leakage detected involving {split_name}",
                    split_pair=split_name,
                    overlap_count=gate.split_leakage_count,
                    method="exact",
                )

    # 2. Fail closed on near-duplicate cross-split overlaps without leaking val/holdout text.
    for left_name, right_name in split_comparisons:
        for left_item in by_split[left_name]:
            for right_item in by_split[right_name]:
                reason, jac, dist = _check_near_duplicate(
                    right_item,
                    left_item,
                    jaccard_threshold=jaccard_threshold,
                    simhash_max_bits=simhash_max_bits,
                    min_simhash_shingles=min_simhash_shingles,
                )
                if reason is not None:
                    method = "jaccard" if reason == "near_duplicate_jaccard" else "simhash"
                    score_detail = f"jaccard={jac}" if method == "jaccard" else f"hamming={dist}"
                    raise SplitLeakageError(
                        f"Near-duplicate cross-split leakage detected between "
                        f"{left_name}/{right_name} ({method}, {score_detail})",
                        split_pair=f"{left_name}/{right_name}",
                        overlap_count=1,
                        method=method,
                        pair_ids=(left_item.pair.pair_id, right_item.pair.pair_id),
                    )

    # 3. Within-split quality screening and near-duplicate quarantine.
    accepted: dict[str, list[_PreparedPair]] = {"train": [], "val": [], "holdout": []}
    for split_name in ("train", "val", "holdout"):
        exact_seen: dict[tuple[str, str], str] = {}
        kept = accepted[split_name]
        for item in by_split[split_name]:
            if item.norm_rejected is not None:
                if gate.is_identical_normalized(item.norm_target, item.norm_rejected):
                    quarantined.append(
                        QuarantinedPair(
                            pair_id=item.pair.pair_id,
                            split=split_name,
                            reason="identical_normalized_preference",
                        )
                    )
                    continue
                is_reversed, is_dup_triplet = gate.check_and_register(
                    prompt_key=item.source_key,
                    chosen=item.norm_target,
                    rejected=item.norm_rejected,
                )
                if is_reversed:
                    quarantined.append(
                        QuarantinedPair(
                            pair_id=item.pair.pair_id,
                            split=split_name,
                            reason="reversed_preference_conflict",
                        )
                    )
                    continue
                if is_dup_triplet:
                    quarantined.append(
                        QuarantinedPair(
                            pair_id=item.pair.pair_id,
                            split=split_name,
                            reason="duplicate_preference_triplet",
                        )
                    )
                    continue

            exact_key = (item.norm_source, item.norm_target)
            if exact_key in exact_seen:
                quarantined.append(
                    QuarantinedPair(
                        pair_id=item.pair.pair_id,
                        split=split_name,
                        reason="exact_duplicate",
                        matched_pair_id=exact_seen[exact_key],
                        similarity_score=1.0,
                        simhash_distance=0,
                    )
                )
                continue

            dup_reason: str | None = None
            dup_match_id: str | None = None
            dup_score: float | None = None
            dup_dist: int | None = None
            for existing in kept:
                reason, jac, dist = _check_near_duplicate(
                    item,
                    existing,
                    jaccard_threshold=jaccard_threshold,
                    simhash_max_bits=simhash_max_bits,
                    min_simhash_shingles=min_simhash_shingles,
                )
                if reason is not None:
                    dup_reason = reason
                    dup_match_id = existing.pair.pair_id
                    dup_score = jac
                    dup_dist = dist
                    break

            if dup_reason is not None:
                quarantined.append(
                    QuarantinedPair(
                        pair_id=item.pair.pair_id,
                        split=split_name,
                        reason=dup_reason,
                        matched_pair_id=dup_match_id,
                        similarity_score=dup_score,
                        simhash_distance=dup_dist,
                    )
                )
                continue

            exact_seen[exact_key] = item.pair.pair_id
            kept.append(item)

    # 4. Final belt-and-suspenders disjointness check via split_guard.
    for left_name, right_name in split_comparisons:
        _assert_no_exact_cross_split_overlap(
            left_name,
            accepted[left_name],
            right_name,
            accepted[right_name],
        )

    return SanitizedSplitReport(
        accepted_train=tuple(item.pair for item in accepted["train"]),
        accepted_val=tuple(item.pair for item in accepted["val"]),
        accepted_holdout=tuple(item.pair for item in accepted["holdout"]),
        quarantined=tuple(quarantined),
        reversed_pair_count=gate.reversed_pair_count,
        split_leakage_count=gate.split_leakage_count,
    )


def evaluate_dual_translation_metrics(
    *,
    domain_baseline: float | None,
    domain_candidate: float | None,
    general_baseline: float | None,
    general_candidate: float | None,
    max_general_regression: float = DEFAULT_MAX_GENERAL_REGRESSION,
    min_domain_gain: float = 0.0,
    domain_metric_name: str = "domain_translation",
    general_metric_name: str = "general_translation",
) -> DualMetricEvaluation:
    """Evaluate candidate translation quality against both domain and general baselines."""
    max_reg = _validate_non_negative_threshold(max_general_regression, "max_general_regression")
    min_gain = _validate_non_negative_threshold(min_domain_gain, "min_domain_gain")
    d_base = _validate_score(domain_baseline, "domain_baseline")
    d_cand = _validate_score(domain_candidate, "domain_candidate")
    g_base = _validate_score(general_baseline, "general_baseline")
    g_cand = _validate_score(general_candidate, "general_candidate")

    missing = [
        name
        for name, val in (
            ("domain_baseline", d_base),
            ("domain_candidate", d_cand),
            ("general_baseline", g_base),
            ("general_candidate", g_cand),
        )
        if val is None
    ]
    if missing:
        return DualMetricEvaluation(
            verdict=DualMetricVerdict.UNVERIFIED,
            domain_metric_name=domain_metric_name,
            general_metric_name=general_metric_name,
            domain_baseline=d_base,
            domain_candidate=d_cand,
            domain_delta=None,
            general_baseline=g_base,
            general_candidate=g_cand,
            general_delta=None,
            max_general_regression=max_reg,
            min_domain_gain=min_gain,
            reasons=(f"missing_metrics:{','.join(missing)}",),
        )

    assert d_base is not None and d_cand is not None
    assert g_base is not None and g_cand is not None
    domain_delta = d_cand - d_base
    general_delta = g_cand - g_base

    if general_delta < -(max_reg + _FLOAT_EPS):
        verdict = DualMetricVerdict.REGRESSION_DETECTED
        reasons = (
            f"general_regression_exceeded:{general_delta:.6f}<-{max_reg:.6f}",
        )
    elif domain_delta > min_gain + _FLOAT_EPS:
        verdict = DualMetricVerdict.IMPROVED
        reasons = ("domain_improved_and_general_within_tolerance",)
    elif domain_delta < -_FLOAT_EPS:
        verdict = DualMetricVerdict.WORSE
        reasons = ("domain_score_decreased",)
    else:
        verdict = DualMetricVerdict.NO_IMPROVEMENT
        reasons = ("domain_gain_below_threshold",)

    return DualMetricEvaluation(
        verdict=verdict,
        domain_metric_name=domain_metric_name,
        general_metric_name=general_metric_name,
        domain_baseline=d_base,
        domain_candidate=d_cand,
        domain_delta=round(domain_delta, 10),
        general_baseline=g_base,
        general_candidate=g_cand,
        general_delta=round(general_delta, 10),
        max_general_regression=max_reg,
        min_domain_gain=min_gain,
        reasons=reasons,
    )


def advisor_ledger_path(
    workspace: str | Path | None,
    *,
    expected_project_id: str,
) -> Path:
    """Resolve the project-scoped advisor ledger path after fail-closed verification."""
    identity = verify_project_target(
        workspace,
        expected_project_id=expected_project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    pid = _validate_safe_project_id(identity.project_id)
    root = Path(workspace).resolve(strict=True)  # type: ignore[arg-type]
    target = root / ADVISOR_LEDGER_SUBDIR / f"{pid}.json"
    ancestor = target
    while not ancestor.exists() and not ancestor.is_symlink():
        if ancestor == ancestor.parent:
            break
        ancestor = ancestor.parent
    try:
        reject_link_ancestors(ancestor)
    except (OSError, ValueError):
        raise ProjectGateError(
            "project_mismatch", "Advisor ledger path contains forbidden symlinks."
        ) from None
    if target.is_symlink():
        raise ProjectGateError("project_mismatch", "Advisor ledger target cannot be a symlink.")
    return target


def build_translation_data_proposal(
    workspace: str | Path | None,
    *,
    expected_project_id: str,
    failure_records: Sequence[TranslationFailureRecord],
    domain_confirmation: DomainConfirmationSession,
    candidate_sources: Sequence[CandidateSource],
    candidate_pairs: Sequence[TranslationPair] | None = None,
    evaluation: DualMetricEvaluation | None = None,
    jaccard_threshold: float = TEXT_JACCARD_THRESHOLD,
    simhash_max_bits: int = NEAR_DUPLICATE_BITS,
) -> TranslationDataProposal:
    """Build a project-scoped translation data proposal with zero holdout leakage."""
    identity = verify_project_target(
        workspace,
        expected_project_id=expected_project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    if domain_confirmation.examples:
        _validate_domain_examples(domain_confirmation.examples)

    error_report = cluster_translation_errors(failure_records)
    sources = separate_data_sources(candidate_sources)
    split_report = (
        deduplicate_and_guard_splits(
            candidate_pairs,
            jaccard_threshold=jaccard_threshold,
            simhash_max_bits=simhash_max_bits,
        )
        if candidate_pairs is not None
        else None
    )
    final_eval = (
        evaluation
        if evaluation is not None
        else evaluate_dual_translation_metrics(
            domain_baseline=None,
            domain_candidate=None,
            general_baseline=None,
            general_candidate=None,
        )
    )
    return TranslationDataProposal(
        schema_version=ADVISOR_SCHEMA_VERSION,
        project_id=identity.project_id,
        created_at=utc_now_iso(),
        error_report=error_report,
        domain_confirmation=domain_confirmation,
        sources=sources,
        split_report=split_report,
        evaluation=final_eval,
    )


def save_advisor_proposal(
    workspace: str | Path | None,
    *,
    expected_project_id: str,
    proposal: TranslationDataProposal,
) -> Path:
    """Atomically persist an advisor proposal scoped to ``expected_project_id``."""
    target = advisor_ledger_path(workspace, expected_project_id=expected_project_id)
    if proposal.project_id != expected_project_id:
        raise ProjectGateError(
            "project_mismatch",
            "Proposal project_id does not match the authorized project.",
            expected_project_id=expected_project_id,
            actual_project_id=proposal.project_id,
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    reject_link_ancestors(target.parent)
    payload = json.dumps(
        proposal.to_export_dict(),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    atomic_write_text(target, payload)
    reject_link_ancestors(target)
    return target


def load_advisor_proposal(
    workspace: str | Path | None,
    *,
    expected_project_id: str,
) -> dict[str, Any] | None:
    """Load the persisted advisor proposal for ``expected_project_id`` if present."""
    target = advisor_ledger_path(workspace, expected_project_id=expected_project_id)
    if not target.exists() and not target.is_symlink():
        return None
    meta = target.lstat()
    if is_link_metadata(meta) or not target.is_file():
        raise ProjectGateError("project_mismatch", "Advisor ledger path is not a regular file.")
    reject_link_ancestors(target)
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("schema_version") != ADVISOR_SCHEMA_VERSION:
        raise ProjectGateError("project_mismatch", "Advisor ledger schema is invalid.")
    if raw.get("project_id") != expected_project_id:
        raise ProjectGateError(
            "project_mismatch",
            "Persisted advisor ledger does not belong to the authorized project.",
            expected_project_id=expected_project_id,
            actual_project_id=str(raw.get("project_id")),
        )
    return dict(raw)
