"""DF-127: fail-closed model swap evidence binding, policy checks, and durable state.

Reuses existing DataForge verification primitives without duplicating them:
- ``impact.verification_scope``: DF-126 tamper-evident v1.0 verification scopes
- ``studio.runner_protocol.atomic_write_json``: temp file + fsync + ``os.replace``
- ``security.paths.reject_link_ancestors``: symlink/reparse ancestor rejection
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from dataforge_workbench.impact.verification_scope import (
    VerificationScopeError,
    compute_sha256_file,
    validate_verification_scope,
    verify_scope_against_artifacts,
)
from dataforge_workbench.security.paths import reject_link_ancestors

from .models import StudioError, require_text
from .runner_protocol import atomic_write_json

SWAP_STATE_SCHEMA = "dataforge.studio.model_swap_state.v1"
MANUAL_SCORE_SOURCES = frozenset({"user_imported", "manual", "self_reported"})
DEFAULT_ALLOWED_SCORE_SOURCES = frozenset({"live_eval", "machine_run"})
DEFAULT_FORBIDDEN_METHODS = frozenset({"manual_review", "simulation_only"})
DEFAULT_ALLOWED_POLICY_ROLES = frozenset(
    {"human_operator", "owner", "admin", "release_manager", "autonomous_gate"}
)
DEFAULT_ALLOWED_OVERRIDE_ROLES = frozenset(
    {"human_operator", "owner", "admin", "release_manager"}
)
DEFAULT_REQUIRED_PERMISSIONS = frozenset({"swap:promote"})
REQUIRED_OVERRIDE_PERMISSION = "swap:manual_override"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STATE_CORE_FIELDS = (
    "schema_version",
    "api_model_id",
    "active_sha256",
    "previous_sha256",
    "active_artifact_ref",
    "previous_artifact_ref",
    "active_adapter_sha256",
    "previous_adapter_sha256",
    "pending_swap",
    "history",
    "audit_log",
)
_BASELINE_ROLES = frozenset({"baseline", "baseline_model"})
_CANDIDATE_ROLES = frozenset({"candidate", "candidate_model", "model"})
_ADAPTER_ROLES = frozenset({"adapter", "candidate_adapter"})


class SwapMode(StrEnum):
    """Execution mode for a model swap transition."""

    POLICY_GATED = "policy_gated"
    MANUAL_OVERRIDE = "manual_override"
    LEGACY = "legacy"


class SwapVerificationVerdict(StrEnum):
    """Typed verification verdict attached to a swap receipt or rejection."""

    VERIFIED = "VERIFIED"
    MANUAL_OVERRIDE_AUTHORIZED = "MANUAL_OVERRIDE_AUTHORIZED"
    REJECTED = "REJECTED"


class SwapErrorCode(StrEnum):
    """Machine-readable fail-closed error codes for DF-127 model swaps."""

    CONFIRMATION_REQUIRED = "SWAP_CONFIRMATION_REQUIRED"
    NO_DISTINCT_TARGET = "SWAP_NO_DISTINCT_TARGET"
    INVALID_DIGEST = "SWAP_INVALID_DIGEST"
    IDENTITY_MISMATCH = "SWAP_IDENTITY_MISMATCH"
    ARTIFACT_MISSING = "SWAP_ARTIFACT_MISSING"
    ARTIFACT_TAMPERED = "SWAP_ARTIFACT_TAMPERED"
    EVIDENCE_MISSING = "SWAP_EVIDENCE_MISSING"
    EVIDENCE_TAMPERED = "SWAP_EVIDENCE_TAMPERED"
    SCOPE_INVALID = "SWAP_SCOPE_INVALID"
    SCOPE_LEGACY_REJECTED = "SWAP_SCOPE_LEGACY_REJECTED"
    SCOPE_VERDICT_REJECTED = "SWAP_SCOPE_VERDICT_REJECTED"
    SCOPE_INSUFFICIENT_SAMPLES = "SWAP_SCOPE_INSUFFICIENT_SAMPLES"
    SCOPE_HOLDOUT_NOT_ISOLATED = "SWAP_SCOPE_HOLDOUT_NOT_ISOLATED"
    SCOPE_METHOD_REJECTED = "SWAP_SCOPE_METHOD_REJECTED"
    MANUAL_SCORE_REJECTED = "SWAP_MANUAL_SCORE_REJECTED"
    COMPARISON_REJECTED = "SWAP_COMPARISON_REJECTED"
    PERMISSION_DENIED = "SWAP_PERMISSION_DENIED"
    POLICY_MISMATCH = "SWAP_POLICY_MISMATCH"
    OVERRIDE_FORBIDDEN = "SWAP_OVERRIDE_FORBIDDEN"
    OVERRIDE_INVALID = "SWAP_OVERRIDE_INVALID"
    SERVED_DIGEST_MISMATCH = "SWAP_SERVED_DIGEST_MISMATCH"
    LOAD_FAILED = "SWAP_LOAD_FAILED"
    ROLLBACK_FAILED = "SWAP_ROLLBACK_FAILED"
    STATE_CORRUPTED = "SWAP_STATE_CORRUPTED"


class SwapEvidenceError(StudioError):
    """Fail-closed swap error carrying a typed DF-127 reason code and details."""

    def __init__(
        self,
        reason_code: SwapErrorCode,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__("DF618", message)
        self.reason_code = reason_code
        self.details: dict[str, Any] = dict(details or {})


def _require_sha256(value: Any, label: str, *, code: SwapErrorCode = SwapErrorCode.INVALID_DIGEST) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise SwapEvidenceError(code, f"{label} must be a lowercase 64-character SHA-256 digest")
    return value


def _sha_equal(left: str, right: str) -> bool:
    return hmac.compare_digest(left, right)


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    )


def _validate_non_negative_finite(value: float | None, label: str) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise SwapEvidenceError(SwapErrorCode.POLICY_MISMATCH, f"{label} must be finite and non-negative")
    return float(value)


def normalize_swap_mode(value: SwapMode | str | None) -> SwapMode | None:
    """Parse an explicit swap mode value fail-closed."""
    if value is None:
        return None
    if isinstance(value, SwapMode):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned == "autonomous":
            return SwapMode.POLICY_GATED
        for mode in SwapMode:
            if cleaned == mode.value:
                return mode
    raise SwapEvidenceError(SwapErrorCode.POLICY_MISMATCH, f"Unsupported swap_mode: {value!r}")


@dataclass(frozen=True)
class SwapPolicy:
    """Policy governing evidence, scope, role, and permission requirements for a swap."""

    policy_id: str = "default"
    policy_digest: str | None = None
    require_verification_scope: bool = True
    require_live_eval: bool = True
    allowed_score_sources: frozenset[str] = DEFAULT_ALLOWED_SCORE_SOURCES
    forbidden_methods: frozenset[str] = DEFAULT_FORBIDDEN_METHODS
    allowed_methods: frozenset[str] | None = None
    min_samples: int = 1
    require_holdout_isolated: bool = True
    allowed_roles: frozenset[str] = DEFAULT_ALLOWED_POLICY_ROLES
    required_permissions: frozenset[str] = DEFAULT_REQUIRED_PERMISSIONS
    allow_manual_override: bool = False
    aa_noise_band: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy_id", require_text(self.policy_id, "policy_id", max_chars=128))
        if self.policy_digest is not None:
            object.__setattr__(
                self,
                "policy_digest",
                _require_sha256(self.policy_digest, "policy_digest", code=SwapErrorCode.POLICY_MISMATCH),
            )
        for flag_name in (
            "require_verification_scope",
            "require_live_eval",
            "require_holdout_isolated",
            "allow_manual_override",
        ):
            if type(getattr(self, flag_name)) is not bool:
                raise SwapEvidenceError(SwapErrorCode.POLICY_MISMATCH, f"{flag_name} must be a boolean")
        if type(self.min_samples) is not int or self.min_samples < 0:
            raise SwapEvidenceError(
                SwapErrorCode.POLICY_MISMATCH, "min_samples must be a non-negative integer"
            )
        object.__setattr__(
            self,
            "aa_noise_band",
            _validate_non_negative_finite(self.aa_noise_band, "aa_noise_band"),
        )
        object.__setattr__(self, "allowed_score_sources", frozenset(self.allowed_score_sources))
        object.__setattr__(self, "forbidden_methods", frozenset(self.forbidden_methods))
        if self.allowed_methods is not None:
            object.__setattr__(self, "allowed_methods", frozenset(self.allowed_methods))
        object.__setattr__(self, "allowed_roles", frozenset(self.allowed_roles))
        object.__setattr__(self, "required_permissions", frozenset(self.required_permissions))

    def compute_digest(self) -> str:
        """Return deterministic SHA-256 digest of the policy configuration."""
        payload = {
            "policy_id": self.policy_id,
            "require_verification_scope": self.require_verification_scope,
            "require_live_eval": self.require_live_eval,
            "allowed_score_sources": sorted(self.allowed_score_sources),
            "forbidden_methods": sorted(self.forbidden_methods),
            "allowed_methods": sorted(self.allowed_methods) if self.allowed_methods is not None else None,
            "min_samples": self.min_samples,
            "require_holdout_isolated": self.require_holdout_isolated,
            "allowed_roles": sorted(self.allowed_roles),
            "required_permissions": sorted(self.required_permissions),
            "allow_manual_override": self.allow_manual_override,
            "aa_noise_band": self.aa_noise_band,
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SwapAuthorization:
    """Caller identity, role/permission grant, and approval bound to a target swap."""

    caller_id: str
    role: str
    permissions: frozenset[str]
    approved: bool
    target_sha256: str
    api_model_id: str | None = None
    policy_digest: str | None = None
    adapter_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "caller_id", require_text(self.caller_id, "caller_id", max_chars=128))
        object.__setattr__(self, "role", require_text(self.role, "role", max_chars=64))
        object.__setattr__(self, "permissions", frozenset(self.permissions))
        object.__setattr__(
            self,
            "target_sha256",
            _require_sha256(self.target_sha256, "authorization.target_sha256"),
        )
        if self.policy_digest is not None:
            object.__setattr__(
                self,
                "policy_digest",
                _require_sha256(
                    self.policy_digest, "authorization.policy_digest", code=SwapErrorCode.POLICY_MISMATCH
                ),
            )
        if self.adapter_sha256 is not None:
            object.__setattr__(
                self,
                "adapter_sha256",
                _require_sha256(self.adapter_sha256, "authorization.adapter_sha256"),
            )


@dataclass(frozen=True)
class ManualOverrideAuthorization:
    """Explicit, audited human override authorization (never allowed for agents or silently)."""

    authorized_by: str
    actor_kind: str
    role: str
    permissions: frozenset[str]
    reason: str
    target_sha256: str
    confirmed: bool = True
    api_model_id: str | None = None
    ticket_or_ref: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "authorized_by", require_text(self.authorized_by, "authorized_by", max_chars=128))
        object.__setattr__(self, "actor_kind", require_text(self.actor_kind, "actor_kind", max_chars=32))
        object.__setattr__(self, "role", require_text(self.role, "role", max_chars=64))
        object.__setattr__(self, "reason", require_text(self.reason, "reason", max_chars=512))
        object.__setattr__(self, "permissions", frozenset(self.permissions))
        object.__setattr__(
            self,
            "target_sha256",
            _require_sha256(self.target_sha256, "manual_override.target_sha256"),
        )


@dataclass(frozen=True)
class SwapVerificationResult:
    """Structured result emitted by DF-127 swap evidence verification."""

    verdict: SwapVerificationVerdict
    swap_mode: SwapMode
    api_model_id: str
    baseline_sha256: str
    candidate_sha256: str
    adapter_sha256: str | None = None
    policy_id: str | None = None
    policy_digest: str | None = None
    caller_id: str | None = None
    caller_role: str | None = None
    scope_content_sha256: str | None = None
    scope_method: str | None = None
    scope_sample_count: int | None = None
    checked_inputs: int = 0
    checked_evidence: int = 0
    evidence_bypassed: bool = False
    override_reason: str | None = None
    override_ticket_or_ref: str | None = None

    def to_receipt_fields(self) -> dict[str, Any]:
        """Serialize additive audit fields merged into a committed swap receipt."""
        fields: dict[str, Any] = {
            "swap_mode": self.swap_mode.value,
            "verification_verdict": self.verdict.value,
            "evidence_bypassed": self.evidence_bypassed,
            "verified_evidence": self.verdict == SwapVerificationVerdict.VERIFIED,
            "checked_inputs": self.checked_inputs,
            "checked_evidence": self.checked_evidence,
        }
        if self.adapter_sha256 is not None:
            fields["adapter_sha256"] = self.adapter_sha256
        if self.policy_id is not None:
            fields["policy_id"] = self.policy_id
        if self.policy_digest is not None:
            fields["policy_digest"] = self.policy_digest
        if self.caller_id is not None:
            fields["caller_id"] = self.caller_id
        if self.caller_role is not None:
            fields["caller_role"] = self.caller_role
        if self.scope_content_sha256 is not None:
            fields["scope_content_sha256"] = self.scope_content_sha256
        if self.scope_method is not None:
            fields["scope_method"] = self.scope_method
        if self.scope_sample_count is not None:
            fields["scope_sample_count"] = self.scope_sample_count
        if self.verdict == SwapVerificationVerdict.MANUAL_OVERRIDE_AUTHORIZED:
            fields["manual_override"] = True
            fields["override_actor"] = self.caller_id
            fields["override_reason"] = self.override_reason
            if self.override_ticket_or_ref is not None:
                fields["override_ticket_or_ref"] = self.override_ticket_or_ref
        return fields


def _verify_file_digest_at_swap(
    path: str | Path,
    expected_sha256: str,
    label: str,
) -> None:
    target = Path(path)
    try:
        actual_sha, _ = compute_sha256_file(target)
    except OSError as exc:
        raise SwapEvidenceError(
            SwapErrorCode.ARTIFACT_MISSING,
            f"{label} file missing or unreadable at swap time: {target}",
            details={"label": label, "path": str(target)},
        ) from exc
    if not _sha_equal(actual_sha, expected_sha256):
        raise SwapEvidenceError(
            SwapErrorCode.ARTIFACT_TAMPERED,
            f"{label} SHA-256 changed before swap time",
            details={"label": label, "expected": expected_sha256, "actual": actual_sha},
        )


def _verify_manual_override(
    *,
    api_model_id: str,
    active_sha256: str,
    candidate_sha256: str,
    adapter_sha256: str | None,
    policy: SwapPolicy | None,
    manual_override: ManualOverrideAuthorization | None,
    candidate_artifact_path: str | Path | None,
    adapter_artifact_path: str | Path | None,
) -> SwapVerificationResult:
    if policy is not None and not policy.allow_manual_override:
        raise SwapEvidenceError(
            SwapErrorCode.OVERRIDE_FORBIDDEN,
            "Manual override is forbidden by active swap policy",
            details={"policy_id": policy.policy_id},
        )
    if manual_override is None:
        raise SwapEvidenceError(
            SwapErrorCode.OVERRIDE_INVALID,
            "Manual override requires an explicit ManualOverrideAuthorization record",
        )
    if manual_override.confirmed is not True:
        raise SwapEvidenceError(
            SwapErrorCode.CONFIRMATION_REQUIRED,
            "Manual override requires explicit confirmation",
        )
    if manual_override.actor_kind.strip().lower() != "human":
        raise SwapEvidenceError(
            SwapErrorCode.OVERRIDE_INVALID,
            "Manual override is restricted to human operators",
            details={"actor_kind": manual_override.actor_kind},
        )
    if manual_override.role not in DEFAULT_ALLOWED_OVERRIDE_ROLES:
        raise SwapEvidenceError(
            SwapErrorCode.PERMISSION_DENIED,
            f"Role {manual_override.role!r} is not authorized for manual override",
            details={"role": manual_override.role},
        )
    if REQUIRED_OVERRIDE_PERMISSION not in manual_override.permissions:
        raise SwapEvidenceError(
            SwapErrorCode.PERMISSION_DENIED,
            f"Missing required permission {REQUIRED_OVERRIDE_PERMISSION!r} for manual override",
        )
    if not _sha_equal(manual_override.target_sha256, candidate_sha256):
        raise SwapEvidenceError(
            SwapErrorCode.IDENTITY_MISMATCH,
            "Manual override target_sha256 does not match candidate_sha256",
        )
    if manual_override.api_model_id is not None and manual_override.api_model_id != api_model_id:
        raise SwapEvidenceError(
            SwapErrorCode.IDENTITY_MISMATCH,
            "Manual override api_model_id does not match serving alias",
        )
    if candidate_artifact_path is not None:
        _verify_file_digest_at_swap(candidate_artifact_path, candidate_sha256, "candidate")
    if adapter_artifact_path is not None:
        if adapter_sha256 is None:
            raise SwapEvidenceError(
                SwapErrorCode.IDENTITY_MISMATCH,
                "adapter_sha256 is required when adapter_artifact_path is supplied",
            )
        _verify_file_digest_at_swap(adapter_artifact_path, adapter_sha256, "adapter")

    return SwapVerificationResult(
        verdict=SwapVerificationVerdict.MANUAL_OVERRIDE_AUTHORIZED,
        swap_mode=SwapMode.MANUAL_OVERRIDE,
        api_model_id=api_model_id,
        baseline_sha256=active_sha256,
        candidate_sha256=candidate_sha256,
        adapter_sha256=adapter_sha256,
        caller_id=manual_override.authorized_by,
        caller_role=manual_override.role,
        evidence_bypassed=True,
        override_reason=manual_override.reason,
        override_ticket_or_ref=manual_override.ticket_or_ref,
    )


def _check_authorization(
    *,
    authorization: SwapAuthorization | None,
    policy: SwapPolicy,
    api_model_id: str,
    candidate_sha256: str,
    adapter_sha256: str | None,
) -> SwapAuthorization:
    if authorization is None:
        raise SwapEvidenceError(
            SwapErrorCode.PERMISSION_DENIED,
            "Policy-gated swap requires explicit SwapAuthorization",
        )
    if authorization.approved is not True:
        raise SwapEvidenceError(
            SwapErrorCode.PERMISSION_DENIED,
            "Swap authorization has not been approved",
            details={"caller_id": authorization.caller_id},
        )
    if authorization.role not in policy.allowed_roles:
        raise SwapEvidenceError(
            SwapErrorCode.PERMISSION_DENIED,
            f"Caller role {authorization.role!r} is not allowed by swap policy",
            details={"role": authorization.role, "policy_id": policy.policy_id},
        )
    missing_perms = sorted(policy.required_permissions - authorization.permissions)
    if missing_perms:
        raise SwapEvidenceError(
            SwapErrorCode.PERMISSION_DENIED,
            f"Caller lacks required swap permissions: {missing_perms}",
            details={"missing_permissions": missing_perms},
        )
    if not _sha_equal(authorization.target_sha256, candidate_sha256):
        raise SwapEvidenceError(
            SwapErrorCode.IDENTITY_MISMATCH,
            "Authorization target_sha256 does not match candidate_sha256",
        )
    if authorization.api_model_id is not None and authorization.api_model_id != api_model_id:
        raise SwapEvidenceError(
            SwapErrorCode.IDENTITY_MISMATCH,
            "Authorization api_model_id does not match serving alias",
        )
    if (policy.policy_digest is not None or authorization.policy_digest is not None) and (
        policy.policy_digest is None
        or authorization.policy_digest is None
        or not _sha_equal(authorization.policy_digest, policy.policy_digest)
    ):
        raise SwapEvidenceError(
            SwapErrorCode.POLICY_MISMATCH,
            "Authorization policy_digest does not match active swap policy",
            details={
                "expected": policy.policy_digest,
                "actual": authorization.policy_digest,
            },
        )
    if authorization.adapter_sha256 is not None and (
        adapter_sha256 is None or not _sha_equal(authorization.adapter_sha256, adapter_sha256)
    ):
        raise SwapEvidenceError(
            SwapErrorCode.IDENTITY_MISMATCH,
            "Authorization adapter_sha256 does not match candidate adapter_sha256",
        )
    return authorization


def _check_comparison_provenance(
    *,
    comparison: Mapping[str, Any] | None,
    policy: SwapPolicy,
) -> None:
    if comparison is None:
        return
    if comparison.get("verification_tier") == "REPORT_ONLY_UNVERIFIED":
        raise SwapEvidenceError(
            SwapErrorCode.MANUAL_SCORE_REJECTED,
            "Unverified report-only evaluation cannot authorize a policy-gated swap",
        )
    cmp_policy_digest = comparison.get("policy_digest")
    if cmp_policy_digest is not None:
        if not isinstance(cmp_policy_digest, str) or _SHA256_RE.fullmatch(cmp_policy_digest) is None:
            raise SwapEvidenceError(
                SwapErrorCode.POLICY_MISMATCH, "Comparison policy_digest is invalid"
            )
        if policy.policy_digest is not None and not _sha_equal(cmp_policy_digest, policy.policy_digest):
            raise SwapEvidenceError(
                SwapErrorCode.POLICY_MISMATCH,
                "Comparison policy_digest does not match active swap policy",
            )

    provenance = comparison.get("score_provenance")
    sources: list[str] = []
    raw_source = comparison.get("score_source")
    if isinstance(raw_source, str):
        sources.append(raw_source)
    if isinstance(provenance, Mapping):
        for key in ("effective", "baseline", "candidate"):
            val = provenance.get(key)
            if isinstance(val, str):
                sources.append(val)

    for source in sources:
        if source in MANUAL_SCORE_SOURCES or source not in policy.allowed_score_sources:
            raise SwapEvidenceError(
                SwapErrorCode.MANUAL_SCORE_REJECTED,
                f"Score source {source!r} is not permitted for policy-gated swap",
                details={"score_source": source},
            )
        if policy.require_live_eval and source in MANUAL_SCORE_SOURCES:
            raise SwapEvidenceError(
                SwapErrorCode.MANUAL_SCORE_REJECTED,
                "Manual or self-reported score rejected for policy-gated swap",
                details={"score_source": source},
            )

    if policy.require_live_eval:
        if isinstance(provenance, Mapping) and provenance.get("verified_live") is not True:
            raise SwapEvidenceError(
                SwapErrorCode.MANUAL_SCORE_REJECTED,
                "Live model evaluation provenance required for policy-gated swap",
            )
        if not sources:
            raise SwapEvidenceError(
                SwapErrorCode.MANUAL_SCORE_REJECTED,
                "Comparison lacks verified score provenance for policy-gated swap",
            )


def _check_verification_scope(
    *,
    verification_scope: Mapping[str, Any] | None,
    policy: SwapPolicy,
    active_sha256: str,
    candidate_sha256: str,
    candidate_model_id: str | None,
    adapter_sha256: str | None,
    artifact_paths: Mapping[str, str | Path] | None,
    artifact_hashes: Mapping[str, str] | None,
    evidence_paths: Mapping[str, str | Path] | None,
    evidence_hashes: Mapping[str, str] | None,
    baseline_artifact_path: str | Path | None,
    candidate_artifact_path: str | Path | None,
    adapter_artifact_path: str | Path | None,
) -> tuple[dict[str, Any] | None, int, int]:
    if verification_scope is None:
        if policy.require_verification_scope:
            raise SwapEvidenceError(
                SwapErrorCode.EVIDENCE_MISSING,
                "Policy-gated swap requires a valid DF-126 verification_scope record",
            )
        return None, 0, 0

    if not isinstance(verification_scope, Mapping):
        raise SwapEvidenceError(
            SwapErrorCode.SCOPE_INVALID,
            "verification_scope must be a mapping",
        )
    if verification_scope.get("legacy_format") is True:
        raise SwapEvidenceError(
            SwapErrorCode.SCOPE_LEGACY_REJECTED,
            "Legacy pre-DF-126 verification scope rejected for policy-gated swap",
        )

    try:
        validated = validate_verification_scope(verification_scope, verify_digest=True)
    except VerificationScopeError as exc:
        if exc.code == "legacy_format":
            code = SwapErrorCode.SCOPE_LEGACY_REJECTED
        elif exc.code == "digest_mismatch":
            code = SwapErrorCode.EVIDENCE_TAMPERED
        elif exc.code == "evidence_missing":
            code = SwapErrorCode.EVIDENCE_MISSING
        else:
            code = SwapErrorCode.SCOPE_INVALID
        raise SwapEvidenceError(code, str(exc), details={"df126_code": exc.code}) from exc

    if validated["verdict"] != "PASS":
        raise SwapEvidenceError(
            SwapErrorCode.SCOPE_VERDICT_REJECTED,
            f"Verification scope verdict {validated['verdict']!r} cannot authorize swap",
            details={"verdict": validated["verdict"]},
        )
    if not validated["evidence_refs"]:
        raise SwapEvidenceError(
            SwapErrorCode.EVIDENCE_MISSING,
            "Verification scope lacks evidence references",
        )

    method = validated["method"]
    if method in policy.forbidden_methods:
        code = (
            SwapErrorCode.MANUAL_SCORE_REJECTED
            if method == "manual_review"
            else SwapErrorCode.SCOPE_METHOD_REJECTED
        )
        raise SwapEvidenceError(
            code,
            f"Verification method {method!r} is forbidden for policy-gated swap",
            details={"method": method},
        )
    if policy.allowed_methods is not None and method not in policy.allowed_methods:
        raise SwapEvidenceError(
            SwapErrorCode.SCOPE_METHOD_REJECTED,
            f"Verification method {method!r} is not allowed by swap policy",
            details={"method": method},
        )

    if validated["sample_count"] < policy.min_samples:
        raise SwapEvidenceError(
            SwapErrorCode.SCOPE_INSUFFICIENT_SAMPLES,
            f"Verification scope sample_count {validated['sample_count']} is below required minimum {policy.min_samples}",
            details={"sample_count": validated["sample_count"], "min_samples": policy.min_samples},
        )
    if policy.require_holdout_isolated and not validated["holdout_isolated"]:
        raise SwapEvidenceError(
            SwapErrorCode.SCOPE_HOLDOUT_NOT_ISOLATED,
            "Policy requires isolated holdout evaluation for swap promotion",
        )

    versions = validated["versions"]
    if not _sha_equal(versions["model_sha256"], candidate_sha256):
        raise SwapEvidenceError(
            SwapErrorCode.IDENTITY_MISMATCH,
            "Verification scope model_sha256 does not match candidate_sha256",
            details={"scope_model_sha256": versions["model_sha256"], "candidate_sha256": candidate_sha256},
        )
    if candidate_model_id is not None and versions["model_id"] != candidate_model_id:
        raise SwapEvidenceError(
            SwapErrorCode.IDENTITY_MISMATCH,
            "Verification scope model_id does not match candidate_model_id",
            details={"scope_model_id": versions["model_id"], "candidate_model_id": candidate_model_id},
        )

    scope_adapter_sha = versions.get("adapter_sha256")
    adapter_inputs = [inp for inp in validated["inputs"] if inp["role"] in _ADAPTER_ROLES]
    if (scope_adapter_sha is not None or adapter_inputs) and adapter_sha256 is None:
        raise SwapEvidenceError(
            SwapErrorCode.IDENTITY_MISMATCH,
            "Verification scope binds an adapter; caller must supply matching adapter_sha256",
        )
    if adapter_sha256 is not None:
        bound_adapter = False
        if scope_adapter_sha is not None:
            if not _sha_equal(scope_adapter_sha, adapter_sha256):
                raise SwapEvidenceError(
                    SwapErrorCode.IDENTITY_MISMATCH,
                    "Verification scope adapter_sha256 does not match candidate adapter_sha256",
                )
            bound_adapter = True
        for inp in adapter_inputs:
            if not _sha_equal(inp["sha256"], adapter_sha256):
                raise SwapEvidenceError(
                    SwapErrorCode.IDENTITY_MISMATCH,
                    "Verification scope adapter input SHA-256 does not match candidate adapter_sha256",
                )
            bound_adapter = True
        if not bound_adapter:
            raise SwapEvidenceError(
                SwapErrorCode.IDENTITY_MISMATCH,
                "Verification scope does not bind the supplied adapter_sha256",
            )

    for inp in validated["inputs"]:
        role = inp["role"]
        if role in _BASELINE_ROLES and not _sha_equal(inp["sha256"], active_sha256):
            raise SwapEvidenceError(
                SwapErrorCode.IDENTITY_MISMATCH,
                "Verification scope baseline input SHA-256 does not match active serving model",
            )
        if role in _CANDIDATE_ROLES and not _sha_equal(inp["sha256"], candidate_sha256):
            raise SwapEvidenceError(
                SwapErrorCode.IDENTITY_MISMATCH,
                "Verification scope candidate input SHA-256 does not match candidate_sha256",
            )

    merged_artifact_paths: dict[str, str | Path] = dict(artifact_paths or {})
    for inp in validated["inputs"]:
        role = inp["role"]
        if role in _BASELINE_ROLES and baseline_artifact_path is not None:
            merged_artifact_paths.setdefault(inp["path_or_id"], baseline_artifact_path)
            merged_artifact_paths.setdefault(role, baseline_artifact_path)
        elif role in _CANDIDATE_ROLES and candidate_artifact_path is not None:
            merged_artifact_paths.setdefault(inp["path_or_id"], candidate_artifact_path)
            merged_artifact_paths.setdefault(role, candidate_artifact_path)
        elif role in _ADAPTER_ROLES and adapter_artifact_path is not None:
            merged_artifact_paths.setdefault(inp["path_or_id"], adapter_artifact_path)
            merged_artifact_paths.setdefault(role, adapter_artifact_path)

    effective_artifact_paths = merged_artifact_paths or None
    effective_artifact_hashes = dict(artifact_hashes) if artifact_hashes is not None else None
    effective_evidence_paths = dict(evidence_paths) if evidence_paths is not None else None
    effective_evidence_hashes = dict(evidence_hashes) if evidence_hashes is not None else None

    check = verify_scope_against_artifacts(
        validated,
        artifact_hashes=effective_artifact_hashes,
        artifact_paths=effective_artifact_paths,
        evidence_hashes=effective_evidence_hashes,
        evidence_paths=effective_evidence_paths,
        strict=True,
    )
    if not check["ok"]:
        ev_targets = {
            target
            for ev in validated["evidence_refs"]
            for target in (ev["id"], ev.get("path"))
            if target is not None
        }
        reason = check["reason"]
        if reason == "artifact_missing":
            code = SwapErrorCode.ARTIFACT_MISSING
        elif reason == "evidence_missing":
            code = SwapErrorCode.EVIDENCE_MISSING
        elif reason == "digest_mismatch":
            code = SwapErrorCode.EVIDENCE_TAMPERED
        elif reason == "legacy_format":
            code = SwapErrorCode.SCOPE_LEGACY_REJECTED
        elif reason == "artifact_modified":
            issues = check.get("issues") or []
            if any(issue.get("target") in ev_targets for issue in issues):
                code = SwapErrorCode.EVIDENCE_TAMPERED
            else:
                code = SwapErrorCode.ARTIFACT_TAMPERED
        else:
            code = SwapErrorCode.SCOPE_INVALID
        raise SwapEvidenceError(
            code,
            f"Swap-time verification scope check failed: {reason}",
            details={"df126_reason": reason, "issues": check.get("issues", [])},
        )

    return validated, int(check["checked_inputs"]), int(check["checked_evidence"])


def verify_swap_evidence_binding(
    *,
    api_model_id: str,
    active_sha256: str,
    candidate_sha256: str,
    swap_mode: SwapMode,
    candidate_model_id: str | None = None,
    adapter_sha256: str | None = None,
    release_artifact_sha256: str | None = None,
    policy: SwapPolicy | None = None,
    authorization: SwapAuthorization | None = None,
    manual_override: ManualOverrideAuthorization | None = None,
    comparison: Mapping[str, Any] | None = None,
    verification_scope: Mapping[str, Any] | None = None,
    artifact_paths: Mapping[str, str | Path] | None = None,
    artifact_hashes: Mapping[str, str] | None = None,
    evidence_paths: Mapping[str, str | Path] | None = None,
    evidence_hashes: Mapping[str, str] | None = None,
    baseline_artifact_path: str | Path | None = None,
    candidate_artifact_path: str | Path | None = None,
    adapter_artifact_path: str | Path | None = None,
) -> SwapVerificationResult:
    """Enforce fail-closed DF-127 binding at swap time for the selected mode."""
    base_sha = _require_sha256(active_sha256, "active_sha256")
    cand_sha = _require_sha256(candidate_sha256, "candidate_sha256")
    norm_adapter_sha = (
        _require_sha256(adapter_sha256, "adapter_sha256") if adapter_sha256 is not None else None
    )

    if release_artifact_sha256 is not None:
        rel_sha = _require_sha256(
            release_artifact_sha256,
            "release_artifact_sha256",
            code=SwapErrorCode.IDENTITY_MISMATCH,
        )
        if not _sha_equal(rel_sha, cand_sha):
            raise SwapEvidenceError(
                SwapErrorCode.IDENTITY_MISMATCH,
                "Release artifact SHA-256 mismatch",
            )

    if swap_mode == SwapMode.MANUAL_OVERRIDE:
        return _verify_manual_override(
            api_model_id=api_model_id,
            active_sha256=base_sha,
            candidate_sha256=cand_sha,
            adapter_sha256=norm_adapter_sha,
            policy=policy,
            manual_override=manual_override,
            candidate_artifact_path=candidate_artifact_path,
            adapter_artifact_path=adapter_artifact_path,
        )

    if swap_mode == SwapMode.LEGACY:
        return SwapVerificationResult(
            verdict=SwapVerificationVerdict.VERIFIED,
            swap_mode=SwapMode.LEGACY,
            api_model_id=api_model_id,
            baseline_sha256=base_sha,
            candidate_sha256=cand_sha,
            adapter_sha256=norm_adapter_sha,
        )

    # POLICY_GATED (strict fail-closed)
    if manual_override is not None:
        raise SwapEvidenceError(
            SwapErrorCode.OVERRIDE_FORBIDDEN,
            "Manual override cannot be used in policy_gated swap mode",
        )
    active_policy = policy if policy is not None else SwapPolicy()
    auth = _check_authorization(
        authorization=authorization,
        policy=active_policy,
        api_model_id=api_model_id,
        candidate_sha256=cand_sha,
        adapter_sha256=norm_adapter_sha,
    )

    if baseline_artifact_path is not None:
        _verify_file_digest_at_swap(baseline_artifact_path, base_sha, "baseline")
    if candidate_artifact_path is not None:
        _verify_file_digest_at_swap(candidate_artifact_path, cand_sha, "candidate")
    if adapter_artifact_path is not None:
        if norm_adapter_sha is None:
            raise SwapEvidenceError(
                SwapErrorCode.IDENTITY_MISMATCH,
                "adapter_sha256 is required when adapter_artifact_path is supplied",
            )
        _verify_file_digest_at_swap(adapter_artifact_path, norm_adapter_sha, "adapter")

    _check_comparison_provenance(comparison=comparison, policy=active_policy)
    validated_scope, checked_inputs, checked_evidence = _check_verification_scope(
        verification_scope=verification_scope,
        policy=active_policy,
        active_sha256=base_sha,
        candidate_sha256=cand_sha,
        candidate_model_id=candidate_model_id,
        adapter_sha256=norm_adapter_sha,
        artifact_paths=artifact_paths,
        artifact_hashes=artifact_hashes,
        evidence_paths=evidence_paths,
        evidence_hashes=evidence_hashes,
        baseline_artifact_path=baseline_artifact_path,
        candidate_artifact_path=candidate_artifact_path,
        adapter_artifact_path=adapter_artifact_path,
    )

    return SwapVerificationResult(
        verdict=SwapVerificationVerdict.VERIFIED,
        swap_mode=SwapMode.POLICY_GATED,
        api_model_id=api_model_id,
        baseline_sha256=base_sha,
        candidate_sha256=cand_sha,
        adapter_sha256=norm_adapter_sha,
        policy_id=active_policy.policy_id,
        policy_digest=active_policy.policy_digest,
        caller_id=auth.caller_id,
        caller_role=auth.role,
        scope_content_sha256=validated_scope["content_sha256"] if validated_scope else None,
        scope_method=validated_scope["method"] if validated_scope else None,
        scope_sample_count=validated_scope["sample_count"] if validated_scope else None,
        checked_inputs=checked_inputs,
        checked_evidence=checked_evidence,
        evidence_bypassed=False,
    )


def compute_swap_state_digest(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 integrity digest for persisted swap state."""
    core = {key: payload[key] for key in _STATE_CORE_FIELDS}
    return hashlib.sha256(_canonical_json(core).encode("utf-8")).hexdigest()


def _guard_state_path(path: Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    probe = target if target.exists() else target.parent
    try:
        reject_link_ancestors(probe)
    except (OSError, ValueError) as exc:
        raise SwapEvidenceError(
            SwapErrorCode.STATE_CORRUPTED,
            f"Unsafe model swap state path: {exc}",
            details={"path": str(target)},
        ) from exc
    return target


def persist_swap_state(path: str | Path, state: Mapping[str, Any]) -> str:
    """Atomically write tamper-evident swap controller state and return its digest."""
    target = _guard_state_path(Path(path))
    record = {key: state[key] for key in _STATE_CORE_FIELDS}
    digest = compute_swap_state_digest(record)
    record["state_sha256"] = digest
    atomic_write_json(target, record)
    return digest


def load_swap_state(path: str | Path) -> dict[str, Any]:
    """Load and integrity-verify persisted swap controller state fail-closed."""
    target = Path(path)
    if not target.is_file():
        raise SwapEvidenceError(
            SwapErrorCode.STATE_CORRUPTED,
            f"Swap state file not found: {target}",
            details={"path": str(target)},
        )
    try:
        reject_link_ancestors(target)
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SwapEvidenceError(
            SwapErrorCode.STATE_CORRUPTED,
            f"Failed to read swap state file: {exc}",
            details={"path": str(target)},
        ) from exc
    if not isinstance(raw, dict):
        raise SwapEvidenceError(SwapErrorCode.STATE_CORRUPTED, "Swap state must be a JSON object")
    if raw.get("schema_version") != SWAP_STATE_SCHEMA:
        raise SwapEvidenceError(
            SwapErrorCode.STATE_CORRUPTED,
            f"Unsupported swap state schema_version: {raw.get('schema_version')!r}",
        )
    missing = [key for key in (*_STATE_CORE_FIELDS, "state_sha256") if key not in raw]
    if missing:
        raise SwapEvidenceError(
            SwapErrorCode.STATE_CORRUPTED,
            f"Swap state missing required keys: {missing}",
        )
    expected_digest = raw["state_sha256"]
    if not isinstance(expected_digest, str) or _SHA256_RE.fullmatch(expected_digest) is None:
        raise SwapEvidenceError(
            SwapErrorCode.STATE_CORRUPTED, "Swap state digest is missing or malformed"
        )
    actual_digest = compute_swap_state_digest(raw)
    if not _sha_equal(expected_digest, actual_digest):
        raise SwapEvidenceError(
            SwapErrorCode.STATE_CORRUPTED,
            "Swap state integrity digest mismatch (state file was tampered)",
        )
    _require_sha256(raw["active_sha256"], "state.active_sha256", code=SwapErrorCode.STATE_CORRUPTED)
    if raw["previous_sha256"] is not None:
        _require_sha256(raw["previous_sha256"], "state.previous_sha256", code=SwapErrorCode.STATE_CORRUPTED)
    if raw["active_adapter_sha256"] is not None:
        _require_sha256(
            raw["active_adapter_sha256"], "state.active_adapter_sha256", code=SwapErrorCode.STATE_CORRUPTED
        )
    if raw["previous_adapter_sha256"] is not None:
        _require_sha256(
            raw["previous_adapter_sha256"],
            "state.previous_adapter_sha256",
            code=SwapErrorCode.STATE_CORRUPTED,
        )
    if not isinstance(raw["history"], list) or not isinstance(raw["audit_log"], list):
        raise SwapEvidenceError(
            SwapErrorCode.STATE_CORRUPTED, "Swap state history and audit_log must be lists"
        )
    return raw


__all__ = [
    "DEFAULT_ALLOWED_OVERRIDE_ROLES",
    "DEFAULT_ALLOWED_POLICY_ROLES",
    "DEFAULT_ALLOWED_SCORE_SOURCES",
    "DEFAULT_FORBIDDEN_METHODS",
    "DEFAULT_REQUIRED_PERMISSIONS",
    "MANUAL_SCORE_SOURCES",
    "REQUIRED_OVERRIDE_PERMISSION",
    "SWAP_STATE_SCHEMA",
    "ManualOverrideAuthorization",
    "SwapAuthorization",
    "SwapErrorCode",
    "SwapEvidenceError",
    "SwapMode",
    "SwapPolicy",
    "SwapVerificationResult",
    "SwapVerificationVerdict",
    "compute_swap_state_digest",
    "load_swap_state",
    "normalize_swap_mode",
    "persist_swap_state",
    "verify_swap_evidence_binding",
]
