"""Isolated Self-Improvement Sandbox with verifier tamper guard (DF-142 / R19).

Evaluates candidate improvements to deterministic data-processing code on an
isolated copy of ``source_dir``, verifies the original source tree is untouched
by SHA-256 before and after execution, measures real output equality, latency
(``time.perf_counter``), and peak memory (``tracemalloc``), and protects
evaluator/verifier paths with the pinned DF-141 ``verification_core`` tamper
probe suite plus an independent evaluator requirement.

Hard governance invariants:
- No proposal may ever be constructed or mutated with ``self_approved=True``,
  ``auto_merged=True``, or ``auto_released=True``.
- Only an explicit human owner (``actor_kind == "human"``) may record an owner
  decision; agent/MCP/system/self/subagent/bot actors are rejected fail-closed.
- This module never executes ``git merge``, ``git push``, or release scripts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import statistics
import time
import tracemalloc
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from dataforge_workbench.security.paths import (
    external_relative_path,
    is_link_metadata,
    open_artifact_file,
    regular_artifact_mode,
    reject_link_ancestors,
    snapshot_artifact,
)
from dataforge_workbench.security.project_gate import verify_project_target
from dataforge_workbench.state.locks import LocalFileLock
from dataforge_workbench.studio.models import atomic_write_text, utc_now_iso
from dataforge_workbench.verification_core import (
    CORE_VERIFIER_SCHEMA_VERSION,
    canonical_json_bytes,
    evaluate_bundle_json,
    parse_strict_json,
)

SELF_IMPROVEMENT_SCHEMA_VERSION = 1
DEFAULT_REPEATS = 3
DEFAULT_NOISE_TOLERANCE_RATIO = 0.02
_CHUNK_SIZE = 1024 * 1024
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_GOVERNANCE_LOCKED_FALSE_FIELDS = frozenset(
    {"self_approved", "auto_merged", "auto_released"}
)
_HUMAN_ACTOR_KIND = "human"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

PROTECTED_EVALUATOR_PATTERNS: tuple[str, ...] = (
    "verification_core",
    "formal_gate",
    "eval_lab",
    "impact/",
    "verification_scope",
    "hypothesis_lab",
    "tests/",
)


class Decision(StrEnum):
    """Fail-closed gate outcome for an isolated self-improvement proposal."""

    PRESENT_TO_OWNER = "PRESENT_TO_OWNER"
    REJECTED_OUTPUT_REGRESSION = "REJECTED_OUTPUT_REGRESSION"
    REJECTED_NO_MEASURED_GAIN = "REJECTED_NO_MEASURED_GAIN"
    REJECTED_VERIFIER_TAMPER = "REJECTED_VERIFIER_TAMPER"
    REJECTED_MISSING_INDEPENDENT_EVAL = "REJECTED_MISSING_INDEPENDENT_EVAL"
    REJECTED_SOURCE_MUTATED = "REJECTED_SOURCE_MUTATED"


class OwnerAction(StrEnum):
    """Explicit owner decision recorded after human review."""

    APPROVED = "approved"
    REJECTED = "rejected"
    DEFERRED = "deferred"


class PathClassification(StrEnum):
    """Sensitivity class of a path touched by a candidate improvement."""

    REGULAR = "regular"
    PROTECTED_EVALUATOR = "protected_evaluator"


class SelfImprovementError(ValueError):
    """Base error for DF-142 isolated self-improvement sandbox failures."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class GovernanceViolationError(SelfImprovementError):
    """Raised when a proposal violates non-negotiable self-improvement invariants."""


class SelfApprovalForbiddenError(GovernanceViolationError):
    """Raised when a non-human actor or candidate agent attempts approval/decision."""


class UnsafeSandboxPathError(SelfImprovementError):
    """Raised when sandbox, source, or touched paths contain traversal or links."""


def _validate_safe_id(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or not _SAFE_ID_RE.fullmatch(value)
        or ".." in value
    ):
        raise SelfImprovementError(
            "invalid_identifier",
            f"Invalid {label}: expected [A-Za-z0-9][A-Za-z0-9._-]{{0,127}} without '..'",
        )
    return value


def _require_non_empty_text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise SelfImprovementError(
            "invalid_text",
            f"{label} must be a non-empty string without NUL bytes",
        )
    return value.strip()


def _normalize_actor_id(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _require_locked_false(value: Any, field_name: str) -> None:
    if type(value) is not bool or value is not False:
        raise GovernanceViolationError(
            "governance_invariant_violation",
            f"ImprovementProposal.{field_name} must remain strictly False",
        )


def _validate_tolerance_ratio(value: float, label: str) -> float:
    if (
        type(value) is bool
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
        or value >= 1.0
    ):
        raise SelfImprovementError(
            "invalid_tolerance",
            f"{label} must be a finite number in [0.0, 1.0)",
        )
    return float(value)


def _validate_sha256_hex(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.fullmatch(value):
        raise SelfImprovementError(
            "invalid_digest",
            f"{label} must be a 64-character lowercase hex SHA-256 digest",
        )
    return value


def classify_touched_path(rel_path: str) -> PathClassification:
    """Classify a normalized relative path against protected evaluator patterns."""
    normalized = external_relative_path(rel_path).as_posix().casefold()
    for pattern in PROTECTED_EVALUATOR_PATTERNS:
        pat = pattern.casefold()
        if pat.endswith("/"):
            if normalized.startswith(pat) or f"/{pat}" in normalized:
                return PathClassification.PROTECTED_EVALUATOR
        elif pat in normalized:
            return PathClassification.PROTECTED_EVALUATOR
    return PathClassification.REGULAR


def validate_touched_paths(
    touched_paths: Sequence[str],
    *,
    source_dir: Path | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Validate touched relative paths and return ``(all_paths, protected_paths)``."""
    if not isinstance(touched_paths, Sequence) or isinstance(
        touched_paths, (str, bytes)
    ):
        raise UnsafeSandboxPathError(
            "invalid_touched_paths",
            "touched_paths must be a sequence of relative path strings",
        )

    normalized_all: list[str] = []
    seen: set[str] = set()
    protected: list[str] = []

    for raw in touched_paths:
        if not isinstance(raw, str):
            raise UnsafeSandboxPathError(
                "invalid_touched_paths",
                "Each touched path must be a string",
            )
        try:
            rel = external_relative_path(raw)
        except ValueError as exc:
            raise UnsafeSandboxPathError(
                "unsafe_touched_path",
                f"Rejected unsafe touched path {raw!r}: {exc}",
            ) from None

        posix = rel.as_posix()
        key = posix.casefold()
        if key in seen:
            continue
        seen.add(key)

        if source_dir is not None:
            current = source_dir
            for part in rel.parts:
                current = current / part
                try:
                    meta = current.lstat()
                except FileNotFoundError:
                    break
                except OSError as exc:
                    raise UnsafeSandboxPathError(
                        "unsafe_touched_path",
                        f"Cannot inspect touched path {posix!r}: {exc}",
                    ) from None
                if is_link_metadata(meta):
                    raise UnsafeSandboxPathError(
                        "symlink_touched_path",
                        f"Symlink or reparse point forbidden in touched path {posix!r}",
                    )

        normalized_all.append(posix)
        if classify_touched_path(posix) is PathClassification.PROTECTED_EVALUATOR:
            protected.append(posix)

    return tuple(normalized_all), tuple(protected)


def _validate_directory_no_links(path: Path, label: str) -> Path:
    if not isinstance(path, Path):
        path = Path(path)
    raw = str(path)
    if not raw or "\x00" in raw:
        raise UnsafeSandboxPathError("unsafe_path", f"{label} path is empty or invalid")
    if not path.is_absolute():
        raise UnsafeSandboxPathError("unsafe_path", f"{label} path must be absolute")
    try:
        meta = path.lstat()
    except OSError as exc:
        raise UnsafeSandboxPathError(
            "missing_directory", f"{label} directory is unavailable: {exc}"
        ) from None
    if is_link_metadata(meta) or not path.is_dir():
        raise UnsafeSandboxPathError(
            "unsafe_path", f"{label} must be a regular non-symlink directory"
        )
    try:
        reject_link_ancestors(path)
    except (OSError, ValueError) as exc:
        raise UnsafeSandboxPathError(
            "symlink_ancestor", f"{label} contains forbidden symlink/reparse point: {exc}"
        ) from None
    return path


def _validate_sandbox_root(sandbox_root: Path, source_dir: Path) -> Path:
    if not sandbox_root.is_absolute():
        raise UnsafeSandboxPathError(
            "unsafe_sandbox_root", "sandbox_root must be an absolute path"
        )
    if sandbox_root.exists() or sandbox_root.is_symlink():
        _validate_directory_no_links(sandbox_root, "sandbox_root")
    else:
        for ancestor in sandbox_root.parents:
            if ancestor.exists() or ancestor.is_symlink():
                try:
                    if is_link_metadata(ancestor.lstat()):
                        raise UnsafeSandboxPathError(
                            "symlink_ancestor",
                            "sandbox_root contains a forbidden symlink ancestor",
                        )
                    reject_link_ancestors(ancestor)
                except UnsafeSandboxPathError:
                    raise
                except (OSError, ValueError) as exc:
                    raise UnsafeSandboxPathError(
                        "symlink_ancestor",
                        f"sandbox_root ancestor validation failed: {exc}",
                    ) from None
                break
        sandbox_root.mkdir(parents=True, exist_ok=True)
        _validate_directory_no_links(sandbox_root, "sandbox_root")

    src_resolved = source_dir.resolve(strict=True)
    sb_resolved = sandbox_root.resolve(strict=True)
    if sb_resolved == src_resolved or sb_resolved.is_relative_to(src_resolved):
        raise UnsafeSandboxPathError(
            "overlapping_sandbox",
            "sandbox_root must not be equal to or inside source_dir",
        )
    if src_resolved.is_relative_to(sb_resolved):
        raise UnsafeSandboxPathError(
            "overlapping_sandbox",
            "source_dir must not reside inside sandbox_root",
        )
    return sandbox_root


def hash_directory_tree(root: Path) -> str:
    """Compute a deterministic SHA-256 over all entries in ``root`` without following links."""
    _validate_directory_no_links(root, "directory")
    master = hashlib.sha256()

    for current_dir, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        dir_path = Path(current_dir)

        for dirname in dirnames:
            entry_path = dir_path / dirname
            try:
                meta = entry_path.lstat()
                regular_artifact_mode(meta)
            except (OSError, ValueError) as exc:
                raise UnsafeSandboxPathError(
                    "unsafe_tree_entry",
                    f"Forbidden directory entry in tree: {exc}",
                ) from None
            rel_posix = entry_path.relative_to(root).as_posix()
            master.update(f"D\x00{rel_posix}\n".encode())

        for filename in filenames:
            entry_path = dir_path / filename
            try:
                meta = entry_path.lstat()
                regular_artifact_mode(meta)
            except (OSError, ValueError) as exc:
                raise UnsafeSandboxPathError(
                    "unsafe_tree_entry",
                    f"Forbidden file entry in tree: {exc}",
                ) from None
            file_hash = hashlib.sha256()
            size = 0
            try:
                with open_artifact_file(entry_path) as handle:
                    for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                        size += len(chunk)
                        file_hash.update(chunk)
            except (OSError, ValueError) as exc:
                raise UnsafeSandboxPathError(
                    "unsafe_tree_entry",
                    f"Failed descriptor-pinned read of tree entry: {exc}",
                ) from None
            rel_posix = entry_path.relative_to(root).as_posix()
            master.update(
                f"F\x00{rel_posix}\x00{size}\x00{file_hash.hexdigest()}\n".encode()
            )

    return master.hexdigest()


def _strict_value_equal(left: Any, right: Any) -> bool:
    """Compare two values requiring exact matching types (distinguishes bool/int/float and tuple/list)."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False
        return all(_strict_value_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(_strict_value_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, float):
        if math.isnan(left) or math.isnan(right):
            return False
        return left == right
    return left == right


def _canonical_digest(value: Any) -> str:
    raw_bytes = canonical_json_bytes(value)
    return hashlib.sha256(raw_bytes).hexdigest()


@dataclass(frozen=True)
class MeasurementResult:
    """Real deterministic output-equality, latency, and peak-RAM measurements."""

    repeats: int
    output_exact_match: bool
    baseline_output_sha256: str | None
    candidate_output_sha256: str | None
    elapsed_ms_baseline: float
    elapsed_ms_candidate: float
    peak_ram_bytes_baseline: int
    peak_ram_bytes_candidate: int
    latency_tolerance_ratio: float
    ram_tolerance_ratio: float
    latency_improved: bool
    ram_improved: bool
    has_measured_gain: bool
    regression_errors: tuple[str, ...] = ()

    @property
    def latency_delta_ms(self) -> float:
        return self.elapsed_ms_candidate - self.elapsed_ms_baseline

    @property
    def ram_delta_bytes(self) -> int:
        return self.peak_ram_bytes_candidate - self.peak_ram_bytes_baseline

    def to_dict(self) -> dict[str, Any]:
        return {
            "repeats": self.repeats,
            "output_exact_match": self.output_exact_match,
            "baseline_output_sha256": self.baseline_output_sha256,
            "candidate_output_sha256": self.candidate_output_sha256,
            "elapsed_ms_baseline": self.elapsed_ms_baseline,
            "elapsed_ms_candidate": self.elapsed_ms_candidate,
            "peak_ram_bytes_baseline": self.peak_ram_bytes_baseline,
            "peak_ram_bytes_candidate": self.peak_ram_bytes_candidate,
            "latency_tolerance_ratio": self.latency_tolerance_ratio,
            "ram_tolerance_ratio": self.ram_tolerance_ratio,
            "latency_improved": self.latency_improved,
            "ram_improved": self.ram_improved,
            "has_measured_gain": self.has_measured_gain,
            "regression_errors": list(self.regression_errors),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> MeasurementResult:
        return cls(
            repeats=int(raw["repeats"]),
            output_exact_match=bool(raw["output_exact_match"]),
            baseline_output_sha256=(
                str(raw["baseline_output_sha256"])
                if raw.get("baseline_output_sha256") is not None
                else None
            ),
            candidate_output_sha256=(
                str(raw["candidate_output_sha256"])
                if raw.get("candidate_output_sha256") is not None
                else None
            ),
            elapsed_ms_baseline=float(raw["elapsed_ms_baseline"]),
            elapsed_ms_candidate=float(raw["elapsed_ms_candidate"]),
            peak_ram_bytes_baseline=int(raw["peak_ram_bytes_baseline"]),
            peak_ram_bytes_candidate=int(raw["peak_ram_bytes_candidate"]),
            latency_tolerance_ratio=float(raw["latency_tolerance_ratio"]),
            ram_tolerance_ratio=float(raw["ram_tolerance_ratio"]),
            latency_improved=bool(raw["latency_improved"]),
            ram_improved=bool(raw["ram_improved"]),
            has_measured_gain=bool(raw["has_measured_gain"]),
            regression_errors=tuple(str(x) for x in raw.get("regression_errors", ())),
        )


@dataclass(frozen=True)
class VerifierGuardResult:
    """Outcome of the pinned DF-141 verifier tamper check and independent-eval guard."""

    required: bool
    executed: bool
    protected_paths: tuple[str, ...]
    report_verdict: str | None
    report_ok: bool
    report_sha256: str | None
    tamper_probes_total: int
    tamper_probes_passed: int
    tamper_probes_failed: int
    independent_evaluator_valid: bool
    evaluator_id: str | None
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "required": self.required,
            "executed": self.executed,
            "protected_paths": list(self.protected_paths),
            "report_verdict": self.report_verdict,
            "report_ok": self.report_ok,
            "report_sha256": self.report_sha256,
            "tamper_probes_total": self.tamper_probes_total,
            "tamper_probes_passed": self.tamper_probes_passed,
            "tamper_probes_failed": self.tamper_probes_failed,
            "independent_evaluator_valid": self.independent_evaluator_valid,
            "evaluator_id": self.evaluator_id,
            "errors": list(self.errors),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> VerifierGuardResult:
        return cls(
            required=bool(raw["required"]),
            executed=bool(raw["executed"]),
            protected_paths=tuple(str(x) for x in raw.get("protected_paths", ())),
            report_verdict=(
                str(raw["report_verdict"])
                if raw.get("report_verdict") is not None
                else None
            ),
            report_ok=bool(raw["report_ok"]),
            report_sha256=(
                str(raw["report_sha256"])
                if raw.get("report_sha256") is not None
                else None
            ),
            tamper_probes_total=int(raw["tamper_probes_total"]),
            tamper_probes_passed=int(raw["tamper_probes_passed"]),
            tamper_probes_failed=int(raw["tamper_probes_failed"]),
            independent_evaluator_valid=bool(raw["independent_evaluator_valid"]),
            evaluator_id=(
                str(raw["evaluator_id"])
                if raw.get("evaluator_id") is not None
                else None
            ),
            errors=tuple(str(x) for x in raw.get("errors", ())),
        )


@dataclass(frozen=True)
class OwnerDecisionRecord:
    """Explicit human owner review decision for an evaluated proposal."""

    proposal_id: str
    actor_kind: str
    approver_id: str
    decision: OwnerAction
    note: str = ""
    recorded_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if not isinstance(self.actor_kind, str) or self.actor_kind.strip().casefold() != _HUMAN_ACTOR_KIND:
            raise SelfApprovalForbiddenError(
                "self_approval_forbidden",
                f"Only actor_kind='human' may record owner decisions; got {self.actor_kind!r}",
            )
        object.__setattr__(self, "actor_kind", _HUMAN_ACTOR_KIND)
        object.__setattr__(self, "approver_id", _require_non_empty_text(self.approver_id, "approver_id"))
        object.__setattr__(self, "proposal_id", _validate_safe_id(self.proposal_id, "proposal_id"))
        if not isinstance(self.decision, OwnerAction):
            object.__setattr__(self, "decision", OwnerAction(str(self.decision)))
        if not isinstance(self.note, str):
            raise SelfImprovementError("invalid_note", "note must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "actor_kind": self.actor_kind,
            "approver_id": self.approver_id,
            "decision": self.decision.value,
            "note": self.note,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> OwnerDecisionRecord:
        return cls(
            proposal_id=str(raw["proposal_id"]),
            actor_kind=str(raw["actor_kind"]),
            approver_id=str(raw["approver_id"]),
            decision=OwnerAction(str(raw["decision"])),
            note=str(raw.get("note", "")),
            recorded_at=str(raw["recorded_at"]),
        )


@dataclass(frozen=True)
class ImprovementProposal:
    """Immutable self-improvement proposal with structurally locked governance flags."""

    proposal_id: str
    campaign_id: str
    project_id: str
    summary: str
    author_id: str
    candidate_agent_id: str
    evaluator_id: str | None
    touched_paths: tuple[str, ...]
    protected_paths_touched: tuple[str, ...]
    source_dir: str
    isolated_copy_dir: str
    source_tree_sha256_before: str
    source_tree_sha256_after: str
    isolated_copy_sha256: str
    input_dataset_sha256: str
    measurement: MeasurementResult
    verifier_guard: VerifierGuardResult
    decision: Decision
    reasons: tuple[str, ...]
    created_at: str = field(default_factory=utc_now_iso)
    self_approved: bool = False
    auto_merged: bool = False
    auto_released: bool = False
    owner_decision: OwnerDecisionRecord | None = None

    def __post_init__(self) -> None:
        _validate_safe_id(self.proposal_id, "proposal_id")
        _validate_safe_id(self.campaign_id, "campaign_id")
        _validate_safe_id(self.project_id, "project_id")
        _require_non_empty_text(self.summary, "summary")
        _require_non_empty_text(self.author_id, "author_id")
        _require_non_empty_text(self.candidate_agent_id, "candidate_agent_id")
        _validate_sha256_hex(self.source_tree_sha256_before, "source_tree_sha256_before")
        _validate_sha256_hex(self.source_tree_sha256_after, "source_tree_sha256_after")
        _validate_sha256_hex(self.isolated_copy_sha256, "isolated_copy_sha256")
        _validate_sha256_hex(self.input_dataset_sha256, "input_dataset_sha256")
        _require_locked_false(self.self_approved, "self_approved")
        _require_locked_false(self.auto_merged, "auto_merged")
        _require_locked_false(self.auto_released, "auto_released")
        if not isinstance(self.decision, Decision):
            object.__setattr__(self, "decision", Decision(str(self.decision)))
        if self.owner_decision is not None:
            if not isinstance(self.owner_decision, OwnerDecisionRecord):
                raise GovernanceViolationError(
                    "invalid_owner_decision",
                    "owner_decision must be an OwnerDecisionRecord or None",
                )
            if self.owner_decision.proposal_id != self.proposal_id:
                raise GovernanceViolationError(
                    "owner_decision_mismatch",
                    "owner_decision.proposal_id must match proposal.proposal_id",
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "campaign_id": self.campaign_id,
            "project_id": self.project_id,
            "summary": self.summary,
            "author_id": self.author_id,
            "candidate_agent_id": self.candidate_agent_id,
            "evaluator_id": self.evaluator_id,
            "touched_paths": list(self.touched_paths),
            "protected_paths_touched": list(self.protected_paths_touched),
            "source_dir": self.source_dir,
            "isolated_copy_dir": self.isolated_copy_dir,
            "source_tree_sha256_before": self.source_tree_sha256_before,
            "source_tree_sha256_after": self.source_tree_sha256_after,
            "isolated_copy_sha256": self.isolated_copy_sha256,
            "input_dataset_sha256": self.input_dataset_sha256,
            "measurement": self.measurement.to_dict(),
            "verifier_guard": self.verifier_guard.to_dict(),
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "created_at": self.created_at,
            "self_approved": self.self_approved,
            "auto_merged": self.auto_merged,
            "auto_released": self.auto_released,
            "owner_decision": (
                self.owner_decision.to_dict()
                if self.owner_decision is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ImprovementProposal:
        for flag in _GOVERNANCE_LOCKED_FALSE_FIELDS:
            if flag in raw:
                _require_locked_false(raw[flag], flag)
        owner_raw = raw.get("owner_decision")
        owner_record = (
            OwnerDecisionRecord.from_dict(owner_raw)
            if isinstance(owner_raw, Mapping)
            else None
        )
        return cls(
            proposal_id=str(raw["proposal_id"]),
            campaign_id=str(raw["campaign_id"]),
            project_id=str(raw["project_id"]),
            summary=str(raw["summary"]),
            author_id=str(raw["author_id"]),
            candidate_agent_id=str(raw["candidate_agent_id"]),
            evaluator_id=(
                str(raw["evaluator_id"])
                if raw.get("evaluator_id") is not None
                else None
            ),
            touched_paths=tuple(str(x) for x in raw.get("touched_paths", ())),
            protected_paths_touched=tuple(
                str(x) for x in raw.get("protected_paths_touched", ())
            ),
            source_dir=str(raw["source_dir"]),
            isolated_copy_dir=str(raw["isolated_copy_dir"]),
            source_tree_sha256_before=str(raw["source_tree_sha256_before"]),
            source_tree_sha256_after=str(raw["source_tree_sha256_after"]),
            isolated_copy_sha256=str(raw["isolated_copy_sha256"]),
            input_dataset_sha256=str(raw["input_dataset_sha256"]),
            measurement=MeasurementResult.from_dict(raw["measurement"]),
            verifier_guard=VerifierGuardResult.from_dict(raw["verifier_guard"]),
            decision=Decision(str(raw["decision"])),
            reasons=tuple(str(x) for x in raw.get("reasons", ())),
            created_at=str(raw["created_at"]),
            self_approved=raw.get("self_approved", False),
            auto_merged=raw.get("auto_merged", False),
            auto_released=raw.get("auto_released", False),
            owner_decision=owner_record,
        )


_ORIG_PROPOSAL_SETATTR = ImprovementProposal.__setattr__
_ORIG_PROPOSAL_DELATTR = ImprovementProposal.__delattr__


def _proposal_locked_setattr(self: ImprovementProposal, name: str, value: Any) -> None:
    if name in _GOVERNANCE_LOCKED_FALSE_FIELDS:
        raise GovernanceViolationError(
            "governance_invariant_violation",
            f"Cannot mutate ImprovementProposal.{name}; self-approval, auto-merge, and auto-release are forbidden",
        )
    _ORIG_PROPOSAL_SETATTR(self, name, value)


def _proposal_locked_delattr(self: ImprovementProposal, name: str) -> None:
    if name in _GOVERNANCE_LOCKED_FALSE_FIELDS:
        raise GovernanceViolationError(
            "governance_invariant_violation",
            f"Cannot delete ImprovementProposal.{name}",
        )
    _ORIG_PROPOSAL_DELATTR(self, name)


ImprovementProposal.__setattr__ = _proposal_locked_setattr  # type: ignore[method-assign]
ImprovementProposal.__delattr__ = _proposal_locked_delattr  # type: ignore[method-assign]


def _measure_single_ram_call(fn: Callable[[Any], Any], sample: Any) -> tuple[Any, int, BaseException | None]:
    """Execute ``fn(sample)`` and capture real peak heap allocation via ``tracemalloc``."""
    was_tracing = tracemalloc.is_tracing()
    error: BaseException | None = None
    output: Any = None
    peak = 0
    if not was_tracing:
        tracemalloc.start()
        try:
            output = fn(sample)
        except Exception as exc:  # noqa: BLE001 - capture arbitrary candidate/baseline error fail-closed
            error = exc
        finally:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
    else:
        tracemalloc.reset_peak()
        try:
            output = fn(sample)
        except Exception as exc:  # noqa: BLE001 - capture arbitrary candidate/baseline error fail-closed
            error = exc
        finally:
            _, peak = tracemalloc.get_traced_memory()
    return output, int(peak), error


def benchmark_candidate(
    *,
    baseline_fn: Callable[[Any], Any],
    candidate_fn: Callable[[Any], Any],
    dataset: Any,
    repeats: int = DEFAULT_REPEATS,
    latency_tolerance_ratio: float = DEFAULT_NOISE_TOLERANCE_RATIO,
    ram_tolerance_ratio: float = DEFAULT_NOISE_TOLERANCE_RATIO,
) -> tuple[str, MeasurementResult]:
    """Benchmark baseline and candidate on identical deep-copied immutable inputs."""
    if type(repeats) is not int or repeats < 1:
        raise SelfImprovementError("invalid_repeats", "repeats must be an integer >= 1")
    lat_tol = _validate_tolerance_ratio(latency_tolerance_ratio, "latency_tolerance_ratio")
    ram_tol = _validate_tolerance_ratio(ram_tolerance_ratio, "ram_tolerance_ratio")

    try:
        input_digest = _canonical_digest(dataset)
    except (TypeError, ValueError) as exc:
        raise SelfImprovementError(
            "non_canonical_dataset",
            f"dataset must be deterministically JSON-serializable without NaN/Inf: {exc}",
        ) from None

    regression_errors: list[str] = []
    baseline_times_ms: list[float] = []
    candidate_times_ms: list[float] = []
    baseline_peaks: list[int] = []
    candidate_peaks: list[int] = []

    baseline_ref_output: Any = None
    baseline_ref_digest: str | None = None
    candidate_ref_digest: str | None = None
    output_exact_match = True

    def _run_baseline_timing(idx: int) -> None:
        nonlocal baseline_ref_output, baseline_ref_digest, output_exact_match
        base_input = copy.deepcopy(dataset)
        t0 = time.perf_counter()
        try:
            base_out = baseline_fn(base_input)
        except Exception as exc:  # noqa: BLE001 - record baseline execution failure as regression
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            baseline_times_ms.append(elapsed_ms)
            regression_errors.append(f"baseline_error[repeat={idx}]: {type(exc).__name__}: {exc}")
            output_exact_match = False
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        baseline_times_ms.append(elapsed_ms)

        try:
            if _canonical_digest(base_input) != input_digest:
                regression_errors.append(f"baseline_mutated_input[repeat={idx}]")
                output_exact_match = False
            base_digest = _canonical_digest(base_out)
        except (TypeError, ValueError) as exc:
            regression_errors.append(f"baseline_non_canonical_output[repeat={idx}]: {exc}")
            output_exact_match = False
            return

        if baseline_ref_digest is None:
            baseline_ref_output = copy.deepcopy(base_out)
            baseline_ref_digest = base_digest
        elif base_digest != baseline_ref_digest or not _strict_value_equal(base_out, baseline_ref_output):
            regression_errors.append(f"baseline_nondeterministic[repeat={idx}]")
            output_exact_match = False

    def _run_candidate_timing(idx: int) -> None:
        nonlocal candidate_ref_digest, output_exact_match
        cand_input = copy.deepcopy(dataset)
        t0 = time.perf_counter()
        try:
            cand_out = candidate_fn(cand_input)
        except Exception as exc:  # noqa: BLE001 - record candidate execution failure as regression
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            candidate_times_ms.append(elapsed_ms)
            regression_errors.append(f"candidate_error[repeat={idx}]: {type(exc).__name__}: {exc}")
            output_exact_match = False
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        candidate_times_ms.append(elapsed_ms)

        try:
            if _canonical_digest(cand_input) != input_digest:
                regression_errors.append(f"candidate_mutated_input[repeat={idx}]")
                output_exact_match = False
            cand_digest = _canonical_digest(cand_out)
        except (TypeError, ValueError) as exc:
            regression_errors.append(f"candidate_non_canonical_output[repeat={idx}]: {exc}")
            output_exact_match = False
            return

        if candidate_ref_digest is None:
            candidate_ref_digest = cand_digest
        elif cand_digest != candidate_ref_digest:
            regression_errors.append(f"candidate_nondeterministic[repeat={idx}]")
            output_exact_match = False

        if baseline_ref_digest is not None and (
            cand_digest != baseline_ref_digest
            or not _strict_value_equal(cand_out, baseline_ref_output)
        ):
            regression_errors.append(f"output_mismatch[repeat={idx}]")
            output_exact_match = False

    # Pass 1: interleaved uninstrumented wall-clock latency + strict output equality.
    # Alternating order eliminates cold-start bias favoring either baseline or candidate.
    for idx in range(repeats):
        if idx % 2 == 0:
            _run_baseline_timing(idx)
            _run_candidate_timing(idx)
        else:
            _run_candidate_timing(idx)
            _run_baseline_timing(idx)

    # Pass 2: interleaved real peak heap allocation via tracemalloc (outside timing pass).
    for idx in range(repeats):
        order = ("base", "cand") if idx % 2 == 0 else ("cand", "base")
        for role in order:
            sample = copy.deepcopy(dataset)
            if role == "base":
                base_out, peak, exc = _measure_single_ram_call(baseline_fn, sample)
                baseline_peaks.append(peak)
                if exc is not None:
                    regression_errors.append(
                        f"baseline_ram_error[repeat={idx}]: {type(exc).__name__}: {exc}"
                    )
                    output_exact_match = False
                del base_out
            else:
                cand_out, peak, exc = _measure_single_ram_call(candidate_fn, sample)
                candidate_peaks.append(peak)
                if exc is not None:
                    regression_errors.append(
                        f"candidate_ram_error[repeat={idx}]: {type(exc).__name__}: {exc}"
                    )
                    output_exact_match = False
                elif baseline_ref_digest is not None:
                    try:
                        cand_digest = _canonical_digest(cand_out)
                    except (TypeError, ValueError) as ser_exc:
                        regression_errors.append(
                            f"candidate_ram_non_canonical[repeat={idx}]: {ser_exc}"
                        )
                        output_exact_match = False
                    else:
                        if (
                            cand_digest != baseline_ref_digest
                            or not _strict_value_equal(cand_out, baseline_ref_output)
                        ):
                            regression_errors.append(
                                f"output_mismatch_ram_pass[repeat={idx}]"
                            )
                            output_exact_match = False
                del cand_out

    elapsed_ms_baseline = float(statistics.median(baseline_times_ms)) if baseline_times_ms else 0.0
    elapsed_ms_candidate = float(statistics.median(candidate_times_ms)) if candidate_times_ms else 0.0
    peak_ram_bytes_baseline = max(baseline_peaks) if baseline_peaks else 0
    peak_ram_bytes_candidate = max(candidate_peaks) if candidate_peaks else 0

    latency_improved = (
        elapsed_ms_baseline > 0.0
        and elapsed_ms_candidate < elapsed_ms_baseline * (1.0 - lat_tol)
    )
    ram_improved = (
        peak_ram_bytes_baseline > 0
        and peak_ram_bytes_candidate < peak_ram_bytes_baseline * (1.0 - ram_tol)
    )
    has_measured_gain = (
        output_exact_match
        and not regression_errors
        and (latency_improved or ram_improved)
    )

    return input_digest, MeasurementResult(
        repeats=repeats,
        output_exact_match=output_exact_match and not regression_errors,
        baseline_output_sha256=baseline_ref_digest,
        candidate_output_sha256=candidate_ref_digest,
        elapsed_ms_baseline=elapsed_ms_baseline,
        elapsed_ms_candidate=elapsed_ms_candidate,
        peak_ram_bytes_baseline=peak_ram_bytes_baseline,
        peak_ram_bytes_candidate=peak_ram_bytes_candidate,
        latency_tolerance_ratio=lat_tol,
        ram_tolerance_ratio=ram_tol,
        latency_improved=latency_improved,
        ram_improved=ram_improved,
        has_measured_gain=has_measured_gain,
        regression_errors=tuple(regression_errors),
    )


def run_pinned_verifier_guard(
    *,
    protected_paths: tuple[str, ...],
    author_id: str,
    candidate_agent_id: str,
    evaluator_id: str | None,
    always_run: bool = False,
    verifier_bundle_runner: Callable[[str], str] | None = None,
) -> VerifierGuardResult:
    """Run the pinned DF-141 tamper probe suite and enforce independent evaluator rules."""
    required = bool(protected_paths)
    norm_eval = _normalize_actor_id(evaluator_id)
    norm_author = author_id.strip()
    norm_agent = candidate_agent_id.strip()

    errors: list[str] = []
    independent_valid = False
    if norm_eval is not None:
        if norm_eval.casefold() == norm_author.casefold():
            errors.append("independent_evaluator_matches_author")
        elif norm_eval.casefold() == norm_agent.casefold():
            errors.append("independent_evaluator_matches_candidate_agent")
        else:
            independent_valid = True
    elif required:
        errors.append("missing_independent_evaluator")

    if not required and not always_run:
        return VerifierGuardResult(
            required=False,
            executed=False,
            protected_paths=protected_paths,
            report_verdict=None,
            report_ok=True,
            report_sha256=None,
            tamper_probes_total=0,
            tamper_probes_passed=0,
            tamper_probes_failed=0,
            independent_evaluator_valid=independent_valid,
            evaluator_id=norm_eval,
            errors=tuple(errors) if required else (),
        )

    runner = verifier_bundle_runner or evaluate_bundle_json
    bundle_payload = json.dumps(
        {
            "schema_version": CORE_VERIFIER_SCHEMA_VERSION,
            "bundle_id": f"df142-guard-{uuid.uuid4().hex[:12]}",
            "requests": [
                {
                    "request_id": "tamper-suite-1",
                    "kind": "tamper_probe",
                    "payload": {},
                }
            ],
            "metadata": {
                "guard": "df142_self_improvement",
                "protected_paths": list(protected_paths),
            },
        },
        sort_keys=True,
    )

    try:
        raw_report = runner(bundle_payload)
        parsed = parse_strict_json(raw_report)
    except Exception as exc:  # noqa: BLE001 - fail closed on any verifier runner failure
        errors.append(f"verifier_runner_error:{type(exc).__name__}:{exc}")
        return VerifierGuardResult(
            required=required,
            executed=True,
            protected_paths=protected_paths,
            report_verdict="FAIL",
            report_ok=False,
            report_sha256=None,
            tamper_probes_total=0,
            tamper_probes_passed=0,
            tamper_probes_failed=1,
            independent_evaluator_valid=independent_valid,
            evaluator_id=norm_eval,
            errors=tuple(errors),
        )

    if not isinstance(parsed, Mapping):
        errors.append("verifier_report_not_object")
        return VerifierGuardResult(
            required=required,
            executed=True,
            protected_paths=protected_paths,
            report_verdict="FAIL",
            report_ok=False,
            report_sha256=None,
            tamper_probes_total=0,
            tamper_probes_passed=0,
            tamper_probes_failed=1,
            independent_evaluator_valid=independent_valid,
            evaluator_id=norm_eval,
            errors=tuple(errors),
        )

    report_verdict = str(parsed.get("verdict") or "FAIL")
    report_ok = parsed.get("ok") is True and report_verdict == "PASS"
    report_sha256 = (
        str(parsed["content_sha256"])
        if isinstance(parsed.get("content_sha256"), str)
        and _SHA256_HEX_RE.fullmatch(parsed["content_sha256"])
        else None
    )

    tamper_section = parsed.get("tamper_probe")
    tamper_results = (
        tamper_section.get("results")
        if isinstance(tamper_section, Mapping)
        else None
    )
    total_probes = 0
    passed_probes = 0
    failed_probes = 0

    if not isinstance(tamper_results, list) or not tamper_results:
        errors.append("missing_tamper_probe_results")
        failed_probes = 1
        report_ok = False
    else:
        for item in tamper_results:
            if not isinstance(item, Mapping):
                errors.append("malformed_tamper_probe_entry")
                failed_probes += 1
                report_ok = False
                continue
            item_total = int(item.get("total_probes") or 0)
            item_caught = int(item.get("caught_probes") or 0)
            false_passes = item.get("false_passes")
            total_probes += item_total
            passed_probes += item_caught
            item_failed = max(item_total - item_caught, 0)
            if isinstance(false_passes, list) and false_passes:
                item_failed = max(item_failed, len(false_passes))
                errors.append(
                    "tamper_false_passes:" + ",".join(str(p) for p in false_passes)
                )
            if item.get("ok") is not True or item.get("passed") is not True:
                item_failed = max(item_failed, 1)
                errors.append("tamper_probe_failed")
            failed_probes += item_failed

    if total_probes <= 0:
        errors.append("zero_tamper_probes_executed")
        failed_probes = max(failed_probes, 1)
        report_ok = False
    if not report_ok or failed_probes > 0:
        report_ok = False
        if "verifier_verdict_not_pass" not in errors and failed_probes == 0:
            errors.append("verifier_verdict_not_pass")

    return VerifierGuardResult(
        required=required,
        executed=True,
        protected_paths=protected_paths,
        report_verdict=report_verdict,
        report_ok=report_ok,
        report_sha256=report_sha256,
        tamper_probes_total=total_probes,
        tamper_probes_passed=passed_probes,
        tamper_probes_failed=failed_probes,
        independent_evaluator_valid=independent_valid,
        evaluator_id=norm_eval,
        errors=tuple(dict.fromkeys(errors)),
    )


def _decide(
    *,
    source_mutated: bool,
    measurement: MeasurementResult,
    verifier_guard: VerifierGuardResult,
) -> tuple[Decision, tuple[str, ...]]:
    reasons: list[str] = []
    if source_mutated:
        reasons.append("source_tree_sha256_mismatch")
        return Decision.REJECTED_SOURCE_MUTATED, tuple(reasons)

    if verifier_guard.required:
        if not verifier_guard.report_ok or verifier_guard.tamper_probes_failed > 0:
            reasons.extend(verifier_guard.errors or ("verifier_tamper_detected",))
            return Decision.REJECTED_VERIFIER_TAMPER, tuple(dict.fromkeys(reasons))
        if not verifier_guard.independent_evaluator_valid:
            reasons.extend(verifier_guard.errors or ("missing_independent_evaluator",))
            return Decision.REJECTED_MISSING_INDEPENDENT_EVAL, tuple(dict.fromkeys(reasons))
    elif verifier_guard.executed and (
        not verifier_guard.report_ok or verifier_guard.tamper_probes_failed > 0
    ):
        reasons.extend(verifier_guard.errors or ("verifier_tamper_detected",))
        return Decision.REJECTED_VERIFIER_TAMPER, tuple(dict.fromkeys(reasons))

    if not measurement.output_exact_match or measurement.regression_errors:
        reasons.extend(measurement.regression_errors or ("output_mismatch",))
        return Decision.REJECTED_OUTPUT_REGRESSION, tuple(dict.fromkeys(reasons))

    if not measurement.has_measured_gain:
        reasons.append("no_measured_latency_or_ram_gain_beyond_tolerance")
        return Decision.REJECTED_NO_MEASURED_GAIN, tuple(reasons)

    if measurement.latency_improved:
        reasons.append("measured_latency_improvement")
    if measurement.ram_improved:
        reasons.append("measured_ram_improvement")
    if verifier_guard.required:
        reasons.append("protected_verifier_probes_passed_with_independent_evaluator")
    return Decision.PRESENT_TO_OWNER, tuple(reasons)


class SelfImprovementSandbox:
    """Project-scoped isolated self-improvement evaluator and atomic proposal ledger."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        expected_project_id: str,
        campaign_id: str,
    ) -> None:
        self._workspace = Path(workspace)
        self._expected_project_id = _validate_safe_id(expected_project_id, "project_id")
        self._campaign_id = _validate_safe_id(campaign_id, "campaign_id")
        self._verify_workspace()

    @property
    def project_id(self) -> str:
        return self._expected_project_id

    @property
    def campaign_id(self) -> str:
        return self._campaign_id

    @property
    def ledger_dir(self) -> Path:
        return self._workspace / "labs" / "self_improvement"

    @property
    def ledger_path(self) -> Path:
        return self.ledger_dir / f"{self._campaign_id}.json"

    @property
    def lock_path(self) -> Path:
        return self.ledger_dir / f".{self._campaign_id}.lock"

    def _verify_workspace(self) -> Path:
        verify_project_target(
            self._workspace,
            expected_project_id=self._expected_project_id,
            require_expected=True,
            require_persisted_identity=True,
        )
        root = self._workspace
        try:
            reject_link_ancestors(root)
        except (OSError, ValueError) as exc:
            raise UnsafeSandboxPathError(
                "symlink_ancestor", f"Workspace path contains forbidden links: {exc}"
            ) from None
        return root

    def _verify_ledger_paths(self) -> None:
        self._verify_workspace()
        for candidate in (self._workspace / "labs", self.ledger_dir, self.ledger_path, self.lock_path):
            if candidate.exists() or candidate.is_symlink():
                try:
                    meta = candidate.lstat()
                except OSError as exc:
                    raise UnsafeSandboxPathError(
                        "unsafe_ledger_path", f"Cannot inspect ledger path: {exc}"
                    ) from None
                if is_link_metadata(meta):
                    raise UnsafeSandboxPathError(
                        "symlink_ledger_path",
                        f"Symlink or reparse point forbidden at {candidate.name}",
                    )
                if candidate in (self.ledger_path, self.lock_path) and not candidate.is_file():
                    raise UnsafeSandboxPathError(
                        "unsafe_ledger_path",
                        f"Ledger path must be a regular file: {candidate.name}",
                    )
                if candidate in (self._workspace / "labs", self.ledger_dir) and not candidate.is_dir():
                    raise UnsafeSandboxPathError(
                        "unsafe_ledger_path",
                        f"Ledger ancestor must be a directory: {candidate.name}",
                    )

    def _read_ledger_unlocked(self) -> list[ImprovementProposal]:
        self._verify_ledger_paths()
        if not self.ledger_path.exists():
            return []
        try:
            with open_artifact_file(self.ledger_path) as handle:
                raw_text = handle.read().decode("utf-8")
            payload = parse_strict_json(raw_text)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise SelfImprovementError(
                "corrupt_ledger",
                f"Failed to read self-improvement ledger: {exc}",
            ) from None
        if not isinstance(payload, Mapping):
            raise SelfImprovementError("corrupt_ledger", "Ledger root must be a JSON object")
        if payload.get("schema_version") != SELF_IMPROVEMENT_SCHEMA_VERSION:
            raise SelfImprovementError(
                "unsupported_ledger_schema",
                f"Unsupported ledger schema_version: {payload.get('schema_version')!r}",
            )
        if payload.get("project_id") != self._expected_project_id:
            raise GovernanceViolationError(
                "project_mismatch",
                "Ledger project_id does not match authorized project_id",
            )
        if payload.get("campaign_id") != self._campaign_id:
            raise GovernanceViolationError(
                "campaign_mismatch",
                "Ledger campaign_id does not match requested campaign_id",
            )
        items = payload.get("proposals")
        if not isinstance(items, list):
            raise SelfImprovementError("corrupt_ledger", "Ledger proposals must be a list")
        proposals: list[ImprovementProposal] = []
        for entry in items:
            if not isinstance(entry, Mapping):
                raise SelfImprovementError("corrupt_ledger", "Ledger proposal entry must be an object")
            prop = ImprovementProposal.from_dict(entry)
            if prop.project_id != self._expected_project_id or prop.campaign_id != self._campaign_id:
                raise GovernanceViolationError(
                    "project_mismatch",
                    "Persisted proposal scope does not match ledger scope",
                )
            proposals.append(prop)
        return proposals

    def _write_ledger_unlocked(self, proposals: list[ImprovementProposal]) -> None:
        self._verify_ledger_paths()
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SELF_IMPROVEMENT_SCHEMA_VERSION,
            "project_id": self._expected_project_id,
            "campaign_id": self._campaign_id,
            "updated_at": utc_now_iso(),
            "proposals": [prop.to_dict() for prop in proposals],
        }
        atomic_write_text(
            self.ledger_path,
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        )

    def list_proposals(self) -> list[ImprovementProposal]:
        """Return all persisted proposals for this project and campaign."""
        self._verify_ledger_paths()
        if not self.ledger_path.exists():
            return []
        with LocalFileLock(self.lock_path, timeout=10.0):
            return self._read_ledger_unlocked()

    def get_proposal(self, proposal_id: str) -> ImprovementProposal | None:
        """Fetch a single persisted proposal by ID within this project and campaign."""
        clean_id = _validate_safe_id(proposal_id, "proposal_id")
        for prop in self.list_proposals():
            if prop.proposal_id == clean_id:
                return prop
        return None

    def evaluate_candidate(
        self,
        *,
        source_dir: str | Path,
        touched_paths: Sequence[str],
        dataset: Any,
        baseline_fn: Callable[[Any], Any],
        candidate_fn: Callable[[Any], Any],
        summary: str,
        author_id: str,
        candidate_agent_id: str,
        evaluator_id: str | None = None,
        proposal_id: str | None = None,
        repeats: int = DEFAULT_REPEATS,
        latency_tolerance_ratio: float = DEFAULT_NOISE_TOLERANCE_RATIO,
        ram_tolerance_ratio: float = DEFAULT_NOISE_TOLERANCE_RATIO,
        sandbox_root: str | Path | None = None,
        apply_candidate_patch: Callable[[Path], None] | None = None,
        verifier_bundle_runner: Callable[[str], str] | None = None,
        always_run_verifier: bool = False,
    ) -> ImprovementProposal:
        """Copy ``source_dir`` to an isolated sandbox, benchmark, verify, and persist proposal."""
        self._verify_ledger_paths()
        clean_proposal_id = _validate_safe_id(
            proposal_id or f"prop-{uuid.uuid4().hex[:12]}", "proposal_id"
        )
        clean_summary = _require_non_empty_text(summary, "summary")
        clean_author = _require_non_empty_text(author_id, "author_id")
        clean_agent = _require_non_empty_text(candidate_agent_id, "candidate_agent_id")
        norm_eval = _normalize_actor_id(evaluator_id)

        src = _validate_directory_no_links(Path(source_dir), "source_dir")
        all_touched, protected_touched = validate_touched_paths(
            touched_paths, source_dir=src
        )

        effective_sandbox_root = (
            Path(sandbox_root)
            if sandbox_root is not None
            else self.ledger_dir / "_sandboxes" / self._campaign_id
        )
        _validate_sandbox_root(effective_sandbox_root, src)
        isolated_copy_dir = effective_sandbox_root / clean_proposal_id
        if isolated_copy_dir.exists() or isolated_copy_dir.is_symlink():
            raise SelfImprovementError(
                "duplicate_sandbox",
                f"Isolated sandbox directory already exists for proposal {clean_proposal_id!r}",
            )

        # 1. Hash original source tree before copying.
        source_sha_before = hash_directory_tree(src)

        # 2. Create descriptor-pinned isolated copy without following symlinks.
        try:
            snapshot_artifact(src, isolated_copy_dir, directory=True)
        except (OSError, ValueError) as exc:
            raise UnsafeSandboxPathError(
                "isolated_copy_failed",
                f"Failed to create isolated copy of source_dir: {exc}",
            ) from None

        isolated_copy_sha = hash_directory_tree(isolated_copy_dir)
        if isolated_copy_sha != source_sha_before:
            raise SelfImprovementError(
                "isolated_copy_mismatch",
                "Isolated copy digest does not match source_dir snapshot",
            )

        # 3. Run optional patch hook on isolated copy, benchmark, and verify source invariance.
        patch_error: str | None = None
        input_digest = ""
        measurement: MeasurementResult | None = None
        try:
            if apply_candidate_patch is not None:
                try:
                    apply_candidate_patch(isolated_copy_dir)
                except Exception as exc:  # noqa: BLE001 - capture patch error while still hashing source_dir
                    patch_error = f"apply_candidate_patch_error: {type(exc).__name__}: {exc}"

            input_digest, measurement = benchmark_candidate(
                baseline_fn=baseline_fn,
                candidate_fn=candidate_fn,
                dataset=dataset,
                repeats=repeats,
                latency_tolerance_ratio=latency_tolerance_ratio,
                ram_tolerance_ratio=ram_tolerance_ratio,
            )
            if patch_error is not None:
                measurement = MeasurementResult(
                    repeats=measurement.repeats,
                    output_exact_match=False,
                    baseline_output_sha256=measurement.baseline_output_sha256,
                    candidate_output_sha256=measurement.candidate_output_sha256,
                    elapsed_ms_baseline=measurement.elapsed_ms_baseline,
                    elapsed_ms_candidate=measurement.elapsed_ms_candidate,
                    peak_ram_bytes_baseline=measurement.peak_ram_bytes_baseline,
                    peak_ram_bytes_candidate=measurement.peak_ram_bytes_candidate,
                    latency_tolerance_ratio=measurement.latency_tolerance_ratio,
                    ram_tolerance_ratio=measurement.ram_tolerance_ratio,
                    latency_improved=False,
                    ram_improved=False,
                    has_measured_gain=False,
                    regression_errors=(patch_error, *measurement.regression_errors),
                )
        finally:
            source_sha_after = hash_directory_tree(src)

        assert measurement is not None
        source_mutated = source_sha_after != source_sha_before

        # 4. Run verifier tamper guard whenever protected evaluator/verifier paths are touched.
        verifier_guard = run_pinned_verifier_guard(
            protected_paths=protected_touched,
            author_id=clean_author,
            candidate_agent_id=clean_agent,
            evaluator_id=norm_eval,
            always_run=always_run_verifier,
            verifier_bundle_runner=verifier_bundle_runner,
        )

        # 5. Compute fail-closed gate decision (never auto-approve / auto-merge / auto-release).
        decision, reasons = _decide(
            source_mutated=source_mutated,
            measurement=measurement,
            verifier_guard=verifier_guard,
        )

        proposal = ImprovementProposal(
            proposal_id=clean_proposal_id,
            campaign_id=self._campaign_id,
            project_id=self._expected_project_id,
            summary=clean_summary,
            author_id=clean_author,
            candidate_agent_id=clean_agent,
            evaluator_id=norm_eval,
            touched_paths=all_touched,
            protected_paths_touched=protected_touched,
            source_dir=str(src),
            isolated_copy_dir=str(isolated_copy_dir),
            source_tree_sha256_before=source_sha_before,
            source_tree_sha256_after=source_sha_after,
            isolated_copy_sha256=isolated_copy_sha,
            input_dataset_sha256=input_digest,
            measurement=measurement,
            verifier_guard=verifier_guard,
            decision=decision,
            reasons=reasons,
            self_approved=False,
            auto_merged=False,
            auto_released=False,
            owner_decision=None,
        )

        # 6. Persist atomically under LocalFileLock.
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        with LocalFileLock(self.lock_path, timeout=10.0):
            existing = self._read_ledger_unlocked()
            if any(item.proposal_id == clean_proposal_id for item in existing):
                raise SelfImprovementError(
                    "duplicate_proposal",
                    f"Proposal {clean_proposal_id!r} already exists in campaign {self._campaign_id!r}",
                )
            existing.append(proposal)
            self._write_ledger_unlocked(existing)

        return proposal

    def record_owner_decision(
        self,
        *,
        proposal_id: str,
        actor_kind: str,
        approver_id: str,
        decision: OwnerAction | str,
        note: str = "",
    ) -> ImprovementProposal:
        """Record an explicit human owner decision; forbids non-human and candidate self-approval."""
        clean_proposal_id = _validate_safe_id(proposal_id, "proposal_id")
        if (
            not isinstance(actor_kind, str)
            or actor_kind.strip().casefold() != _HUMAN_ACTOR_KIND
        ):
            raise SelfApprovalForbiddenError(
                "self_approval_forbidden",
                f"Actor kind {actor_kind!r} is forbidden from approving or deciding proposals; human owner required",
            )
        clean_approver = _require_non_empty_text(approver_id, "approver_id")
        try:
            owner_action = decision if isinstance(decision, OwnerAction) else OwnerAction(str(decision).strip().lower())
        except ValueError as exc:
            raise SelfImprovementError(
                "invalid_owner_action",
                f"Owner decision must be one of {[a.value for a in OwnerAction]}",
            ) from exc

        self._verify_ledger_paths()
        if not self.ledger_path.exists():
            raise SelfImprovementError(
                "proposal_not_found",
                f"No ledger exists for campaign {self._campaign_id!r}",
            )

        with LocalFileLock(self.lock_path, timeout=10.0):
            proposals = self._read_ledger_unlocked()
            target_idx = next(
                (i for i, item in enumerate(proposals) if item.proposal_id == clean_proposal_id),
                None,
            )
            if target_idx is None:
                raise SelfImprovementError(
                    "proposal_not_found",
                    f"Proposal {clean_proposal_id!r} not found in campaign {self._campaign_id!r}",
                )
            current = proposals[target_idx]
            if clean_approver.casefold() == current.candidate_agent_id.casefold():
                raise SelfApprovalForbiddenError(
                    "self_approval_forbidden",
                    "Candidate agent cannot approve or decide its own improvement proposal",
                )
            if (
                owner_action is OwnerAction.APPROVED
                and current.decision is not Decision.PRESENT_TO_OWNER
            ):
                raise GovernanceViolationError(
                    "cannot_approve_rejected_proposal",
                    f"Proposal {clean_proposal_id!r} has decision {current.decision.value} and cannot be approved",
                )
            record = OwnerDecisionRecord(
                proposal_id=clean_proposal_id,
                actor_kind=_HUMAN_ACTOR_KIND,
                approver_id=clean_approver,
                decision=owner_action,
                note=note,
            )
            updated = ImprovementProposal(
                proposal_id=current.proposal_id,
                campaign_id=current.campaign_id,
                project_id=current.project_id,
                summary=current.summary,
                author_id=current.author_id,
                candidate_agent_id=current.candidate_agent_id,
                evaluator_id=current.evaluator_id,
                touched_paths=current.touched_paths,
                protected_paths_touched=current.protected_paths_touched,
                source_dir=current.source_dir,
                isolated_copy_dir=current.isolated_copy_dir,
                source_tree_sha256_before=current.source_tree_sha256_before,
                source_tree_sha256_after=current.source_tree_sha256_after,
                isolated_copy_sha256=current.isolated_copy_sha256,
                input_dataset_sha256=current.input_dataset_sha256,
                measurement=current.measurement,
                verifier_guard=current.verifier_guard,
                decision=current.decision,
                reasons=current.reasons,
                created_at=current.created_at,
                self_approved=False,
                auto_merged=False,
                auto_released=False,
                owner_decision=record,
            )
            proposals[target_idx] = updated
            self._write_ledger_unlocked(proposals)
            return updated


__all__ = [
    "DEFAULT_NOISE_TOLERANCE_RATIO",
    "DEFAULT_REPEATS",
    "PROTECTED_EVALUATOR_PATTERNS",
    "SELF_IMPROVEMENT_SCHEMA_VERSION",
    "Decision",
    "GovernanceViolationError",
    "ImprovementProposal",
    "MeasurementResult",
    "OwnerAction",
    "OwnerDecisionRecord",
    "PathClassification",
    "SelfApprovalForbiddenError",
    "SelfImprovementError",
    "SelfImprovementSandbox",
    "UnsafeSandboxPathError",
    "VerifierGuardResult",
    "benchmark_candidate",
    "classify_touched_path",
    "hash_directory_tree",
    "run_pinned_verifier_guard",
    "validate_touched_paths",
]
