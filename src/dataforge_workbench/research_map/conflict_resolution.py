"""Paper2Exec conflict resolution ledger following explicit user choices A / B / C (DF-155).

Offline-only, deterministic, and fail-closed:
- Stores per-project conflict resolution state and immutable history atomically at
  `<workspace>/research_map/conflicts/<project_id>.json` with `LocalFileLock` and
  optimistic concurrency (`expected_revision`).
- Mode A (`explain_and_halt`): pinpoints the exact two conflicting requirements,
  source locations (`evidence_refs`), conflict condition, and change needed.
  Halts ONLY the blocked group while preserving independent approved groups.
  Never auto-transitions to B or C on wait, actor switch, or new paper.
- Mode B (`adapt_known_method`): records adaptation, rationale, and tradeoff.
  Fails closed when any conflicting or adjusted timing is `timing_mandatory=True`.
  Otherwise re-runs DF-153 `analyze_method_compatibility` across the FULL group
  before accepting. A failed B never auto-authorizes C.
- Mode C (`explore_new_hypothesis`): allows direct A -> C selection by the user.
  Records a structured hypothesis proposal handed off to DF-140 (`pending_df140`)
  requiring prediction, falsifiable test, baseline control, budget limit, and
  stop condition. Never labels an idea an "invention" for lack of sources.
- `resolve_continue_intent`: proposed convention for `"continue"` that prefers
  valid mandatory-preserving B, asks once when only C remains, and never
  escalates permissions or increases budget.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text
from .compatibility import (
    EvidenceRef,
    MethodSpec,
    ProjectConstraints,
    analyze_method_compatibility,
)
from .schema import workspace_path
from .store import RevisionConflictError

CONFLICT_LEDGER_SCHEMA_VERSION = "1.0"

MODE_A = "explain_and_halt"
MODE_B = "adapt_known_method"
MODE_C = "explore_new_hypothesis"

CHOICE_TO_MODE: dict[str, str] = {
    "A": MODE_A,
    "B": MODE_B,
    "C": MODE_C,
}
MODE_TO_CHOICE: dict[str, str] = {v: k for k, v in CHOICE_TO_MODE.items()}

_SAFE_ID_RE = re.compile(r"[\w-][\w.-]*")
_VALID_ACCESS = frozenset({"", "read", "write", "update", "freeze"})
_VALID_MODIFIED_ACCESS = frozenset({"read", "write", "update", "freeze"})
_VALID_ACCEPTED_VERDICTS = frozenset({"compatible", "compatible_sequential"})
_FORBIDDEN_NOVELTY_LABELS = frozenset(
    {
        "invention",
        "novel_invention",
        "new_invention",
        "breakthrough",
        "phát minh",
        "phat minh",
    }
)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _check_id(value: str, label: str = "ID") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise ValueError(f"Invalid {label}")
    return value


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _norm_token(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _optional_nonneg_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if (
        type(value) not in (int, float)
        or not math.isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(f"{name} must be a non-negative finite number")
    return float(value)


def _optional_pos_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _normalize_choice(choice: str) -> tuple[str, str]:
    if not isinstance(choice, str):
        raise TypeError("choice must be 'A', 'B', 'C', or a valid mode name")
    stripped = choice.strip()
    upper = stripped.upper()
    if upper in CHOICE_TO_MODE:
        return upper, CHOICE_TO_MODE[upper]
    lower = stripped.lower()
    if lower in MODE_TO_CHOICE:
        return MODE_TO_CHOICE[lower], lower
    raise ValueError(
        f"Unsupported resolution choice '{choice}'; expected A, B, C, "
        f"{MODE_A}, {MODE_B}, or {MODE_C}"
    )


def _conflicts_dir(workspace_root: Path) -> Path:
    root = Path(workspace_root).resolve()
    directory = root / "research_map" / "conflicts"
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError("Symlink in conflicts directory")
    return workspace_path(directory, root)


def _ledger_path(
    workspace_root: Path, project_id: str, suffix: str = ".json"
) -> Path:
    pid = _check_id(project_id, "project ID")
    root = Path(workspace_root).resolve()
    target = _conflicts_dir(root) / f"{pid}{suffix}"
    if target.is_symlink():
        raise ValueError("Symlink in conflict ledger path")
    return workspace_path(target, root)


def _parse_evidence_refs(raw: Any) -> list[EvidenceRef]:
    if not raw:
        return []
    out: list[EvidenceRef] = []
    for item in raw:
        if isinstance(item, EvidenceRef):
            out.append(item)
        elif isinstance(item, dict):
            out.append(EvidenceRef(**item))
        else:
            raise TypeError("evidence_refs entries must be EvidenceRef or dict")
    return out


def _effective_access(access: str) -> str:
    return "write" if access == "update" else access


@dataclass
class ConflictingRequirement:
    method_id: str
    requirement: str
    region: str = ""
    access: str = ""
    step: str = ""
    timing_mandatory: bool = True
    evidence_refs: list[EvidenceRef] = field(default_factory=list)

    def __post_init__(self) -> None:
        _check_id(self.method_id, "method_id")
        self.requirement = _require_text(
            self.requirement, "ConflictingRequirement.requirement"
        )
        if self.access not in _VALID_ACCESS:
            raise ValueError(f"Invalid access: {self.access}")
        if type(self.timing_mandatory) is not bool:
            raise ValueError("timing_mandatory must be a boolean")
        self.evidence_refs = _parse_evidence_refs(self.evidence_refs)

    @classmethod
    def from_dict(cls, raw: ConflictingRequirement | dict[str, Any]) -> ConflictingRequirement:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise TypeError("ConflictingRequirement must be a dict")
        data = dict(raw)
        data["evidence_refs"] = _parse_evidence_refs(data.get("evidence_refs"))
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConflictDescriptor:
    conflict_id: str
    group_id: str
    plan_revision: int
    methods: list[str]
    requirement_a: ConflictingRequirement
    requirement_b: ConflictingRequirement
    condition: str
    change_needed: str
    independent_approved_groups: list[str] = field(default_factory=list)
    original_snapshot: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_id(self.conflict_id, "conflict_id")
        _check_id(self.group_id, "group_id")
        if type(self.plan_revision) is not int or self.plan_revision < 1:
            raise ValueError("plan_revision must be a positive integer")
        if not isinstance(self.methods, list) or not self.methods:
            raise ValueError("methods must be a non-empty list")
        self.methods = sorted({_check_id(m, "method_id") for m in self.methods})
        self.requirement_a = ConflictingRequirement.from_dict(self.requirement_a)
        self.requirement_b = ConflictingRequirement.from_dict(self.requirement_b)
        self.condition = _require_text(self.condition, "ConflictDescriptor.condition")
        self.change_needed = _require_text(
            self.change_needed, "ConflictDescriptor.change_needed"
        )
        approved = [
            _check_id(g, "independent_approved_group")
            for g in self.independent_approved_groups
        ]
        # Never treat the blocked group itself as an independent approved group.
        self.independent_approved_groups = sorted(
            {g for g in approved if g != self.group_id}
        )
        if not isinstance(self.original_snapshot, dict):
            raise TypeError("original_snapshot must be a dict")
        if not self.original_snapshot:
            self.original_snapshot = {
                "conflict_id": self.conflict_id,
                "group_id": self.group_id,
                "plan_revision": self.plan_revision,
                "methods": list(self.methods),
                "requirement_a": self.requirement_a.to_dict(),
                "requirement_b": self.requirement_b.to_dict(),
                "condition": self.condition,
                "change_needed": self.change_needed,
                "independent_approved_groups": list(self.independent_approved_groups),
            }

    @classmethod
    def from_dict(cls, raw: ConflictDescriptor | dict[str, Any]) -> ConflictDescriptor:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise TypeError("ConflictDescriptor must be a dict")
        data = dict(raw)
        data["requirement_a"] = ConflictingRequirement.from_dict(data["requirement_a"])
        data["requirement_b"] = ConflictingRequirement.from_dict(data["requirement_b"])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MethodTimingAdjustment:
    method_id: str
    region: str
    from_step: str
    to_step: str
    new_access: str | None = None

    def __post_init__(self) -> None:
        _check_id(self.method_id, "method_id")
        self.region = _require_text(self.region, "MethodTimingAdjustment.region")
        self.from_step = _require_text(
            self.from_step, "MethodTimingAdjustment.from_step"
        )
        self.to_step = _require_text(self.to_step, "MethodTimingAdjustment.to_step")
        if self.new_access is not None and self.new_access not in _VALID_MODIFIED_ACCESS:
            raise ValueError(f"Invalid new_access: {self.new_access}")

    @classmethod
    def from_dict(
        cls, raw: MethodTimingAdjustment | dict[str, Any]
    ) -> MethodTimingAdjustment:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise TypeError("MethodTimingAdjustment must be a dict")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdaptationProposal:
    summary: str
    rationale: str
    tradeoff: str
    adjustments: list[MethodTimingAdjustment] = field(default_factory=list)
    preserves_mandatory_requirements: bool = True
    modified_methods: list[MethodSpec] | None = None

    def __post_init__(self) -> None:
        self.summary = _require_text(self.summary, "AdaptationProposal.summary")
        self.rationale = _require_text(self.rationale, "AdaptationProposal.rationale")
        self.tradeoff = _require_text(self.tradeoff, "AdaptationProposal.tradeoff")
        if type(self.preserves_mandatory_requirements) is not bool:
            raise ValueError("preserves_mandatory_requirements must be a boolean")
        self.adjustments = [
            MethodTimingAdjustment.from_dict(a) for a in (self.adjustments or [])
        ]
        if self.modified_methods is not None:
            self.modified_methods = [
                m if isinstance(m, MethodSpec) else MethodSpec.from_dict(m)
                for m in self.modified_methods
            ]

    @classmethod
    def from_dict(cls, raw: AdaptationProposal | dict[str, Any]) -> AdaptationProposal:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise TypeError("AdaptationProposal must be a dict")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.modified_methods is not None:
            data["modified_methods"] = [m.to_dict() for m in self.modified_methods]
        return data


@dataclass
class BudgetLimit:
    max_cost_usd: float | None = None
    max_minutes: float | None = None
    max_runs: int | None = None
    max_vram_gb: float | None = None

    def __post_init__(self) -> None:
        self.max_cost_usd = _optional_nonneg_float(self.max_cost_usd, "max_cost_usd")
        self.max_minutes = _optional_nonneg_float(self.max_minutes, "max_minutes")
        self.max_runs = _optional_pos_int(self.max_runs, "max_runs")
        self.max_vram_gb = _optional_nonneg_float(self.max_vram_gb, "max_vram_gb")
        if all(
            v is None
            for v in (
                self.max_cost_usd,
                self.max_minutes,
                self.max_runs,
                self.max_vram_gb,
            )
        ):
            raise ValueError(
                "BudgetLimit must specify at least one of "
                "max_cost_usd, max_minutes, max_runs, or max_vram_gb"
            )

    @classmethod
    def from_dict(cls, raw: BudgetLimit | dict[str, Any]) -> BudgetLimit:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise TypeError("BudgetLimit must be a dict")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HypothesisProposal:
    statement: str
    prediction: str
    falsifiable_test: str
    baseline_control: str
    budget_limit: BudgetLimit
    stop_condition: str
    hypothesis_id: str = ""
    prior_art_checked: bool = False
    prior_art_refs: list[EvidenceRef] = field(default_factory=list)
    novelty_label: str = "unverified_hypothesis"

    def __post_init__(self) -> None:
        self.statement = _require_text(self.statement, "HypothesisProposal.statement")
        self.prediction = _require_text(
            self.prediction, "HypothesisProposal.prediction"
        )
        self.falsifiable_test = _require_text(
            self.falsifiable_test, "HypothesisProposal.falsifiable_test"
        )
        self.baseline_control = _require_text(
            self.baseline_control, "HypothesisProposal.baseline_control"
        )
        self.budget_limit = BudgetLimit.from_dict(self.budget_limit)
        self.stop_condition = _require_text(
            self.stop_condition, "HypothesisProposal.stop_condition"
        )
        if type(self.prior_art_checked) is not bool:
            raise ValueError("prior_art_checked must be a boolean")
        self.prior_art_refs = _parse_evidence_refs(self.prior_art_refs)
        label_norm = _norm_token(self.novelty_label)
        if not label_norm or label_norm in _FORBIDDEN_NOVELTY_LABELS:
            raise ValueError(
                f"novelty_label '{self.novelty_label}' is forbidden: do not label a "
                "hypothesis an invention solely because no prior source was found."
            )
        if not self.hypothesis_id:
            digest = sha256(
                json.dumps(
                    {
                        "statement": _norm_token(self.statement),
                        "prediction": _norm_token(self.prediction),
                        "test": _norm_token(self.falsifiable_test),
                        "baseline": _norm_token(self.baseline_control),
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:12]
            self.hypothesis_id = f"hyp-{digest}"
        else:
            _check_id(self.hypothesis_id, "hypothesis_id")

    @classmethod
    def from_dict(cls, raw: HypothesisProposal | dict[str, Any]) -> HypothesisProposal:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise TypeError("HypothesisProposal must be a dict")
        data = dict(raw)
        data["budget_limit"] = BudgetLimit.from_dict(data["budget_limit"])
        data["prior_art_refs"] = _parse_evidence_refs(data.get("prior_art_refs"))
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _new_ledger(project_id: str) -> dict[str, Any]:
    return {
        "schema_version": CONFLICT_LEDGER_SCHEMA_VERSION,
        "project_id": project_id,
        "revision": 0,
        "updated_at": _now_iso(),
        "conflicts": {},
        "idempotency_index": {},
    }


def _load_ledger_unlocked(path: Path, project_id: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != CONFLICT_LEDGER_SCHEMA_VERSION
        or data.get("project_id") != project_id
        or not isinstance(data.get("conflicts"), dict)
        or not isinstance(data.get("idempotency_index"), dict)
    ):
        raise ValueError("Unsupported conflict ledger schema or mismatched project ID")
    return data


def _write_ledger(path: Path, ledger: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(ledger, ensure_ascii=False, allow_nan=False, indent=2),
    )


def _make_decision_id(conflict_id: str, idempotency_key: str, choice: str) -> str:
    digest = sha256(
        f"{conflict_id}|{idempotency_key}|{choice}".encode()
    ).hexdigest()[:12]
    return f"dec-{digest}"


def _find_mandatory_violations(
    conflict: ConflictDescriptor,
    adaptation: AdaptationProposal,
    specs: list[MethodSpec],
) -> list[dict[str, Any]]:
    """Return every mandatory constraint violated by `adaptation`, if any."""
    violations: list[dict[str, Any]] = []
    if not adaptation.preserves_mandatory_requirements:
        violations.append(
            {
                "kind": "adaptation_declares_mandatory_break",
                "message": "Adaptation explicitly reports it does not preserve mandatory requirements.",
            }
        )

    for label, req in (
        ("requirement_a", conflict.requirement_a),
        ("requirement_b", conflict.requirement_b),
    ):
        if req.timing_mandatory:
            violations.append(
                {
                    "kind": "timing_mandatory_conflict",
                    "side": label,
                    "method_id": req.method_id,
                    "region": req.region,
                    "step": req.step,
                    "message": (
                        f"Conflicting {label} on '{req.method_id}'"
                        + (f" (region '{req.region}')" if req.region else "")
                        + " marks timing as mandatory; adaptation cannot alter it."
                    ),
                }
            )

    by_id = {m.method_id: m for m in specs}
    for adj in adaptation.adjustments:
        spec = by_id.get(adj.method_id)
        if spec is None:
            continue
        for wr in spec.weight_regions:
            if _norm_token(wr.region) != _norm_token(adj.region):
                continue
            wr_step = _norm_token(wr.step or spec.training_step)
            if wr_step == _norm_token(adj.from_step) and wr.timing_mandatory:
                violations.append(
                    {
                        "kind": "weight_region_timing_mandatory",
                        "method_id": adj.method_id,
                        "region": wr.region,
                        "step": wr.step or spec.training_step,
                        "message": (
                            f"Weight region '{wr.region}' on '{adj.method_id}' at "
                            f"'{wr.step or spec.training_step}' has timing_mandatory=True."
                        ),
                    }
                )

    if adaptation.modified_methods is not None:
        mod_by_id = {m.method_id: m for m in adaptation.modified_methods}
        for mid, orig in by_id.items():
            cand = mod_by_id.get(mid)
            if cand is None:
                continue
            orig_mand = sorted(
                (
                    _norm_token(wr.region),
                    _effective_access(wr.access),
                    _norm_token(wr.step or orig.training_step),
                )
                for wr in orig.weight_regions
                if wr.timing_mandatory
            )
            cand_mand = sorted(
                (
                    _norm_token(wr.region),
                    _effective_access(wr.access),
                    _norm_token(wr.step or cand.training_step),
                )
                for wr in cand.weight_regions
                if wr.timing_mandatory
            )
            # Every mandatory region access from original must remain unchanged.
            for req_tuple in orig_mand:
                if req_tuple not in cand_mand:
                    # Also check if kept with timing_mandatory=False (still altered/dropped).
                    cand_any = {
                        (
                            _norm_token(wr.region),
                            _effective_access(wr.access),
                            _norm_token(wr.step or cand.training_step),
                        )
                        for wr in cand.weight_regions
                    }
                    if req_tuple not in cand_any:
                        violations.append(
                            {
                                "kind": "modified_method_breaks_mandatory_timing",
                                "method_id": mid,
                                "region": req_tuple[0],
                                "access": req_tuple[1],
                                "step": req_tuple[2],
                                "message": (
                                    f"modified_methods altered or removed mandatory timing "
                                    f"for '{mid}' on '{req_tuple[0]}' at '{req_tuple[2]}'."
                                ),
                            }
                        )
                    else:
                        violations.append(
                            {
                                "kind": "modified_method_downgraded_mandatory_flag",
                                "method_id": mid,
                                "region": req_tuple[0],
                                "step": req_tuple[2],
                                "message": (
                                    f"modified_methods cleared timing_mandatory flag for '{mid}' "
                                    f"on '{req_tuple[0]}' at '{req_tuple[2]}'."
                                ),
                            }
                        )
    return violations


def _apply_adaptation_to_methods(
    specs: list[MethodSpec],
    adaptation: AdaptationProposal,
) -> list[MethodSpec]:
    if adaptation.modified_methods is not None:
        orig_ids = {m.method_id for m in specs}
        mod_ids = {m.method_id for m in adaptation.modified_methods}
        missing = sorted(orig_ids - mod_ids)
        if missing:
            raise ValueError(
                f"modified_methods must cover the full group; missing: {', '.join(missing)}"
            )
        return [MethodSpec.from_dict(copy.deepcopy(m.to_dict())) for m in adaptation.modified_methods]

    if not adaptation.adjustments:
        raise ValueError(
            "AdaptationProposal must supply either 'adjustments' or 'modified_methods'"
        )

    cloned = [MethodSpec.from_dict(copy.deepcopy(m.to_dict())) for m in specs]
    by_id = {m.method_id: m for m in cloned}
    for adj in adaptation.adjustments:
        spec = by_id.get(adj.method_id)
        if spec is None:
            raise ValueError(f"Adjustment targets unknown group method '{adj.method_id}'")
        matched = False
        for wr in spec.weight_regions:
            if _norm_token(wr.region) != _norm_token(adj.region):
                continue
            wr_step = _norm_token(wr.step or spec.training_step)
            if wr_step == _norm_token(adj.from_step):
                wr.step = adj.to_step
                if adj.new_access is not None:
                    wr.access = adj.new_access
                matched = True
        if not matched:
            raise ValueError(
                f"Adjustment for '{adj.method_id}' region '{adj.region}' at "
                f"'{adj.from_step}' matched no weight region in the group"
            )
    return cloned


def _evaluate_full_group(
    adjusted_methods: list[MethodSpec],
    constraints: ProjectConstraints | dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = (
        ProjectConstraints.from_dict(copy.deepcopy(constraints.to_dict()))
        if isinstance(constraints, ProjectConstraints)
        else ProjectConstraints.from_dict(copy.deepcopy(constraints))
    )
    if len(adjusted_methods) > 8:
        raise ValueError("Full-group compatibility check supports at most 8 methods")
    cfg.max_subset_size = max(cfg.max_subset_size, len(adjusted_methods))
    # Ensure full group is never dropped by max_groups during verification.
    total_combos = sum(
        math.comb(len(adjusted_methods), k)
        for k in range(1, len(adjusted_methods) + 1)
    )
    if cfg.max_groups < total_combos:
        cfg.max_groups = min(512, total_combos)
    report = analyze_method_compatibility(adjusted_methods, cfg)
    target = sorted(m.method_id for m in adjusted_methods)
    for grp in report["groups"]:
        if grp["methods"] == target:
            return report, grp
    raise RuntimeError(f"Full-group entry {target} missing from compatibility report")


def _build_mode_a_payload(conflict: ConflictDescriptor) -> dict[str, Any]:
    return {
        "conflicting_requirements": [
            conflict.requirement_a.to_dict(),
            conflict.requirement_b.to_dict(),
        ],
        "condition": conflict.condition,
        "change_needed": conflict.change_needed,
        "source_locations": {
            "requirement_a": [asdict(e) for e in conflict.requirement_a.evidence_refs],
            "requirement_b": [asdict(e) for e in conflict.requirement_b.evidence_refs],
        },
        "halted_group": conflict.group_id,
        "preserved_approved_groups": list(conflict.independent_approved_groups),
        "auto_transition_allowed": False,
        "auto_transition_note": (
            "Stays halted across waits, actor/agent switches, and newly ingested papers "
            "until the user explicitly selects B or C."
        ),
    }


def _evaluate_mode_b(
    conflict: ConflictDescriptor,
    adaptation: AdaptationProposal,
    group_methods: list[MethodSpec | dict[str, Any]],
    constraints: ProjectConstraints | dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    specs = [
        m if isinstance(m, MethodSpec) else MethodSpec.from_dict(m)
        for m in group_methods
    ]
    if not specs:
        raise ValueError("group_methods must be non-empty for Mode B verification")
    spec_ids = {m.method_id for m in specs}
    missing_conflict_members = sorted(set(conflict.methods) - spec_ids)
    if missing_conflict_members:
        raise ValueError(
            "group_methods must include all methods of the conflicting group; missing: "
            + ", ".join(missing_conflict_members)
        )

    violations = _find_mandatory_violations(conflict, adaptation, specs)
    if violations:
        return (
            "adaptation_rejected_mandatory_constraint",
            {
                "adaptation": adaptation.to_dict(),
                "mandatory_violations": violations,
                "compatibility_verdict": "blocked_mandatory_constraint",
                "auto_escalate_to_c": False,
                "halted_group": conflict.group_id,
                "preserved_approved_groups": list(conflict.independent_approved_groups),
            },
        )

    adjusted = _apply_adaptation_to_methods(specs, adaptation)
    report, full_group = _evaluate_full_group(adjusted, constraints)
    verdict = full_group["verdict"]
    accepted = verdict in _VALID_ACCEPTED_VERDICTS
    status = "adaptation_accepted" if accepted else "adaptation_rejected_incompatible"
    payload = {
        "adaptation": adaptation.to_dict(),
        "adjusted_methods": [m.to_dict() for m in adjusted],
        "compatibility_verdict": verdict,
        "full_group_check": full_group,
        "summary": report["summary"],
        "auto_escalate_to_c": False,
        "halted_group": None if accepted else conflict.group_id,
        "preserved_approved_groups": list(conflict.independent_approved_groups),
    }
    return status, payload


def _build_mode_c_payload(
    conflict: ConflictDescriptor,
    proposal: HypothesisProposal,
) -> dict[str, Any]:
    return {
        "handoff_target": "DF-140",
        "handoff_status": "pending_df140",
        "is_invention": False,
        "requires_prior_art_check": True,
        "proposal": proposal.to_dict(),
        "halted_group": conflict.group_id,
        "preserved_approved_groups": list(conflict.independent_approved_groups),
    }


def _check_budget_exhausted(
    usage: dict[str, Any], limit: dict[str, Any]
) -> list[str]:
    breaches: list[str] = []
    max_cost = limit.get("max_cost_usd")
    if max_cost is not None and usage["spent_cost_usd"] >= max_cost:
        breaches.append(
            f"cost_usd {usage['spent_cost_usd']} reached limit {max_cost}"
        )
    max_minutes = limit.get("max_minutes")
    if max_minutes is not None and usage["spent_minutes"] >= max_minutes:
        breaches.append(
            f"minutes {usage['spent_minutes']} reached limit {max_minutes}"
        )
    max_runs = limit.get("max_runs")
    if max_runs is not None and usage["runs_used"] >= max_runs:
        breaches.append(f"runs {usage['runs_used']} reached limit {max_runs}")
    max_vram = limit.get("max_vram_gb")
    if max_vram is not None and usage["peak_vram_gb"] > max_vram:
        breaches.append(
            f"peak_vram_gb {usage['peak_vram_gb']} exceeded limit {max_vram}"
        )
    return breaches


def load_conflict_ledger(
    workspace_root: Path | str, project_id: str
) -> dict[str, Any]:
    """Load the persisted conflict resolution ledger for `project_id`."""
    pid = _check_id(project_id, "project ID")
    path = _ledger_path(Path(workspace_root), pid)
    if not path.exists():
        raise FileNotFoundError(f"Unknown conflict ledger: {pid}")
    return _load_ledger_unlocked(path, pid)


def resolve_conflict(
    workspace_root: Path | str,
    project_id: str,
    *,
    conflict_id: str,
    choice: str,
    actor: str,
    rationale: str,
    idempotency_key: str,
    conflict: ConflictDescriptor | dict[str, Any] | None = None,
    group_methods: list[MethodSpec | dict[str, Any]] | None = None,
    constraints: ProjectConstraints | dict[str, Any] | None = None,
    adaptation: AdaptationProposal | dict[str, Any] | None = None,
    hypothesis: HypothesisProposal | dict[str, Any] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Atomically record an explicit A / B / C conflict resolution decision.

    Replaying the same `idempotency_key` for the same conflict and choice returns
    the exact prior decision record without duplicating entries or bumping revision.
    """
    pid = _check_id(project_id, "project ID")
    cid = _check_id(conflict_id, "conflict_id")
    choice_code, mode_name = _normalize_choice(choice)
    actor_clean = _require_text(actor, "actor")
    rationale_clean = _require_text(rationale, "rationale")
    idem_key = _require_text(idempotency_key, "idempotency_key")

    root = Path(workspace_root).resolve()
    path = _ledger_path(root, pid)
    lock_path = _ledger_path(root, pid, ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with LocalFileLock(lock_path, timeout=10):
        ledger = _load_ledger_unlocked(path, pid) if path.exists() else _new_ledger(pid)

        # Idempotent replay runs BEFORE expected_revision check so retries succeed cleanly.
        prior_ref = ledger["idempotency_index"].get(idem_key)
        if prior_ref is not None:
            prior_entry_box = ledger["conflicts"].get(prior_ref["conflict_id"])
            if prior_entry_box is not None:
                for rec in prior_entry_box.get("history", []):
                    if rec.get("decision_id") == prior_ref["decision_id"]:
                        if (
                            rec["conflict_id"] != cid
                            or rec["choice"] != choice_code
                        ):
                            raise ValueError(
                                f"idempotency_key '{idem_key}' was already used for "
                                f"conflict='{rec['conflict_id']}', choice='{rec['choice']}'"
                            )
                        return copy.deepcopy(rec)

        current_rev = int(ledger.get("revision", 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )

        existing_box = ledger["conflicts"].get(cid)
        if existing_box is not None:
            descriptor = ConflictDescriptor.from_dict(existing_box["conflict"])
            previous_status = existing_box["status"]
        else:
            if conflict is None:
                raise ValueError(
                    f"Unknown conflict_id '{cid}': provide 'conflict' descriptor to register it"
                )
            descriptor = ConflictDescriptor.from_dict(conflict)
            if descriptor.conflict_id != cid:
                raise ValueError(
                    f"conflict.conflict_id '{descriptor.conflict_id}' does not match '{cid}'"
                )
            previous_status = "unresolved"

        if choice_code == "A":
            resulting_status = "halted"
            payload = _build_mode_a_payload(descriptor)
            halted_groups = [descriptor.group_id]
            proposal_ref = existing_box.get("proposal_ref") if existing_box else None
            budget_usage = existing_box.get("budget_usage") if existing_box else None
        elif choice_code == "B":
            if adaptation is None:
                raise ValueError("Mode B requires 'adaptation'")
            if group_methods is None:
                raise ValueError("Mode B requires 'group_methods' for full-group verification")
            adapt_obj = AdaptationProposal.from_dict(adaptation)
            resulting_status, payload = _evaluate_mode_b(
                descriptor, adapt_obj, group_methods, constraints
            )
            halted_groups = (
                [] if resulting_status == "adaptation_accepted" else [descriptor.group_id]
            )
            proposal_ref = existing_box.get("proposal_ref") if existing_box else None
            budget_usage = existing_box.get("budget_usage") if existing_box else None
        else:
            if hypothesis is None:
                raise ValueError("Mode C requires 'hypothesis'")
            hyp_obj = HypothesisProposal.from_dict(hypothesis)
            resulting_status = "pending_df140"
            payload = _build_mode_c_payload(descriptor, hyp_obj)
            halted_groups = [descriptor.group_id]
            proposal_ref = hyp_obj.hypothesis_id
            budget_usage = {
                "spent_cost_usd": 0.0,
                "spent_minutes": 0.0,
                "runs_used": 0,
                "peak_vram_gb": 0.0,
                "budget_limit": hyp_obj.budget_limit.to_dict(),
                "exhausted": False,
                "breaches": [],
            }

        decision_id = _make_decision_id(cid, idem_key, choice_code)
        now = _now_iso()
        new_rev = current_rev + 1
        decision: dict[str, Any] = {
            "decision_id": decision_id,
            "idempotency_key": idem_key,
            "conflict_id": cid,
            "group_id": descriptor.group_id,
            "plan_revision": descriptor.plan_revision,
            "ledger_revision": new_rev,
            "choice": choice_code,
            "mode": mode_name,
            "actor": actor_clean,
            "rationale": rationale_clean,
            "recorded_at": now,
            "previous_status": previous_status,
            "status": resulting_status,
            "halted_groups": halted_groups,
            "preserved_approved_groups": list(descriptor.independent_approved_groups),
            "original_conflict": copy.deepcopy(descriptor.original_snapshot),
            "payload": payload,
        }

        if existing_box is None:
            existing_box = {
                "conflict": descriptor.to_dict(),
                "status": resulting_status,
                "active_choice": choice_code,
                "active_mode": mode_name,
                "halted_groups": halted_groups,
                "preserved_approved_groups": list(descriptor.independent_approved_groups),
                "latest_decision_id": decision_id,
                "proposal_ref": proposal_ref,
                "budget_usage": budget_usage,
                "history": [],
                "branches": [],
            }
            ledger["conflicts"][cid] = existing_box
        else:
            existing_box["status"] = resulting_status
            existing_box["active_choice"] = choice_code
            existing_box["active_mode"] = mode_name
            existing_box["halted_groups"] = halted_groups
            existing_box["preserved_approved_groups"] = list(
                descriptor.independent_approved_groups
            )
            existing_box["latest_decision_id"] = decision_id
            existing_box["proposal_ref"] = proposal_ref
            existing_box["budget_usage"] = budget_usage

        existing_box["history"].append(copy.deepcopy(decision))
        existing_box["branches"].append(
            {
                "branch_id": f"branch-{choice_code.lower()}-{decision_id[4:]}",
                "decision_id": decision_id,
                "choice": choice_code,
                "mode": mode_name,
                "actor": actor_clean,
                "outcome": resulting_status,
                "rationale": rationale_clean,
                "recorded_at": now,
            }
        )
        ledger["idempotency_index"][idem_key] = {
            "conflict_id": cid,
            "decision_id": decision_id,
        }
        ledger["revision"] = new_rev
        ledger["updated_at"] = now
        _write_ledger(path, ledger)

    return decision


def explain_and_halt(
    workspace_root: Path | str,
    project_id: str,
    *,
    conflict: ConflictDescriptor | dict[str, Any],
    actor: str,
    rationale: str,
    idempotency_key: str,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Mode A convenience wrapper: explain the conflict and halt only the blocked group."""
    desc = ConflictDescriptor.from_dict(conflict)
    return resolve_conflict(
        workspace_root,
        project_id,
        conflict_id=desc.conflict_id,
        choice="A",
        actor=actor,
        rationale=rationale,
        idempotency_key=idempotency_key,
        conflict=desc,
        expected_revision=expected_revision,
    )


def adapt_known_method(
    workspace_root: Path | str,
    project_id: str,
    *,
    conflict_id: str,
    adaptation: AdaptationProposal | dict[str, Any],
    group_methods: list[MethodSpec | dict[str, Any]],
    actor: str,
    rationale: str,
    idempotency_key: str,
    conflict: ConflictDescriptor | dict[str, Any] | None = None,
    constraints: ProjectConstraints | dict[str, Any] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Mode B convenience wrapper: verify mandatory timing and full-group compatibility."""
    return resolve_conflict(
        workspace_root,
        project_id,
        conflict_id=conflict_id,
        choice="B",
        actor=actor,
        rationale=rationale,
        idempotency_key=idempotency_key,
        conflict=conflict,
        group_methods=group_methods,
        constraints=constraints,
        adaptation=adaptation,
        expected_revision=expected_revision,
    )


def explore_new_hypothesis(
    workspace_root: Path | str,
    project_id: str,
    *,
    conflict_id: str,
    hypothesis: HypothesisProposal | dict[str, Any],
    actor: str,
    rationale: str,
    idempotency_key: str,
    conflict: ConflictDescriptor | dict[str, Any] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Mode C convenience wrapper: queue a falsifiable hypothesis proposal for DF-140."""
    return resolve_conflict(
        workspace_root,
        project_id,
        conflict_id=conflict_id,
        choice="C",
        actor=actor,
        rationale=rationale,
        idempotency_key=idempotency_key,
        conflict=conflict,
        hypothesis=hypothesis,
        expected_revision=expected_revision,
    )


def resume_halted_check(
    workspace_root: Path | str,
    project_id: str,
    *,
    conflict_id: str,
    actor: str,
    event: str = "agent_switch",
) -> dict[str, Any]:
    """Read-only check proving wait/agent-switch/new-paper never auto-transitions A."""
    cid = _check_id(conflict_id, "conflict_id")
    actor_clean = _require_text(actor, "actor")
    if event not in {"wait", "agent_switch", "new_paper"}:
        raise ValueError(f"Unsupported event '{event}'")
    ledger = load_conflict_ledger(workspace_root, project_id)
    box = ledger["conflicts"].get(cid)
    if box is None:
        raise KeyError(f"Unknown conflict_id: {cid}")
    return {
        "conflict_id": cid,
        "status": box["status"],
        "active_choice": box["active_choice"],
        "active_mode": box["active_mode"],
        "halted_groups": list(box["halted_groups"]),
        "preserved_approved_groups": list(box["preserved_approved_groups"]),
        "event": event,
        "actor_observed": actor_clean,
        "auto_transitioned": False,
        "original_conflict": copy.deepcopy(box["conflict"]["original_snapshot"]),
        "ledger_revision": ledger["revision"],
    }


def record_hypothesis_usage(
    workspace_root: Path | str,
    project_id: str,
    *,
    conflict_id: str,
    actor: str,
    idempotency_key: str,
    cost_usd: float = 0.0,
    minutes: float = 0.0,
    runs: int = 0,
    peak_vram_gb: float = 0.0,
    outcome_note: str = "",
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Track Mode C hypothesis resource usage and stop cleanly on `budget_exhausted`."""
    pid = _check_id(project_id, "project ID")
    cid = _check_id(conflict_id, "conflict_id")
    actor_clean = _require_text(actor, "actor")
    idem_key = _require_text(idempotency_key, "idempotency_key")
    cost_val = _optional_nonneg_float(cost_usd, "cost_usd")
    min_val = _optional_nonneg_float(minutes, "minutes")
    vram_val = _optional_nonneg_float(peak_vram_gb, "peak_vram_gb")
    if type(runs) is not int or runs < 0:
        raise ValueError("runs must be a non-negative integer")
    assert cost_val is not None and min_val is not None and vram_val is not None

    root = Path(workspace_root).resolve()
    path = _ledger_path(root, pid)
    lock_path = _ledger_path(root, pid, ".lock")
    with LocalFileLock(lock_path, timeout=10):
        if not path.exists():
            raise FileNotFoundError(f"Unknown conflict ledger: {pid}")
        ledger = _load_ledger_unlocked(path, pid)

        prior_ref = ledger["idempotency_index"].get(idem_key)
        if prior_ref is not None:
            box = ledger["conflicts"].get(prior_ref["conflict_id"])
            if box is not None:
                for br in box.get("branches", []):
                    if br.get("branch_id") == prior_ref["decision_id"]:
                        if prior_ref["conflict_id"] != cid:
                            raise ValueError(
                                f"idempotency_key '{idem_key}' already used on another conflict"
                            )
                        return copy.deepcopy(br)

        current_rev = int(ledger.get("revision", 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )

        box = ledger["conflicts"].get(cid)
        if box is None:
            raise KeyError(f"Unknown conflict_id: {cid}")
        if box.get("active_choice") != "C" or box.get("budget_usage") is None:
            raise ValueError(f"Conflict '{cid}' has no active Mode C hypothesis budget")

        usage = dict(box["budget_usage"])
        if usage.get("exhausted"):
            raise ValueError(
                f"Hypothesis budget for '{cid}' is already exhausted; stop cleanly"
            )

        usage["spent_cost_usd"] = round(usage["spent_cost_usd"] + cost_val, 6)
        usage["spent_minutes"] = round(usage["spent_minutes"] + min_val, 6)
        usage["runs_used"] = int(usage["runs_used"]) + runs
        usage["peak_vram_gb"] = max(usage["peak_vram_gb"], vram_val)

        breaches = _check_budget_exhausted(usage, usage["budget_limit"])
        exhausted = bool(breaches)
        usage["exhausted"] = exhausted
        usage["breaches"] = breaches

        new_rev = current_rev + 1
        now = _now_iso()
        branch_id = "branch-c-" + sha256(
            f"{cid}|{idem_key}|usage".encode()
        ).hexdigest()[:12]
        record = {
            "branch_id": branch_id,
            "idempotency_key": idem_key,
            "conflict_id": cid,
            "proposal_ref": box.get("proposal_ref"),
            "choice": "C",
            "mode": MODE_C,
            "actor": actor_clean,
            "outcome": "budget_exhausted" if exhausted else "within_budget",
            "budget_usage": copy.deepcopy(usage),
            "stop_reason": "; ".join(breaches) if exhausted else "",
            "rationale": outcome_note or ("Budget exhausted; halted cleanly." if exhausted else "Budget updated."),
            "ledger_revision": new_rev,
            "recorded_at": now,
        }

        box["budget_usage"] = usage
        if exhausted:
            box["status"] = "budget_exhausted"
            box["halted_groups"] = [box["conflict"]["group_id"]]
        box["branches"].append(copy.deepcopy(record))
        ledger["idempotency_index"][idem_key] = {
            "conflict_id": cid,
            "decision_id": branch_id,
        }
        ledger["revision"] = new_rev
        ledger["updated_at"] = now
        _write_ledger(path, ledger)

    return record


def record_branch_outcome(
    workspace_root: Path | str,
    project_id: str,
    *,
    conflict_id: str,
    branch_id: str,
    outcome: str,
    actor: str,
    rationale: str,
    idempotency_key: str,
    evidence_refs: list[EvidenceRef | dict[str, Any]] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Append an immutable outcome note to a conflict branch without altering history."""
    pid = _check_id(project_id, "project ID")
    cid = _check_id(conflict_id, "conflict_id")
    bid = _check_id(branch_id, "branch_id")
    outcome_clean = _require_text(outcome, "outcome")
    actor_clean = _require_text(actor, "actor")
    rationale_clean = _require_text(rationale, "rationale")
    idem_key = _require_text(idempotency_key, "idempotency_key")
    ev_list = [e.to_dict() if hasattr(e, "to_dict") else asdict(e) for e in _parse_evidence_refs(evidence_refs)]

    root = Path(workspace_root).resolve()
    path = _ledger_path(root, pid)
    lock_path = _ledger_path(root, pid, ".lock")
    with LocalFileLock(lock_path, timeout=10):
        if not path.exists():
            raise FileNotFoundError(f"Unknown conflict ledger: {pid}")
        ledger = _load_ledger_unlocked(path, pid)

        prior_ref = ledger["idempotency_index"].get(idem_key)
        if prior_ref is not None:
            box = ledger["conflicts"].get(prior_ref["conflict_id"])
            if box is not None:
                for br in box.get("branches", []):
                    if br.get("branch_id") == prior_ref["decision_id"]:
                        if prior_ref["conflict_id"] != cid:
                            raise ValueError(
                                f"idempotency_key '{idem_key}' already used on another conflict"
                            )
                        return copy.deepcopy(br)

        current_rev = int(ledger.get("revision", 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )

        box = ledger["conflicts"].get(cid)
        if box is None:
            raise KeyError(f"Unknown conflict_id: {cid}")

        new_rev = current_rev + 1
        record = {
            "branch_id": bid,
            "idempotency_key": idem_key,
            "conflict_id": cid,
            "choice": box["active_choice"],
            "mode": box["active_mode"],
            "actor": actor_clean,
            "outcome": outcome_clean,
            "rationale": rationale_clean,
            "evidence_refs": ev_list,
            "ledger_revision": new_rev,
            "recorded_at": _now_iso(),
        }
        box["branches"].append(copy.deepcopy(record))
        ledger["idempotency_index"][idem_key] = {
            "conflict_id": cid,
            "decision_id": bid,
        }
        ledger["revision"] = new_rev
        ledger["updated_at"] = record["recorded_at"]
        _write_ledger(path, ledger)

    return record


def resolve_continue_intent(
    conflict: ConflictDescriptor | dict[str, Any],
    *,
    candidate_adaptation: AdaptationProposal | dict[str, Any] | None = None,
    group_methods: list[MethodSpec | dict[str, Any]] | None = None,
    constraints: ProjectConstraints | dict[str, Any] | None = None,
    user_explicitly_selected_c: bool = False,
    requested_budget_increase: bool = False,
    requested_permission_escalation: bool = False,
    previous_b_failed: bool = False,
) -> dict[str, Any]:
    """Proposed convention for `"continue"` (read-only, fail-closed).

    Rules:
    - Never escalates permissions or increases budget.
    - A failed B never automatically authorizes C.
    - Prefers B only when it preserves all mandatory requirements (and passes
      full-group compatibility if `group_methods` is supplied).
    - When only C remains and intent is unclear, returns
      `needs_user_confirmation=True` instead of opening C.
    """
    descriptor = ConflictDescriptor.from_dict(conflict)
    if requested_permission_escalation:
        return {
            "action": "denied",
            "recommended_choice": None,
            "needs_user_confirmation": True,
            "auto_authorized_c": False,
            "escalated_permissions": False,
            "increased_budget": False,
            "reason": "continue_cannot_escalate_permissions",
        }
    if requested_budget_increase:
        return {
            "action": "denied",
            "recommended_choice": None,
            "needs_user_confirmation": True,
            "auto_authorized_c": False,
            "escalated_permissions": False,
            "increased_budget": False,
            "reason": "continue_cannot_increase_budget",
        }
    if previous_b_failed and not user_explicitly_selected_c:
        return {
            "action": "ask_user",
            "recommended_choice": None,
            "needs_user_confirmation": True,
            "auto_authorized_c": False,
            "escalated_permissions": False,
            "increased_budget": False,
            "reason": "failed_b_does_not_authorize_c",
        }

    b_rejection_reason: str | None = None
    if candidate_adaptation is not None and not previous_b_failed:
        adapt_obj = AdaptationProposal.from_dict(candidate_adaptation)
        if group_methods is not None:
            status, payload = _evaluate_mode_b(
                descriptor, adapt_obj, group_methods, constraints
            )
            if status == "adaptation_accepted":
                return {
                    "action": "propose_b",
                    "recommended_choice": "B",
                    "needs_user_confirmation": False,
                    "auto_authorized_c": False,
                    "escalated_permissions": False,
                    "increased_budget": False,
                    "compatibility_verdict": payload["compatibility_verdict"],
                    "reason": "valid_mandatory_preserving_adaptation_available",
                }
            b_rejection_reason = status
        else:
            violations = _find_mandatory_violations(descriptor, adapt_obj, [])
            if not violations:
                return {
                    "action": "propose_b",
                    "recommended_choice": "B",
                    "needs_user_confirmation": False,
                    "auto_authorized_c": False,
                    "escalated_permissions": False,
                    "increased_budget": False,
                    "compatibility_verdict": "not_checked_no_group_methods",
                    "reason": "valid_mandatory_preserving_adaptation_available",
                }
            b_rejection_reason = "adaptation_rejected_mandatory_constraint"

    if user_explicitly_selected_c:
        return {
            "action": "proceed_c",
            "recommended_choice": "C",
            "needs_user_confirmation": False,
            "auto_authorized_c": False,
            "escalated_permissions": False,
            "increased_budget": False,
            "reason": "user_explicitly_selected_c",
        }

    return {
        "action": "ask_user",
        "recommended_choice": "C",
        "needs_user_confirmation": True,
        "auto_authorized_c": False,
        "escalated_permissions": False,
        "increased_budget": False,
        "reason": b_rejection_reason or "only_c_remains_intent_unclear",
    }
