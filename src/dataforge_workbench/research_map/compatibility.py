"""Method-level compatibility planning for Paper2Exec batches (DF-153).

Offline-only and deterministic:
- Distinguishes author-explicit, agent-inferred, and user-proposed claims.
- Reuses `decisions.py` AST-allowlisted constraint checks (never executes paper code).
- Detects pairwise direct conflicts, dependency cycles, duplicate methods,
  sequential compatibility, missing architecture components, and higher-order
  (e.g., 3-way) resource budget violations with minimal failing subsets.
- Never turns missing evidence or agent guesses into hard impossibilities.
- Supports bounded prioritized search, user constraint edits, and selective
  source-change invalidation (dependent items turn `stale`; independent stay valid).
"""

from __future__ import annotations

import itertools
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
from .decisions import (
    DecisionUnit,
    safe_eval_constraint,
    validate_decision_selection,
)
from .decisions import (
    _parse as _parse_constraint_expr,
)
from .schema import workspace_path
from .store import RevisionConflictError

COMPATIBILITY_SCHEMA_VERSION = "1.0"
_SAFE_ID_RE = re.compile(r"[\w-][\w.-]*")
_VALID_PROVENANCE = frozenset({"author_explicit", "agent_inferred", "user_proposed"})
_VALID_ACCESS = frozenset({"read", "write", "update", "freeze"})
_VALID_MEASUREMENT_STATUS = frozenset({"estimated", "measured", "unknown"})
_PROVENANCE_SCORE = {"author_explicit": 3, "user_proposed": 2, "agent_inferred": 1}
_DEFAULT_MAX_GROUPS = 32
_DEFAULT_MAX_SUBSET_SIZE = 4


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _check_id(value: str, label: str = "ID") -> str:
    if (
        not isinstance(value, str)
        or not _SAFE_ID_RE.fullmatch(value)
        or ".." in value
    ):
        raise ValueError(f"Invalid {label}")
    return value


def _norm_token(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _safe_identifier(method_id: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", method_id)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"m_{cleaned}"
    return cleaned


def _optional_nonneg_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return float(value)


def _step_order_key(step: str) -> tuple[int, str]:
    norm = _norm_token(step)
    match = re.search(r"(\d+)", norm)
    if match:
        return (int(match.group(1)), norm)
    return (10**9, norm)


def _compatibility_dir(workspace_root: Path) -> Path:
    root = Path(workspace_root).resolve()
    directory = root / "research_map" / "compatibility"
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError("Symlink in compatibility directory")
    return workspace_path(directory, root)


def _compatibility_path(
    workspace_root: Path, project_id: str, suffix: str = ".json"
) -> Path:
    pid = _check_id(project_id, "project ID")
    root = Path(workspace_root).resolve()
    target = _compatibility_dir(root) / f"{pid}{suffix}"
    if target.is_symlink():
        raise ValueError("Symlink in compatibility file path")
    return workspace_path(target, root)


@dataclass
class EvidenceRef:
    location: str
    summary: str = ""
    evidence_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.location, str) or not self.location.strip():
            raise ValueError("EvidenceRef.location must be non-empty")


@dataclass
class WeightRegionAccess:
    region: str
    access: str
    step: str = ""
    timing_mandatory: bool = True
    provenance: str = "author_explicit"

    def __post_init__(self) -> None:
        if not isinstance(self.region, str) or not self.region.strip():
            raise ValueError("WeightRegionAccess.region must be non-empty")
        if self.access not in _VALID_ACCESS:
            raise ValueError(f"Invalid weight access: {self.access}")
        if self.provenance not in _VALID_PROVENANCE:
            raise ValueError(f"Invalid provenance: {self.provenance}")
        if type(self.timing_mandatory) is not bool:
            raise ValueError("timing_mandatory must be a boolean")


@dataclass
class ResourceEstimate:
    vram_gb: float | None = None
    ram_gb: float | None = None
    disk_gb: float | None = None
    estimated_minutes: float | None = None
    measurement_status: str = "unknown"

    def __post_init__(self) -> None:
        self.vram_gb = _optional_nonneg_float(self.vram_gb, "vram_gb")
        self.ram_gb = _optional_nonneg_float(self.ram_gb, "ram_gb")
        self.disk_gb = _optional_nonneg_float(self.disk_gb, "disk_gb")
        self.estimated_minutes = _optional_nonneg_float(
            self.estimated_minutes, "estimated_minutes"
        )
        if self.measurement_status not in _VALID_MEASUREMENT_STATUS:
            raise ValueError(f"Invalid measurement_status: {self.measurement_status}")


@dataclass
class MethodSpec:
    method_id: str
    item_id: str
    paper_id: str
    purpose: str
    provenance: str = "author_explicit"
    source_version: int = 1
    source_sha256: str = ""
    evidence_refs: list[EvidenceRef] = field(default_factory=list)
    assumptions: list[dict[str, Any]] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    architecture_family: str = ""
    required_components: list[str] = field(default_factory=list)
    weight_regions: list[WeightRegionAccess] = field(default_factory=list)
    training_step: str = ""
    depends_on: list[str] = field(default_factory=list)
    resource_estimate: ResourceEstimate = field(default_factory=ResourceEstimate)
    evaluation_criteria: list[str] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)
    goal_tags: list[str] = field(default_factory=list)
    stale: bool = False
    invalidated_reason: str | None = None

    def __post_init__(self) -> None:
        _check_id(self.method_id, "method_id")
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("MethodSpec.item_id must be non-empty")
        if not isinstance(self.paper_id, str) or not self.paper_id.strip():
            raise ValueError("MethodSpec.paper_id must be non-empty")
        if not isinstance(self.purpose, str) or not self.purpose.strip():
            raise ValueError("MethodSpec.purpose must be non-empty")
        if self.provenance not in _VALID_PROVENANCE:
            raise ValueError(f"Invalid MethodSpec.provenance: {self.provenance}")
        if type(self.source_version) is not int or self.source_version < 1:
            raise ValueError("source_version must be a positive integer")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MethodSpec:
        if not isinstance(raw, dict):
            raise TypeError("MethodSpec must be a dict")
        data = dict(raw)
        arch = data.pop("architecture", None)
        if isinstance(arch, dict):
            data.setdefault("architecture_family", str(arch.get("family") or ""))
            data.setdefault(
                "required_components", list(arch.get("required_components") or [])
            )
        data["evidence_refs"] = [
            e if isinstance(e, EvidenceRef) else EvidenceRef(**e)
            for e in (data.get("evidence_refs") or [])
        ]
        data["weight_regions"] = [
            w if isinstance(w, WeightRegionAccess) else WeightRegionAccess(**w)
            for w in (data.get("weight_regions") or [])
        ]
        res = data.get("resource_estimate")
        if res is None:
            data["resource_estimate"] = ResourceEstimate()
        elif isinstance(res, dict):
            data["resource_estimate"] = ResourceEstimate(**res)
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProjectConstraints:
    goal_tags: list[str] = field(default_factory=list)
    vram_budget_gb: float | None = None
    ram_budget_gb: float | None = None
    disk_budget_gb: float | None = None
    time_budget_minutes: float | None = None
    target_architecture_components: list[str] = field(default_factory=list)
    user_rules: list[dict[str, Any]] = field(default_factory=list)
    max_groups: int = _DEFAULT_MAX_GROUPS
    max_subset_size: int = _DEFAULT_MAX_SUBSET_SIZE

    def __post_init__(self) -> None:
        self.vram_budget_gb = _optional_nonneg_float(
            self.vram_budget_gb, "vram_budget_gb"
        )
        self.ram_budget_gb = _optional_nonneg_float(self.ram_budget_gb, "ram_budget_gb")
        self.disk_budget_gb = _optional_nonneg_float(
            self.disk_budget_gb, "disk_budget_gb"
        )
        self.time_budget_minutes = _optional_nonneg_float(
            self.time_budget_minutes, "time_budget_minutes"
        )
        if type(self.max_groups) is not int or self.max_groups < 1 or self.max_groups > 512:
            raise ValueError("max_groups must be between 1 and 512")
        if (
            type(self.max_subset_size) is not int
            or self.max_subset_size < 1
            or self.max_subset_size > 8
        ):
            raise ValueError("max_subset_size must be between 1 and 8")
        # Validate any user rules against decisions.py AST allowlist right away.
        for rule in self.user_rules:
            if not isinstance(rule, dict) or not isinstance(rule.get("expr"), str):
                raise TypeError("Each user rule must be a dict with string 'expr'")
            _parse_constraint_expr(rule["expr"])

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> ProjectConstraints:
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise TypeError("constraints must be a dict")
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _method_signature(m: MethodSpec) -> str:
    regions = sorted(
        (
            _norm_token(r.region),
            r.access if r.access != "update" else "write",
            _norm_token(r.step or m.training_step),
        )
        for r in m.weight_regions
    )
    payload = {
        "purpose": _norm_token(m.purpose),
        "arch": _norm_token(m.architecture_family),
        "regions": regions,
    }
    return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _effective_access(access: str) -> str:
    return "write" if access == "update" else access


def _is_verified_provenance(p1: str, p2: str) -> bool:
    return p1 in {"author_explicit", "user_proposed"} and p2 in {
        "author_explicit",
        "user_proposed",
    }


def _find_cycle(method_ids: set[str], by_id: dict[str, MethodSpec]) -> list[str] | None:
    """Return minimal dependency cycle inside `method_ids`, if any."""
    visiting: list[str] = []
    visited: set[str] = set()

    def dfs(node: str) -> list[str] | None:
        if node in visiting:
            idx = visiting.index(node)
            return [*visiting[idx:], node]
        if node in visited:
            return None
        visiting.append(node)
        spec = by_id.get(node)
        if spec:
            for dep in spec.depends_on:
                if dep in method_ids:
                    cycle = dfs(dep)
                    if cycle:
                        return cycle
        visiting.pop()
        visited.add(node)
        return None

    for mid in sorted(method_ids):
        found = dfs(mid)
        if found:
            return found
    return None


def _topological_order(
    subset: list[MethodSpec],
) -> list[str]:
    ids = {m.method_id for m in subset}
    by_id = {m.method_id: m for m in subset}
    indeg: dict[str, int] = {m.method_id: 0 for m in subset}
    adj: dict[str, list[str]] = {m.method_id: [] for m in subset}
    for m in subset:
        for dep in m.depends_on:
            if dep in ids and dep != m.method_id:
                adj[dep].append(m.method_id)
                indeg[m.method_id] += 1
    # Order ties by earliest training step, then method_id.
    ready = sorted(
        (mid for mid, d in indeg.items() if d == 0),
        key=lambda mid: (_step_order_key(by_id[mid].training_step), mid),
    )
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(
                    key=lambda mid: (_step_order_key(by_id[mid].training_step), mid)
                )
    return order


def _sum_resources(subset: list[MethodSpec]) -> dict[str, Any]:
    totals: dict[str, float] = {
        "vram_gb": 0.0,
        "ram_gb": 0.0,
        "disk_gb": 0.0,
        "estimated_minutes": 0.0,
    }
    missing: list[str] = []
    statuses: set[str] = set()
    for m in subset:
        statuses.add(m.resource_estimate.measurement_status)
        for key, current in totals.items():
            val = getattr(m.resource_estimate, key)
            if val is None:
                if key not in missing:
                    missing.append(key)
            else:
                totals[key] = round(current + val, 4)
    return {
        **totals,
        "missing_fields": sorted(missing),
        "measurement_status": (
            "measured"
            if statuses == {"measured"}
            else "unknown"
            if "unknown" in statuses and not any(v > 0 for v in totals.values())
            else "estimated"
        ),
    }


def _evaluate_subset_core(
    subset: list[MethodSpec],
    constraints: ProjectConstraints,
) -> dict[str, Any]:
    """Evaluate one exact subset and return verdict, findings, rules, and ordering."""
    ids = {m.method_id for m in subset}
    by_id = {m.method_id: m for m in subset}
    reasons: list[dict[str, Any]] = []
    generated_rules: list[dict[str, Any]] = []
    uncertain_notes: list[dict[str, Any]] = []
    sequential_hints: list[dict[str, Any]] = []

    if any(m.stale for m in subset):
        stale_ids = sorted(m.method_id for m in subset if m.stale)
        reasons.append(
            {
                "kind": "stale_source",
                "members": stale_ids,
                "message": f"Depends on stale method(s) invalidated by source changes: {', '.join(stale_ids)}.",
            }
        )

    # 1. Missing architecture components -> not_applicable
    known_components = {_norm_token(c) for c in constraints.target_architecture_components}
    if known_components:
        for m in subset:
            missing_arch = [
                c
                for c in m.required_components
                if _norm_token(c) not in known_components
            ]
            if missing_arch:
                reasons.append(
                    {
                        "kind": "architecture_mismatch",
                        "members": [m.method_id],
                        "missing_components": missing_arch,
                        "message": (
                            f"Method '{m.method_id}' requires missing architecture component(s): "
                            f"{', '.join(missing_arch)}."
                        ),
                    }
                )

    # 2. Missing evidence / agent-only speculation -> uncertain (never incompatible)
    for m in subset:
        if m.missing_evidence:
            uncertain_notes.append(
                {
                    "kind": "missing_evidence",
                    "members": [m.method_id],
                    "message": (
                        f"Method '{m.method_id}' is missing evidence: "
                        f"{', '.join(m.missing_evidence)}."
                    ),
                }
            )
        if not m.weight_regions:
            uncertain_notes.append(
                {
                    "kind": "missing_weight_scope",
                    "members": [m.method_id],
                    "message": (
                        f"Method '{m.method_id}' does not declare affected weight regions; "
                        "compatibility stays uncertain."
                    ),
                }
            )
        if any(a.get("status") == "unverified" for a in m.assumptions):
            uncertain_notes.append(
                {
                    "kind": "unverified_assumption",
                    "members": [m.method_id],
                    "message": f"Method '{m.method_id}' contains unverified assumption(s).",
                }
            )

    # 3. Duplicate methods
    seen_sigs: dict[str, str] = {}
    for m in subset:
        sig = _method_signature(m)
        if sig in seen_sigs:
            reasons.append(
                {
                    "kind": "duplicate_method",
                    "members": sorted([seen_sigs[sig], m.method_id]),
                    "message": (
                        f"Methods '{seen_sigs[sig]}' and '{m.method_id}' appear functionally duplicate."
                    ),
                }
            )
        else:
            seen_sigs[sig] = m.method_id

    # 4. Dependency cycles
    cycle = _find_cycle(ids, by_id)
    if cycle:
        reasons.append(
            {
                "kind": "dependency_cycle",
                "members": sorted(set(cycle)),
                "cycle": cycle,
                "message": f"Dependency cycle detected: {' -> '.join(cycle)}.",
            }
        )

    # 5. Pairwise weight-region conflicts validated via decisions.py
    units = [
        DecisionUnit(
            id=_safe_identifier(m.method_id),
            label=m.method_id,
            choices=[False, True],
            default_choice=False,
            evidence_ids=[e.evidence_id for e in m.evidence_refs if e.evidence_id],
        )
        for m in subset
    ]
    unit_by_method = {m.method_id: _safe_identifier(m.method_id) for m in subset}
    selection = {uid: True for uid in unit_by_method.values()}

    sig_by_id = {m.method_id: _method_signature(m) for m in subset}
    for left, right in itertools.combinations(subset, 2):
        # Functionally duplicate pairs are reported in step 3 as duplicate_method.
        if sig_by_id[left.method_id] == sig_by_id[right.method_id]:
            continue
        for rl in left.weight_regions:
            for rr in right.weight_regions:
                if _norm_token(rl.region) != _norm_token(rr.region):
                    continue
                al = _effective_access(rl.access)
                ar = _effective_access(rr.access)
                is_freeze_write = (al == "freeze" and ar == "write") or (
                    al == "write" and ar == "freeze"
                )
                is_write_write = al == "write" and ar == "write"
                if not (is_freeze_write or is_write_write):
                    continue
                step_l = _norm_token(rl.step or left.training_step)
                step_r = _norm_token(rr.step or right.training_step)
                both_evidenced = _is_verified_provenance(
                    rl.provenance, rr.provenance
                ) and _is_verified_provenance(left.provenance, right.provenance)

                if not step_l or not step_r:
                    uncertain_notes.append(
                        {
                            "kind": "missing_step_timing",
                            "members": sorted([left.method_id, right.method_id]),
                            "region": rl.region,
                            "message": (
                                f"'{left.method_id}' ({rl.access}) and '{right.method_id}' ({rr.access}) "
                                f"touch '{rl.region}' but timing step is missing; marked uncertain."
                            ),
                        }
                    )
                    continue

                if step_l == step_r:
                    if is_write_write and not (rl.timing_mandatory and rr.timing_mandatory):
                        uncertain_notes.append(
                            {
                                "kind": "concurrent_write_reorderable",
                                "members": sorted([left.method_id, right.method_id]),
                                "region": rl.region,
                                "step": step_l,
                                "message": (
                                    f"'{left.method_id}' and '{right.method_id}' both write '{rl.region}' "
                                    f"at '{step_l}', but timing is not mandatory on both; kept uncertain."
                                ),
                            }
                        )
                        continue
                    expr = f"not ({unit_by_method[left.method_id]} and {unit_by_method[right.method_id]})"
                    if both_evidenced:
                        generated_rules.append(
                            {
                                "rule_id": f"mutex_{left.method_id}_{right.method_id}_{_norm_token(rl.region)}",
                                "expr": expr,
                                "region": rl.region,
                                "step": step_l,
                                "members": sorted([left.method_id, right.method_id]),
                                "provenance": "evidenced",
                            }
                        )
                        units_with_rule = [
                            DecisionUnit(
                                id=u.id,
                                label=u.label,
                                choices=u.choices,
                                default_choice=u.default_choice,
                                evidence_ids=u.evidence_ids,
                                constraints=[expr] if u.id == unit_by_method[left.method_id] else [],
                            )
                            for u in units
                        ]
                        try:
                            validate_decision_selection(units_with_rule, selection)
                        except ValueError:
                            reasons.append(
                                {
                                    "kind": "weight_region_conflict",
                                    "members": sorted([left.method_id, right.method_id]),
                                    "region": rl.region,
                                    "step": step_l,
                                    "rule": expr,
                                    "message": (
                                        f"Direct conflict on '{rl.region}' at '{step_l}': "
                                        f"'{left.method_id}' ({rl.access}) vs '{right.method_id}' ({rr.access})."
                                    ),
                                }
                            )
                    else:
                        uncertain_notes.append(
                            {
                                "kind": "inferred_conflict",
                                "members": sorted([left.method_id, right.method_id]),
                                "region": rl.region,
                                "step": step_l,
                                "message": (
                                    f"Potential conflict on '{rl.region}' at '{step_l}' involves agent-inferred "
                                    "claim; kept uncertain rather than impossible."
                                ),
                            }
                        )
                else:
                    first, second = (
                        (left.method_id, right.method_id)
                        if _step_order_key(step_l) < _step_order_key(step_r)
                        else (right.method_id, left.method_id)
                    )
                    sequential_hints.append(
                        {
                            "region": rl.region,
                            "order": [first, second],
                            "steps": [step_l, step_r],
                            "message": (
                                f"Sequential compatible on '{rl.region}': run '{first}' before '{second}'."
                            ),
                        }
                    )

    # 6. User-supplied safe AST constraints via decisions.py
    for rule in constraints.user_rules:
        expr = rule["expr"]
        try:
            ok = safe_eval_constraint(expr, selection)
        except ValueError:
            # Rule references methods outside this subset; skip cleanly.
            continue
        if not ok:
            reasons.append(
                {
                    "kind": "user_constraint_violated",
                    "members": sorted(ids),
                    "rule": expr,
                    "message": rule.get("rationale") or f"User rule violated: {expr}",
                }
            )

    # 7. Resource budget check (catches 3+ way excess even when pairs fit!)
    resources = _sum_resources(subset)
    for res_key, budget_key, label in (
        ("vram_gb", "vram_budget_gb", "VRAM (GB)"),
        ("ram_gb", "ram_budget_gb", "RAM (GB)"),
        ("disk_gb", "disk_budget_gb", "Disk (GB)"),
        ("estimated_minutes", "time_budget_minutes", "Time (min)"),
    ):
        budget = getattr(constraints, budget_key)
        used = resources[res_key]
        if budget is not None and used > budget:
            reasons.append(
                {
                    "kind": "resource_exceeded",
                    "members": sorted(ids),
                    "resource": res_key,
                    "used": used,
                    "budget": budget,
                    "message": f"Combined {label} {used} exceeds budget {budget}.",
                }
            )

    kinds = {r["kind"] for r in reasons}
    if "stale_source" in kinds:
        verdict = "stale"
    elif "architecture_mismatch" in kinds:
        verdict = "not_applicable"
    elif "weight_region_conflict" in kinds or "dependency_cycle" in kinds or "user_constraint_violated" in kinds:
        verdict = "incompatible"
    elif "resource_exceeded" in kinds:
        verdict = "resource_exceeded"
    elif "duplicate_method" in kinds:
        verdict = "duplicate_method"
    elif uncertain_notes:
        verdict = "uncertain"
    elif sequential_hints:
        verdict = "compatible_sequential"
    else:
        verdict = "compatible"

    return {
        "methods": sorted(ids),
        "verdict": verdict,
        "recommended_order": [] if "dependency_cycle" in kinds else _topological_order(subset),
        "reasons": reasons,
        "uncertain_notes": uncertain_notes,
        "sequential_hints": sequential_hints,
        "generated_rules": generated_rules,
        "resources": resources,
    }


def _minimal_failing_subset(
    subset: list[MethodSpec],
    constraints: ProjectConstraints,
    target_verdict: str,
) -> list[str]:
    """Greedy MUS shrink: remove any member while the subset still fails for the same reason."""
    current = list(subset)
    changed = True
    while changed and len(current) > 1:
        changed = False
        for idx in range(len(current)):
            candidate = current[:idx] + current[idx + 1 :]
            if _evaluate_subset_core(candidate, constraints)["verdict"] == target_verdict:
                current = candidate
                changed = True
                break
    return sorted(m.method_id for m in current)


def _priority_score(subset: list[MethodSpec], constraints: ProjectConstraints) -> float:
    goals = {_norm_token(g) for g in constraints.goal_tags}
    goal_hits = sum(
        1 for m in subset for g in m.goal_tags if _norm_token(g) in goals
    )
    ev_score = sum(_PROVENANCE_SCORE.get(m.provenance, 1) for m in subset) / max(
        len(subset), 1
    )
    res = _sum_resources(subset)
    budget_penalty = 0.0
    if constraints.vram_budget_gb and res["vram_gb"] > constraints.vram_budget_gb:
        budget_penalty += 2.0
    return round(goal_hits * 3.0 + ev_score - budget_penalty - 0.1 * len(subset), 3)


def analyze_method_compatibility(
    methods: list[MethodSpec | dict[str, Any]],
    constraints: ProjectConstraints | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze pairwise and higher-order compatibility across methods deterministically."""
    specs = [
        m if isinstance(m, MethodSpec) else MethodSpec.from_dict(m) for m in methods
    ]
    seen_ids: set[str] = set()
    for s in specs:
        if s.method_id in seen_ids:
            raise ValueError(f"Duplicate method_id: {s.method_id}")
        seen_ids.add(s.method_id)
    cfg = (
        constraints
        if isinstance(constraints, ProjectConstraints)
        else ProjectConstraints.from_dict(constraints)
    )

    by_id = {s.method_id: s for s in specs}
    all_candidates: list[list[MethodSpec]] = []
    max_k = min(len(specs), cfg.max_subset_size)
    for k in range(1, max_k + 1):
        for combo in itertools.combinations(specs, k):
            all_candidates.append(list(combo))

    # Prioritize smaller foundational pairs/singles first, then score.
    all_candidates.sort(
        key=lambda sub: (
            0 if len(sub) <= 2 else 1,
            -_priority_score(sub, cfg),
            tuple(m.method_id for m in sub),
        )
    )

    to_eval = all_candidates[: cfg.max_groups]
    skipped = all_candidates[cfg.max_groups :]

    groups: list[dict[str, Any]] = []
    blocking_verdicts = {
        "incompatible",
        "resource_exceeded",
        "not_applicable",
        "duplicate_method",
        "stale",
    }
    summary: dict[str, int] = {
        "total_methods": len(specs),
        "evaluated_groups": 0,
        "not_evaluated_groups": len(skipped),
        "compatible": 0,
        "compatible_sequential": 0,
        "uncertain": 0,
        "incompatible": 0,
        "resource_exceeded": 0,
        "not_applicable": 0,
        "duplicate_method": 0,
        "stale": 0,
    }

    for subset in to_eval:
        result = _evaluate_subset_core(subset, cfg)
        result["priority_score"] = _priority_score(subset, cfg)
        result["group_id"] = "grp-" + sha256(
            "|".join(result["methods"]).encode("utf-8")
        ).hexdigest()[:12]
        result["stale"] = any(by_id[mid].stale for mid in result["methods"])
        if result["verdict"] in blocking_verdicts:
            result["minimal_failing_subset"] = _minimal_failing_subset(
                subset, cfg, result["verdict"]
            )
        else:
            result["minimal_failing_subset"] = []
        groups.append(result)
        summary["evaluated_groups"] += 1
        summary[result["verdict"]] = summary.get(result["verdict"], 0) + 1

    not_evaluated = [
        {
            "methods": sorted(m.method_id for m in sub),
            "reason": f"Skipped by bounded search limit (max_groups={cfg.max_groups}).",
        }
        for sub in skipped
    ]

    return {
        "schema_version": COMPATIBILITY_SCHEMA_VERSION,
        "generated_at": _now_iso(),
        "constraints": cfg.to_dict(),
        "methods": [s.to_dict() for s in specs],
        "groups": groups,
        "not_evaluated_groups": not_evaluated,
        "summary": summary,
    }


def _load_plan_unlocked(path: Path, project_id: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != COMPATIBILITY_SCHEMA_VERSION
        or data.get("project_id") != project_id
        or not isinstance(data.get("methods"), list)
    ):
        raise ValueError("Unsupported compatibility plan schema or mismatched project ID")
    return data


def _write_plan(path: Path, plan: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(plan, ensure_ascii=False, allow_nan=False, indent=2),
    )


def save_compatibility_plan(
    workspace_root: Path | str,
    project_id: str,
    methods: list[MethodSpec | dict[str, Any]],
    constraints: ProjectConstraints | dict[str, Any] | None = None,
    *,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Run compatibility analysis and atomically persist the plan for `project_id`."""
    pid = _check_id(project_id, "project ID")
    root = Path(workspace_root).resolve()
    path = _compatibility_path(root, pid)
    lock_path = _compatibility_path(root, pid, ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with LocalFileLock(lock_path, timeout=10):
        current_rev = 0
        if path.exists():
            existing = _load_plan_unlocked(path, pid)
            current_rev = int(existing.get("revision", 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )
        report = analyze_method_compatibility(methods, constraints)
        plan = {
            **report,
            "project_id": pid,
            "revision": current_rev + 1,
            "updated_at": report["generated_at"],
        }
        _write_plan(path, plan)
    return plan


def get_compatibility_plan(
    workspace_root: Path | str, project_id: str
) -> dict[str, Any]:
    pid = _check_id(project_id, "project ID")
    path = _compatibility_path(workspace_root, pid)
    if not path.exists():
        raise FileNotFoundError(f"Unknown compatibility plan: {pid}")
    return _load_plan_unlocked(path, pid)


def update_compatibility_constraints(
    workspace_root: Path | str,
    project_id: str,
    constraints: ProjectConstraints | dict[str, Any],
    *,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Update project constraints and re-run analysis without losing existing methods."""
    pid = _check_id(project_id, "project ID")
    root = Path(workspace_root).resolve()
    path = _compatibility_path(root, pid)
    lock_path = _compatibility_path(root, pid, ".lock")
    with LocalFileLock(lock_path, timeout=10):
        existing = _load_plan_unlocked(path, pid)
        current_rev = int(existing.get("revision", 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )
        report = analyze_method_compatibility(existing["methods"], constraints)
        plan = {
            **report,
            "project_id": pid,
            "revision": current_rev + 1,
            "updated_at": report["generated_at"],
        }
        _write_plan(path, plan)
    return plan


def invalidate_compatibility_for_item(
    workspace_root: Path | str,
    project_id: str,
    item_id: str,
    *,
    new_version: int,
    new_sha256: str,
) -> dict[str, Any] | None:
    """Selectively mark only methods/groups depending on `item_id` as stale.

    Independent methods and groups keep their valid verdicts intact.
    Returns updated plan if one existed and was modified, else None.
    """
    pid = _check_id(project_id, "project ID")
    root = Path(workspace_root).resolve()
    path = _compatibility_path(root, pid)
    if not path.exists():
        return None
    lock_path = _compatibility_path(root, pid, ".lock")
    with LocalFileLock(lock_path, timeout=10):
        existing = _load_plan_unlocked(path, pid)
        stale_methods: set[str] = set()
        for m in existing.get("methods", []):
            if m.get("item_id") == item_id and (
                m.get("source_sha256") != new_sha256
                or int(m.get("source_version", 1)) != new_version
            ):
                m["stale"] = True
                m["invalidated_reason"] = (
                    f"source_version_changed:{item_id}:v{new_version}"
                )
                stale_methods.add(m["method_id"])
        if not stale_methods:
            return None
        # Propagate staleness transitively along depends_on, leaving unrelated intact.
        changed = True
        while changed:
            changed = False
            for m in existing.get("methods", []):
                if m["method_id"] in stale_methods:
                    continue
                if any(dep in stale_methods for dep in (m.get("depends_on") or [])):
                    m["stale"] = True
                    m["invalidated_reason"] = (
                        f"depends_on_stale:{','.join(sorted(stale_methods))}"
                    )
                    stale_methods.add(m["method_id"])
                    changed = True
        for g in existing.get("groups", []):
            overlap = sorted(set(g.get("methods") or []) & stale_methods)
            if overlap:
                g["stale"] = True
                g["verdict"] = "stale"
                g.setdefault("reasons", []).append(
                    {
                        "kind": "stale_source",
                        "members": overlap,
                        "message": (
                            f"Invalidated because source item '{item_id}' updated to v{new_version}."
                        ),
                    }
                )
        # Recompute summary counts cleanly.
        summary = dict(existing.get("summary") or {})
        for k in (
            "compatible",
            "compatible_sequential",
            "uncertain",
            "incompatible",
            "resource_exceeded",
            "not_applicable",
            "duplicate_method",
            "stale",
        ):
            summary[k] = 0
        for g in existing.get("groups", []):
            v = g.get("verdict", "uncertain")
            summary[v] = summary.get(v, 0) + 1
        existing["summary"] = summary
        existing["revision"] = int(existing.get("revision", 0)) + 1
        existing["updated_at"] = _now_iso()
        _write_plan(path, existing)
    return existing
