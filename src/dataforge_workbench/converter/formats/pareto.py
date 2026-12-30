"""Budget-aware Pareto candidate search & E2E acceptance report (DF-174).

Enforces strict ordering:
1. Reject candidates missing required metrics.
2. Filter out candidates violating hard budgets (RAM, VRAM, disk, latency, quality).
3. Rank surviving candidates by Pareto dominance (minimize size & latency, maximize quality).
4. If no candidate passes, return an honest rejection report recommending keeping the original.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class BudgetConstraints:
    max_disk_bytes: int | None = None
    max_ram_mb: float | None = None
    max_vram_mb: float | None = None
    max_latency_ms: float | None = None
    min_quality_score: float | None = None


@dataclass(frozen=True, slots=True)
class CandidateResult:
    id: str
    format_ref: str
    spec: dict[str, Any]
    disk_bytes: int | None = None
    ram_mb: float | None = None
    vram_mb: float | None = None
    latency_ms: float | None = None
    quality_score: float | None = None
    reproduce_cmd: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _violates_budget(c: CandidateResult, budget: BudgetConstraints) -> list[str]:
    reasons: list[str] = []
    if c.disk_bytes is None:
        reasons.append("missing_disk_bytes")
    elif budget.max_disk_bytes is not None and c.disk_bytes > budget.max_disk_bytes:
        reasons.append(f"disk_bytes {c.disk_bytes} > {budget.max_disk_bytes}")

    if c.quality_score is None:
        reasons.append("missing_quality_score")
    elif budget.min_quality_score is not None and c.quality_score < budget.min_quality_score:
        reasons.append(f"quality_score {c.quality_score} < {budget.min_quality_score}")

    if budget.max_ram_mb is not None:
        if c.ram_mb is None:
            reasons.append("missing_ram_mb")
        elif c.ram_mb > budget.max_ram_mb:
            reasons.append(f"ram_mb {c.ram_mb} > {budget.max_ram_mb}")

    if budget.max_vram_mb is not None:
        if c.vram_mb is None:
            reasons.append("missing_vram_mb")
        elif c.vram_mb > budget.max_vram_mb:
            reasons.append(f"vram_mb {c.vram_mb} > {budget.max_vram_mb}")

    if budget.max_latency_ms is not None:
        if c.latency_ms is None:
            reasons.append("missing_latency_ms")
        elif c.latency_ms > budget.max_latency_ms:
            reasons.append(f"latency_ms {c.latency_ms} > {budget.max_latency_ms}")

    return reasons


def _dominates(a: CandidateResult, b: CandidateResult) -> bool:
    """Return True if candidate a is at least as good on all objectives and strictly better on one."""
    # Objectives: minimize disk_bytes, minimize latency_ms (if present), maximize quality_score
    a_disk, b_disk = float(a.disk_bytes or 0), float(b.disk_bytes or 0)
    a_qual, b_qual = float(a.quality_score or 0), float(b.quality_score or 0)
    a_lat = float(a.latency_ms) if a.latency_ms is not None else 0.0
    b_lat = float(b.latency_ms) if b.latency_ms is not None else 0.0

    no_worse = a_disk <= b_disk and a_qual >= b_qual and a_lat <= b_lat
    strictly_better = a_disk < b_disk or a_qual > b_qual or a_lat < b_lat
    return no_worse and strictly_better


def select_pareto_candidates(
    candidates: list[CandidateResult],
    budget: BudgetConstraints,
    *,
    baseline_id: str | None = None,
) -> dict[str, Any]:
    """Filter candidates by hard constraints, compute Pareto frontier, and pick winner."""
    eligible: list[CandidateResult] = []
    rejected: list[dict[str, Any]] = []

    for c in candidates:
        reasons = _violates_budget(c, budget)
        if reasons:
            rejected.append({"id": c.id, "reasons": reasons})
        else:
            eligible.append(c)

    if not eligible:
        return {
            "status": "NO_CANDIDATE_PASSED",
            "winner": None,
            "pareto_frontier": [],
            "rejected": rejected,
            "rollback_plan": {
                "action": "keep_original_model",
                "reason": "No candidate satisfied all required metrics and hard budget constraints.",
            },
        }

    frontier: list[CandidateResult] = []
    for c in eligible:
        if not any(_dominates(other, c) for other in eligible if other.id != c.id):
            frontier.append(c)

    # Sort frontier: highest quality first, then smallest disk_bytes
    frontier.sort(key=lambda c: (-(c.quality_score or 0.0), c.disk_bytes or 0, c.latency_ms or 0.0))
    winner = frontier[0]
    return {
        "status": "SELECTED",
        "winner": asdict(winner),
        "pareto_frontier": [asdict(c) for c in frontier],
        "rejected": rejected,
        "baseline_id": baseline_id,
        "rollback_plan": {
            "action": f"restore_{baseline_id}" if baseline_id else "keep_original_model",
            "command": f"dataforge convert format-verify --output {winner.id}",
        },
    }
