"""Paper2Exec Fork-based orchestration for batch experiments (DF-154).

Offline-safe, deterministic, and fail-closed orchestrator for separate,
sequential, and combined experiments sharing one pinned Fork base checkpoint.

Persists state atomically at:
  `<workspace>/research_map/orchestrations/<project_id>/<orchestration_id>.json`
with `LocalFileLock`, `workspace_path`, symlink rejection, `atomic_write_text`,
and optimistic concurrency (`expected_revision`).

Key guarantees:
- Reuses DF-153 compatibility verdicts and DF-155 halted-group invariants before
  scheduling any combined or sequential bundle.
- Orders probe / smoke-check steps before any GPU-tier step (`probe_first=True`).
- Tracks full factorial arms (`control`, `A`, `B`, `A+B`) and explicitly flags
  `attribution_complete=False` when any arm is omitted or fails.
- Enforces single scoped human approval (`actor_kind == "human"`, `via_mcp=False`)
  pinned to an exact displayed bundle digest and finite budget cap; rejects agent
  self-approval and MCP approval fail-closed.
- Halts only the offending bundle (and transitive dependents) on scope/code/cost
  overrun or execution failure, leaving independent approved bundles runnable.
- Forks each arm from the exact same `base_checkpoint_id` onto an isolated branch
  and replays `idempotency_key` without double execution.
- Auto-records negative results via `discovery.append_negative_result` when a
  completed non-control arm fails to beat `control` or regresses more items than
  it improves.
- Verifies identical `held_out_eval_id`, `eval_digest`, `model_version`, and
  `scoring_version` across all compared arms and emits a validated DF-126
  `verification_scope` record.
- Never enables idle background research, GPU rental, serving model swaps, or
  weight merging.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..impact.verification_scope import (
    build_verification_scope,
    validate_verification_scope,
)
from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text
from .compatibility import (
    MethodSpec,
    ProjectConstraints,
    analyze_method_compatibility,
    get_compatibility_plan,
)
from .compiler import _is_valid_human_actor
from .conflict_resolution import load_conflict_ledger
from .discovery import NegativeResultRecord, append_negative_result
from .schema import workspace_path
from .schema_v2 import canonical_bytes, check_id
from .store import RevisionConflictError

ORCHESTRATION_SCHEMA_VERSION = "1.0"

_VALID_ROLES = frozenset({"control", "standalone", "single", "sequential", "combined"})
_VALID_TIERS = frozenset({"probe", "cpu", "gpu"})
_BLOCKING_COMPAT_VERDICTS = frozenset(
    {
        "incompatible",
        "resource_exceeded",
        "not_applicable",
        "duplicate_method",
        "stale",
    }
)
_TIER_PRIORITY = {"probe": 0, "cpu": 1, "gpu": 2}
_TERMINAL_BUNDLE_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "blocked_by_dependency",
        "halted_scope",
        "halted_budget",
        "not_run",
        "cancelled",
    }
)
_SAFETY_FLAGS: dict[str, bool] = {
    "auto_research_idle": False,
    "rented_gpu": False,
    "model_swap_triggered": False,
    "weights_merged": False,
}
_FORBIDDEN_SAFETY_KEYS = tuple(_SAFETY_FLAGS.keys())


class BatchOrchestrationError(ValueError):
    """Fail-closed validation, compatibility, scope, budget, or comparison error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _safe_id(value: Any, label: str = "id") -> str:
    if not isinstance(value, str):
        raise BatchOrchestrationError("invalid_input", f"{label} must be a string")
    try:
        cleaned = check_id(value)
    except ValueError as exc:
        raise BatchOrchestrationError(
            "invalid_input", f"Invalid {label}: {value!r}"
        ) from exc
    if ".." in cleaned or cleaned.lower() == ".secrets":
        raise BatchOrchestrationError("invalid_input", f"Unsafe {label}: {value!r}")
    return cleaned


def _require_non_empty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or "\0" in value or not value.strip():
        raise BatchOrchestrationError(
            "invalid_input", f"{label} must be a non-empty string"
        )
    return value.strip()


def _require_nonneg_float(value: Any, label: str, *, default: float = 0.0) -> float:
    raw = default if value is None else value
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise BatchOrchestrationError("invalid_input", f"{label} must be a finite number")
    num = float(raw)
    if not math.isfinite(num) or num < 0.0:
        raise BatchOrchestrationError(
            "invalid_input", f"{label} must be a non-negative finite number"
        )
    return num


def _require_nonneg_int(value: Any, label: str, *, default: int = 0) -> int:
    raw = default if value is None else value
    if isinstance(raw, bool) or type(raw) is not int or raw < 0:
        raise BatchOrchestrationError(
            "invalid_input", f"{label} must be a non-negative integer"
        )
    return int(raw)


def _normalize_str_list(value: Any, label: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = _require_non_empty_str(value, label)
        return [cleaned]
    if not isinstance(value, (list, tuple)):
        raise BatchOrchestrationError("invalid_input", f"{label} must be a list of strings")
    result: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        cleaned = _require_non_empty_str(item, f"{label}[{idx}]")
        if cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _validate_safety_flags(payload: Mapping[str, Any] | None) -> None:
    if not payload:
        return
    for key in _FORBIDDEN_SAFETY_KEYS:
        if payload.get(key):
            raise BatchOrchestrationError(
                "forbidden_capability",
                f"{key}=True is forbidden in Paper2Exec batch orchestration",
            )


def _normalize_budget_limit(budget_limit: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(budget_limit, Mapping):
        raise BatchOrchestrationError(
            "invalid_budget", "budget_limit must be a mapping with finite caps"
        )
    max_wall = _require_nonneg_float(
        budget_limit.get("max_wall_seconds"), "budget_limit.max_wall_seconds", default=-1.0
    )
    if max_wall <= 0.0:
        raise BatchOrchestrationError(
            "invalid_budget", "budget_limit.max_wall_seconds must be > 0"
        )
    max_gpu = _require_nonneg_float(
        budget_limit.get("max_gpu_minutes"), "budget_limit.max_gpu_minutes", default=0.0
    )
    max_cost = _require_nonneg_float(
        budget_limit.get("max_cost_usd"), "budget_limit.max_cost_usd", default=0.0
    )
    max_calls = _require_nonneg_int(
        budget_limit.get("max_calls"), "budget_limit.max_calls", default=0
    )
    if max_calls <= 0:
        raise BatchOrchestrationError(
            "invalid_budget", "budget_limit.max_calls must be a positive integer"
        )
    return {
        "max_wall_seconds": max_wall,
        "max_gpu_minutes": max_gpu,
        "max_cost_usd": max_cost,
        "max_calls": max_calls,
    }


def _orchestration_paths(
    workspace_root: Path | str, project_id: str, orchestration_id: str
) -> tuple[Path, Path]:
    pid = _safe_id(project_id, "project_id")
    oid = _safe_id(orchestration_id, "orchestration_id")
    root = Path(workspace_root).resolve()
    research_dir = root / "research_map"
    orch_root = research_dir / "orchestrations"
    proj_dir = orch_root / pid
    for candidate in (research_dir, orch_root, proj_dir):
        if candidate.is_symlink():
            raise BatchOrchestrationError(
                "unsafe_path", f"Symlink rejected in orchestration directory: {candidate.name}"
            )
    state_path = proj_dir / f"{oid}.json"
    lock_path = proj_dir / f"{oid}.lock"
    for target in (state_path, lock_path):
        if target.is_symlink():
            raise BatchOrchestrationError(
                "unsafe_path", f"Symlink rejected in orchestration file: {target.name}"
            )
    return workspace_path(state_path, root), workspace_path(lock_path, root)


@contextmanager
def _orchestration_lock(
    workspace_root: Path | str, project_id: str, orchestration_id: str
):
    state_path, lock_path = _orchestration_paths(workspace_root, project_id, orchestration_id)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with LocalFileLock(lock_path, timeout=10):
        yield state_path


def _load_state_unlocked(state_path: Path, project_id: str, orchestration_id: str) -> dict[str, Any]:
    if not state_path.is_file():
        raise FileNotFoundError(
            f"Unknown batch orchestration '{orchestration_id}' for project '{project_id}'"
        )
    data = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise BatchOrchestrationError("corrupt_state", "Orchestration state must be a JSON object")
    if data.get("project_id") != project_id or data.get("orchestration_id") != orchestration_id:
        raise BatchOrchestrationError(
            "corrupt_state", "Orchestration state identity does not match requested IDs"
        )
    return data


def _write_state(state_path: Path, state: dict[str, Any]) -> None:
    state["safety_flags"] = dict(_SAFETY_FLAGS)
    atomic_write_text(
        state_path,
        json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True),
    )


def _bundle_digest_payload(bundle: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "bundle_id": bundle["bundle_id"],
        "role": bundle["role"],
        "method_ids": list(bundle["method_ids"]),
        "depends_on": list(bundle["depends_on"]),
        "tier": bundle["tier"],
        "is_probe": bool(bundle["is_probe"]),
        "source_scope": list(bundle["source_scope"]),
        "permission_scope": list(bundle["permission_scope"]),
        "code_digest": bundle["code_digest"],
        "compatibility_group_id": bundle.get("compatibility_group_id") or "",
        "estimated_wall_seconds": float(bundle["estimated_wall_seconds"]),
        "estimated_gpu_minutes": float(bundle["estimated_gpu_minutes"]),
        "estimated_cost_usd": float(bundle["estimated_cost_usd"]),
        "estimated_calls": int(bundle["estimated_calls"]),
    }


def compute_bundles_digest(bundles: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical SHA-256 hex digest over displayed experiment bundles."""
    payload = sorted(
        (_bundle_digest_payload(b) for b in bundles),
        key=lambda item: item["bundle_id"],
    )
    return _sha256_obj(payload)


def _normalize_bundle_spec(raw: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise BatchOrchestrationError("invalid_input", f"bundles[{index}] must be a mapping")
    _validate_safety_flags(raw)
    bundle_id = _safe_id(raw.get("bundle_id"), f"bundles[{index}].bundle_id")
    role = _require_non_empty_str(raw.get("role") or "standalone", f"bundles[{index}].role").lower()
    if role not in _VALID_ROLES:
        raise BatchOrchestrationError(
            "invalid_input",
            f"bundles[{index}].role must be one of {sorted(_VALID_ROLES)}",
        )
    method_ids = sorted(_normalize_str_list(raw.get("method_ids"), f"bundles[{index}].method_ids"))
    if role == "control" and method_ids:
        raise BatchOrchestrationError(
            "invalid_input", f"Control bundle '{bundle_id}' must have empty method_ids"
        )
    if role in ("combined", "sequential") and len(method_ids) < 2:
        raise BatchOrchestrationError(
            "invalid_input",
            f"Bundle '{bundle_id}' with role='{role}' requires at least 2 method_ids",
        )
    depends_on = _normalize_str_list(raw.get("depends_on"), f"bundles[{index}].depends_on")
    if bundle_id in depends_on:
        raise BatchOrchestrationError(
            "invalid_input", f"Bundle '{bundle_id}' cannot depend on itself"
        )
    raw_is_probe = raw.get("is_probe")
    if raw_is_probe is not None and type(raw_is_probe) is not bool:
        raise BatchOrchestrationError(
            "invalid_input", f"bundles[{index}].is_probe must be a boolean"
        )
    raw_tier = raw.get("tier")
    if raw_tier is None:
        tier = "probe" if raw_is_probe else "cpu"
    else:
        tier = _require_non_empty_str(raw_tier, f"bundles[{index}].tier").lower()
        if tier not in _VALID_TIERS:
            raise BatchOrchestrationError(
                "invalid_input", f"bundles[{index}].tier must be one of {sorted(_VALID_TIERS)}"
            )
    is_probe = bool(raw_is_probe) if raw_is_probe is not None else (tier == "probe")
    if is_probe and tier == "gpu":
        raise BatchOrchestrationError(
            "probe_order_violation",
            f"Bundle '{bundle_id}' cannot be both is_probe=True and tier='gpu'",
        )

    source_scope = _normalize_str_list(
        raw.get("source_scope") if raw.get("source_scope") is not None else ["workspace"],
        f"bundles[{index}].source_scope",
    )
    permission_scope = _normalize_str_list(
        raw.get("permission_scope") if raw.get("permission_scope") is not None else ["read", "eval"],
        f"bundles[{index}].permission_scope",
    )
    raw_code_digest = raw.get("code_digest")
    if raw_code_digest is None:
        code_digest = _sha256_obj(
            {"bundle_id": bundle_id, "role": role, "method_ids": method_ids}
        )
    else:
        code_digest = _require_non_empty_str(raw_code_digest, f"bundles[{index}].code_digest")

    compat_group_id = ""
    if raw.get("compatibility_group_id") is not None:
        compat_group_id = _require_non_empty_str(
            raw["compatibility_group_id"], f"bundles[{index}].compatibility_group_id"
        )

    claim_id = str(raw.get("claim_id") or f"claim-{bundle_id}")
    hypothesis_id = str(raw.get("hypothesis_id") or "")

    return {
        "bundle_id": bundle_id,
        "role": role,
        "method_ids": method_ids,
        "depends_on": depends_on,
        "tier": tier,
        "is_probe": is_probe,
        "source_scope": source_scope,
        "permission_scope": permission_scope,
        "code_digest": code_digest,
        "compatibility_group_id": compat_group_id,
        "claim_id": claim_id,
        "hypothesis_id": hypothesis_id,
        "estimated_wall_seconds": _require_nonneg_float(
            raw.get("estimated_wall_seconds"),
            f"bundles[{index}].estimated_wall_seconds",
            default=10.0,
        ),
        "estimated_gpu_minutes": _require_nonneg_float(
            raw.get("estimated_gpu_minutes"),
            f"bundles[{index}].estimated_gpu_minutes",
            default=0.0,
        ),
        "estimated_cost_usd": _require_nonneg_float(
            raw.get("estimated_cost_usd"),
            f"bundles[{index}].estimated_cost_usd",
            default=0.0,
        ),
        "estimated_calls": _require_nonneg_int(
            raw.get("estimated_calls"),
            f"bundles[{index}].estimated_calls",
            default=1,
        ),
        "status": "scheduled",
        "reason": "",
        "blocked_by": [],
        "branch_id": None,
        "branch_name": None,
        "forked_from_checkpoint_id": None,
        "idempotency_key": None,
        "attempts": 0,
        "actor": None,
        "executed_at": None,
        "cost_summary": None,
        "score": None,
        "improved_count": None,
        "regressed_count": None,
        "sample_count": None,
        "paired_measurement": False,
        "held_out_eval_id": None,
        "eval_digest": None,
        "model_version": None,
        "scoring_version": None,
        "evidence_refs": [],
        "negative_result_id": None,
        "error": None,
    }


def _check_dag_and_order_probe_first(
    bundles_by_id: dict[str, dict[str, Any]], original_index: dict[str, int]
) -> list[str]:
    """Topological sort placing probe bundles before CPU and GPU bundles."""
    for bid, bundle in bundles_by_id.items():
        for dep in bundle["depends_on"]:
            if dep not in bundles_by_id:
                raise BatchOrchestrationError(
                    "missing_dependency",
                    f"Bundle '{bid}' depends on unknown bundle '{dep}'",
                )
            if bundle["is_probe"] and bundles_by_id[dep]["tier"] == "gpu":
                raise BatchOrchestrationError(
                    "probe_order_violation",
                    f"Probe bundle '{bid}' cannot depend on GPU-tier bundle '{dep}'",
                )

    in_degree: dict[str, int] = {bid: len(b["depends_on"]) for bid, b in bundles_by_id.items()}
    dependents: dict[str, list[str]] = {bid: [] for bid in bundles_by_id}
    for bid, b in bundles_by_id.items():
        for dep in b["depends_on"]:
            dependents[dep].append(bid)

    ready = [bid for bid, deg in in_degree.items() if deg == 0]
    order: list[str] = []
    while ready:
        ready.sort(
            key=lambda bid: (
                0 if bundles_by_id[bid]["is_probe"] else _TIER_PRIORITY[bundles_by_id[bid]["tier"]],
                original_index[bid],
            )
        )
        current = ready.pop(0)
        order.append(current)
        for nxt in dependents[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                ready.append(nxt)

    if len(order) != len(bundles_by_id):
        raise BatchOrchestrationError(
            "dependency_cycle", "Bundle dependencies contain a cycle"
        )
    return order


def _check_df153_compatibility(
    bundles: Sequence[dict[str, Any]], compat_plan: Mapping[str, Any] | None
) -> None:
    if not compat_plan:
        return
    groups = compat_plan.get("groups") or []
    methods_index = {
        str(m.get("method_id")): m
        for m in (compat_plan.get("methods") or [])
        if isinstance(m, Mapping) and m.get("method_id")
    }
    for bundle in bundles:
        if bundle["role"] not in ("combined", "sequential") and len(bundle["method_ids"]) < 2:
            continue
        target_methods = sorted(bundle["method_ids"])
        # Check individual method staleness first
        for mid in target_methods:
            meta = methods_index.get(mid)
            if meta and meta.get("stale") is True:
                raise BatchOrchestrationError(
                    "compatibility_stale",
                    f"Bundle '{bundle['bundle_id']}' references stale method '{mid}' in DF-153 plan",
                )
        gid = bundle.get("compatibility_group_id") or ""
        for group in groups:
            if not isinstance(group, Mapping):
                continue
            g_methods = sorted(str(m) for m in (group.get("methods") or []))
            matched = (gid and group.get("group_id") == gid) or (g_methods == target_methods)
            if not matched:
                continue
            verdict = str(group.get("verdict") or "")
            if group.get("stale") is True or verdict == "stale":
                raise BatchOrchestrationError(
                    "compatibility_stale",
                    f"Bundle '{bundle['bundle_id']}' maps to stale DF-153 group '{group.get('group_id')}'",
                )
            if verdict in _BLOCKING_COMPAT_VERDICTS:
                raise BatchOrchestrationError(
                    "compatibility_blocked",
                    f"Bundle '{bundle['bundle_id']}' blocked by DF-153 verdict '{verdict}' "
                    f"(group={group.get('group_id')})",
                )


def _check_df155_halted_groups(
    bundles: Sequence[dict[str, Any]], conflict_ledger: Mapping[str, Any] | None
) -> None:
    if not conflict_ledger:
        return
    conflicts = conflict_ledger.get("conflicts") or {}
    if not isinstance(conflicts, Mapping):
        return

    halted_group_ids: set[str] = set()
    halted_method_sets: list[tuple[str, frozenset[str]]] = []
    for box in conflicts.values():
        if not isinstance(box, Mapping):
            continue
        status = str(box.get("status") or "")
        for gid in box.get("halted_groups") or []:
            if isinstance(gid, str) and gid:
                halted_group_ids.add(gid)
        if status == "halted":
            conflict_obj = box.get("conflict") or {}
            gid = str(conflict_obj.get("group_id") or "")
            if gid:
                halted_group_ids.add(gid)
            req_methods: set[str] = {
                str(m) for m in (conflict_obj.get("methods") or []) if m
            }
            for req_key in ("requirement_a", "requirement_b"):
                req = conflict_obj.get(req_key)
                if isinstance(req, Mapping) and req.get("method_id"):
                    req_methods.add(str(req["method_id"]))
            if req_methods:
                halted_method_sets.append((gid or status, frozenset(req_methods)))

    for bundle in bundles:
        gid = bundle.get("compatibility_group_id") or ""
        if gid and gid in halted_group_ids:
            raise BatchOrchestrationError(
                "conflict_halted",
                f"Bundle '{bundle['bundle_id']}' belongs to DF-155 halted group '{gid}'",
            )
        b_methods = frozenset(bundle["method_ids"])
        if len(b_methods) < 2:
            continue
        for label, req_set in halted_method_sets:
            if req_set and req_set.issubset(b_methods):
                raise BatchOrchestrationError(
                    "conflict_halted",
                    f"Bundle '{bundle['bundle_id']}' includes DF-155 halted conflict methods "
                    f"{sorted(req_set)} (group={label})",
                )


def _compute_attribution(
    bundles: dict[str, dict[str, Any]],
    *,
    use_completed: bool,
) -> tuple[bool, str]:
    """Check whether required factorial arms exist (scheduled or completed)."""
    active_statuses = {"completed"} if use_completed else {"scheduled", "approved", "completed"}
    has_control = any(
        b["role"] == "control" and b["status"] in active_statuses for b in bundles.values()
    )
    active_method_sets: set[frozenset[str]] = {
        frozenset(b["method_ids"])
        for b in bundles.values()
        if b["role"] != "control" and b["status"] in active_statuses
    }
    combined_bundles = [
        b
        for b in bundles.values()
        if b["role"] == "combined" or len(b["method_ids"]) >= 2
    ]

    missing: list[str] = []
    if combined_bundles:
        if not has_control and "control" not in missing:
            missing.append("control")
        for cb in combined_bundles:
            cb_set = frozenset(cb["method_ids"])
            if cb_set not in active_method_sets:
                label = "+".join(sorted(cb_set))
                if label not in missing:
                    missing.append(label)
            for mid in sorted(cb_set):
                if frozenset({mid}) not in active_method_sets and mid not in missing:
                    missing.append(mid)
    else:
        non_control_exists = any(b["role"] != "control" for b in bundles.values())
        if non_control_exists and not has_control:
            missing.append("control")

    if missing:
        return (
            False,
            f"Cannot attribute gain to individual methods because arm(s) are missing: {', '.join(missing)}",
        )
    return True, "All required factorial arms are present."


def _budget_exceeds(
    spent: Mapping[str, Any], addition: Mapping[str, Any], limit: Mapping[str, Any]
) -> list[str]:
    breaches: list[str] = []
    wall = float(spent["wall_seconds"]) + float(addition["wall_seconds"])
    gpu = float(spent["gpu_minutes"]) + float(addition["gpu_minutes"])
    cost = float(spent["cost_usd"]) + float(addition["cost_usd"])
    calls = int(spent["calls"]) + int(addition["calls"])
    if wall > float(limit["max_wall_seconds"]) + 1e-9:
        breaches.append(f"wall_seconds {wall:.2f} > {limit['max_wall_seconds']}")
    if gpu > float(limit["max_gpu_minutes"]) + 1e-9:
        breaches.append(f"gpu_minutes {gpu:.2f} > {limit['max_gpu_minutes']}")
    if cost > float(limit["max_cost_usd"]) + 1e-9:
        breaches.append(f"cost_usd {cost:.4f} > {limit['max_cost_usd']}")
    if calls > int(limit["max_calls"]):
        breaches.append(f"calls {calls} > {limit['max_calls']}")
    return breaches


def _zero_cost() -> dict[str, Any]:
    return {"wall_seconds": 0.0, "gpu_minutes": 0.0, "cost_usd": 0.0, "calls": 0}


def _block_transitive_dependents(
    bundles: dict[str, dict[str, Any]], root_bundle_id: str, reason: str
) -> list[str]:
    """Block every downstream bundle that transitively depends on `root_bundle_id`."""
    blocked: list[str] = []
    queue = [root_bundle_id]
    seen = {root_bundle_id}
    while queue:
        current = queue.pop(0)
        for bid, bundle in bundles.items():
            if bid in seen or current not in bundle["depends_on"]:
                continue
            seen.add(bid)
            if bundle["status"] not in _TERMINAL_BUNDLE_STATUSES:
                bundle["status"] = "blocked_by_dependency"
                bundle["reason"] = reason
                if root_bundle_id not in bundle["blocked_by"]:
                    bundle["blocked_by"].append(root_bundle_id)
                blocked.append(bid)
            queue.append(bid)
    return blocked


def _sync_not_run_bundles(state: dict[str, Any]) -> None:
    not_run: list[dict[str, Any]] = []
    for bid in state["execution_order"]:
        b = state["bundles"][bid]
        if b["status"] in ("not_run", "blocked_by_dependency", "halted_scope", "halted_budget", "cancelled"):
            not_run.append(
                {
                    "bundle_id": bid,
                    "role": b["role"],
                    "method_ids": list(b["method_ids"]),
                    "status": b["status"],
                    "reason": b["reason"] or b["status"],
                }
            )
    state["not_run_bundles"] = not_run


def _scope_within(candidate: Sequence[str], allowed: set[str]) -> list[str]:
    return [item for item in candidate if item not in allowed]


def _append_history(
    state: dict[str, Any], event: str, actor: str, details: dict[str, Any] | None = None
) -> None:
    state["history"].append(
        {
            "event": event,
            "actor": actor,
            "at": _now_iso(),
            "revision": state["revision"],
            "details": dict(details or {}),
        }
    )


def _auto_load_compat_and_conflicts(
    workspace_root: Path | str,
    project_id: str,
    compatibility_plan: Mapping[str, Any] | None,
    compatibility_methods: list[MethodSpec | dict[str, Any]] | None,
    compatibility_constraints: ProjectConstraints | dict[str, Any] | None,
    conflict_ledger: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    resolved_compat = compatibility_plan
    if resolved_compat is None and compatibility_methods is not None:
        resolved_compat = analyze_method_compatibility(
            compatibility_methods, compatibility_constraints
        )
    elif resolved_compat is None:
        try:
            resolved_compat = get_compatibility_plan(workspace_root, project_id)
        except FileNotFoundError:
            resolved_compat = None

    resolved_conflicts = conflict_ledger
    if resolved_conflicts is None:
        try:
            resolved_conflicts = load_conflict_ledger(workspace_root, project_id)
        except FileNotFoundError:
            resolved_conflicts = None

    return resolved_compat, resolved_conflicts


def load_batch_orchestration(
    workspace_root: Path | str, project_id: str, orchestration_id: str
) -> dict[str, Any]:
    """Load persisted orchestration state safely (no symlinks or path escape)."""
    pid = _safe_id(project_id, "project_id")
    oid = _safe_id(orchestration_id, "orchestration_id")
    state_path, _ = _orchestration_paths(workspace_root, pid, oid)
    return _load_state_unlocked(state_path, pid, oid)


def plan_batch_orchestration(
    workspace_root: Path | str,
    project_id: str,
    orchestration_id: str,
    *,
    base_checkpoint_id: str,
    held_out_eval_id: str,
    eval_digest: str,
    model_version: str,
    scoring_version: str,
    bundles: Sequence[Mapping[str, Any]],
    budget_limit: Mapping[str, Any] | None = None,
    compatibility_plan: Mapping[str, Any] | None = None,
    compatibility_methods: list[MethodSpec | dict[str, Any]] | None = None,
    compatibility_constraints: ProjectConstraints | dict[str, Any] | None = None,
    conflict_ledger: Mapping[str, Any] | None = None,
    actor: str = "user",
    expected_revision: int | None = None,
    probe_first: bool = True,
    version_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create and persist a validated Fork-based batch orchestration plan."""
    pid = _safe_id(project_id, "project_id")
    oid = _safe_id(orchestration_id, "orchestration_id")
    ckpt_id = _safe_id(base_checkpoint_id, "base_checkpoint_id")
    eval_id = _require_non_empty_str(held_out_eval_id, "held_out_eval_id")
    ev_digest = _require_non_empty_str(eval_digest, "eval_digest")
    mod_ver = _require_non_empty_str(model_version, "model_version")
    score_ver = _require_non_empty_str(scoring_version, "scoring_version")
    actor_clean = _require_non_empty_str(actor, "actor")

    if not probe_first:
        raise BatchOrchestrationError(
            "probe_order_violation", "probe_first must remain True for batch orchestration"
        )
    if not isinstance(bundles, Sequence) or not bundles:
        raise BatchOrchestrationError("invalid_input", "bundles must be a non-empty sequence")

    bundles_by_id: dict[str, dict[str, Any]] = {}
    original_index: dict[str, int] = {}
    for idx, raw in enumerate(bundles):
        norm = _normalize_bundle_spec(raw, idx)
        bid = norm["bundle_id"]
        if bid in bundles_by_id:
            raise BatchOrchestrationError(
                "duplicate_bundle", f"Duplicate bundle_id: '{bid}'"
            )
        bundles_by_id[bid] = norm
        original_index[bid] = idx

    execution_order = _check_dag_and_order_probe_first(bundles_by_id, original_index)

    resolved_compat, resolved_conflicts = _auto_load_compat_and_conflicts(
        workspace_root,
        pid,
        compatibility_plan,
        compatibility_methods,
        compatibility_constraints,
        conflict_ledger,
    )
    _check_df153_compatibility(list(bundles_by_id.values()), resolved_compat)
    _check_df155_halted_groups(list(bundles_by_id.values()), resolved_conflicts)

    norm_budget = _normalize_budget_limit(budget_limit) if budget_limit is not None else None
    if norm_budget is not None:
        planned_spent = _zero_cost()
        for bid in execution_order:
            b = bundles_by_id[bid]
            dep_not_run = [
                dep for dep in b["depends_on"] if bundles_by_id[dep]["status"] == "not_run"
            ]
            if dep_not_run:
                b["status"] = "not_run"
                b["reason"] = f"dependency_not_run: {', '.join(dep_not_run)}"
                continue
            addition = {
                "wall_seconds": b["estimated_wall_seconds"],
                "gpu_minutes": b["estimated_gpu_minutes"],
                "cost_usd": b["estimated_cost_usd"],
                "calls": b["estimated_calls"],
            }
            breaches = _budget_exceeds(planned_spent, addition, norm_budget)
            if breaches:
                b["status"] = "not_run"
                b["reason"] = f"budget_exceeded: {'; '.join(breaches)}"
            else:
                planned_spent["wall_seconds"] += addition["wall_seconds"]
                planned_spent["gpu_minutes"] += addition["gpu_minutes"]
                planned_spent["cost_usd"] += addition["cost_usd"]
                planned_spent["calls"] += addition["calls"]

    attribution_complete, attribution_note = _compute_attribution(
        bundles_by_id, use_completed=False
    )
    bundles_digest = compute_bundles_digest(list(bundles_by_id.values()))

    vmeta = dict(version_metadata or {})
    pinned_versions = {
        "app_version": str(vmeta.get("app_version") or "dataforge-v2"),
        "model_id": mod_ver,
        "model_sha256": str(vmeta.get("model_sha256") or _sha256_text(f"{mod_ver}:{ckpt_id}")),
        "dataset_version": str(vmeta.get("dataset_version") or eval_id),
        "evaluator_version": score_ver,
    }

    with _orchestration_lock(workspace_root, pid, oid) as state_path:
        current_rev = 0
        if state_path.exists():
            existing = _load_state_unlocked(state_path, pid, oid)
            current_rev = int(existing.get("revision", 0))
            if expected_revision is None:
                raise BatchOrchestrationError(
                    "already_exists",
                    f"Orchestration '{oid}' already exists (revision={current_rev}); "
                    "pass expected_revision to replace it",
                )
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )

        now = _now_iso()
        state: dict[str, Any] = {
            "schema_version": ORCHESTRATION_SCHEMA_VERSION,
            "project_id": pid,
            "orchestration_id": oid,
            "base_checkpoint_id": ckpt_id,
            "held_out_eval_id": eval_id,
            "eval_digest": ev_digest,
            "model_version": mod_ver,
            "scoring_version": score_ver,
            "pinned_versions": pinned_versions,
            "probe_first": True,
            "state": "awaiting_approval",
            "revision": current_rev + 1,
            "created_at": now,
            "updated_at": now,
            "created_by": actor_clean,
            "last_actor": actor_clean,
            "bundles": bundles_by_id,
            "execution_order": execution_order,
            "bundles_digest": bundles_digest,
            "not_run_bundles": [],
            "planned_budget_limit": norm_budget,
            "approval": None,
            "budget_spent": _zero_cost(),
            "attribution_complete": attribution_complete,
            "attribution_note": attribution_note,
            "idempotency_index": {},
            "safety_flags": dict(_SAFETY_FLAGS),
            "cancelled_by": None,
            "cancelled_reason": None,
            "cancelled_at": None,
            "history": [],
        }
        _sync_not_run_bundles(state)
        _append_history(
            state,
            "planned",
            actor_clean,
            {
                "base_checkpoint_id": ckpt_id,
                "execution_order": execution_order,
                "bundles_digest": bundles_digest,
                "attribution_complete": attribution_complete,
            },
        )
        _write_state(state_path, state)
    return state


def approve_batch_orchestration(
    workspace_root: Path | str,
    project_id: str,
    orchestration_id: str,
    *,
    human_actor: str,
    actor_kind: str,
    approved_bundle_ids: Sequence[str],
    expected_bundles_digest: str,
    budget_limit: Mapping[str, Any],
    via_mcp: bool = False,
    allowed_source_scopes: Sequence[str] | None = None,
    allowed_permissions: Sequence[str] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Record a single scoped human approval covering displayed bundles and budget."""
    if via_mcp:
        raise PermissionError("Batch orchestration approval cannot be granted via MCP")
    if actor_kind != "human":
        raise PermissionError("Batch orchestration approval requires actor_kind='human'")
    if not _is_valid_human_actor(human_actor):
        raise PermissionError("A non-agent human_actor is required to approve batch orchestration")

    pid = _safe_id(project_id, "project_id")
    oid = _safe_id(orchestration_id, "orchestration_id")
    actor_clean = human_actor.strip()
    norm_budget = _normalize_budget_limit(budget_limit)
    approved_ids = _normalize_str_list(list(approved_bundle_ids), "approved_bundle_ids")
    if not approved_ids:
        raise BatchOrchestrationError(
            "invalid_input", "approved_bundle_ids must be non-empty"
        )
    expected_digest = _require_non_empty_str(expected_bundles_digest, "expected_bundles_digest")
    allowed_sources = (
        set(_normalize_str_list(list(allowed_source_scopes), "allowed_source_scopes"))
        if allowed_source_scopes is not None
        else None
    )
    allowed_perms = (
        set(_normalize_str_list(list(allowed_permissions), "allowed_permissions"))
        if allowed_permissions is not None
        else None
    )

    with _orchestration_lock(workspace_root, pid, oid) as state_path:
        state = _load_state_unlocked(state_path, pid, oid)
        current_rev = int(state.get("revision", 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )
        if state["state"] == "cancelled":
            raise BatchOrchestrationError(
                "orchestration_cancelled", "Cannot approve a cancelled orchestration"
            )

        bundles = state["bundles"]
        unknown = [bid for bid in approved_ids if bid not in bundles]
        if unknown:
            raise BatchOrchestrationError(
                "unknown_bundle", f"Unknown bundle_id(s) in approval: {unknown}"
            )

        selected = [bundles[bid] for bid in approved_ids]
        displayed_digest = compute_bundles_digest(selected)
        if expected_digest != displayed_digest:
            raise BatchOrchestrationError(
                "bundle_digest_mismatch",
                "expected_bundles_digest does not match displayed bundles",
            )

        approved_set = set(approved_ids)
        halted_ids: list[str] = []
        active_approved: list[str] = []

        for bid in state["execution_order"]:
            b = bundles[bid]
            if bid not in approved_set:
                if b["status"] == "scheduled":
                    b["status"] = "not_run"
                    b["reason"] = "not_included_in_approval"
                continue
            if b["status"] == "not_run":
                continue

            violations: list[str] = []
            if allowed_sources is not None:
                bad_src = _scope_within(b["source_scope"], allowed_sources)
                if bad_src:
                    violations.append(f"source_scope_exceeded:{bad_src}")
            if allowed_perms is not None:
                bad_perm = _scope_within(b["permission_scope"], allowed_perms)
                if bad_perm:
                    violations.append(f"permission_exceeded:{bad_perm}")
            single_addition = {
                "wall_seconds": b["estimated_wall_seconds"],
                "gpu_minutes": b["estimated_gpu_minutes"],
                "cost_usd": b["estimated_cost_usd"],
                "calls": b["estimated_calls"],
            }
            budget_breaches = _budget_exceeds(_zero_cost(), single_addition, norm_budget)
            if budget_breaches:
                violations.append(f"budget_exceeded:{budget_breaches}")

            if violations:
                b["status"] = "halted_scope"
                b["reason"] = "; ".join(violations)
                halted_ids.append(bid)
                _block_transitive_dependents(
                    bundles, bid, f"blocked_by_halted_scope:{bid}"
                )
            elif b["status"] != "blocked_by_dependency":
                b["status"] = "approved"
                b["reason"] = "human_approved"
                active_approved.append(bid)

        now = _now_iso()
        state["approval"] = {
            "actor_kind": "human",
            "human_actor": actor_clean,
            "via_mcp": False,
            "approved_bundle_ids": approved_ids,
            "active_approved_bundle_ids": active_approved,
            "halted_bundle_ids": halted_ids,
            "bundles_digest": displayed_digest,
            "budget_limit": norm_budget,
            "allowed_source_scopes": sorted(allowed_sources) if allowed_sources is not None else None,
            "allowed_permissions": sorted(allowed_perms) if allowed_perms is not None else None,
            "approved_at": now,
            **dict(_SAFETY_FLAGS),
        }
        state["state"] = "approved" if active_approved else "halted"
        state["last_actor"] = actor_clean
        state["revision"] = current_rev + 1
        state["updated_at"] = now
        state["attribution_complete"], state["attribution_note"] = _compute_attribution(
            bundles, use_completed=False
        )
        _sync_not_run_bundles(state)
        _append_history(
            state,
            "approved",
            actor_clean,
            {
                "approved_bundle_ids": active_approved,
                "halted_bundle_ids": halted_ids,
                "bundles_digest": displayed_digest,
                "budget_limit": norm_budget,
            },
        )
        _write_state(state_path, state)
    return state


def _create_isolated_branch(
    *,
    project_id: str,
    orchestration_id: str,
    bundle_id: str,
    base_checkpoint_id: str,
    model_git_store: Any | None,
    branch_creator: Callable[[str, str, str, str], Mapping[str, Any]] | None,
) -> tuple[str, str, str]:
    branch_name = f"orch/{orchestration_id}/{bundle_id}"
    fork_idem = f"fork-{orchestration_id}-{bundle_id}"
    if model_git_store is not None:
        info = model_git_store.create_fork_branch(
            project_id,
            branch_name,
            from_checkpoint_id=base_checkpoint_id,
            idempotency_key=fork_idem,
        )
    elif branch_creator is not None:
        info = branch_creator(project_id, branch_name, base_checkpoint_id, fork_idem)
    else:
        digest = _sha256_text(f"{project_id}:{base_checkpoint_id}:{branch_name}")[:12]
        info = {
            "branch_id": f"branch-{digest}",
            "branch_name": branch_name,
            "forked_from_checkpoint_id": base_checkpoint_id,
        }
    branch_id = _require_non_empty_str(info.get("branch_id"), "branch.branch_id")
    forked_from = _require_non_empty_str(
        info.get("forked_from_checkpoint_id"), "branch.forked_from_checkpoint_id"
    )
    if forked_from != base_checkpoint_id:
        raise BatchOrchestrationError(
            "fork_base_mismatch",
            f"Fork branch '{branch_id}' originated from '{forked_from}', "
            f"expected '{base_checkpoint_id}'",
        )
    return branch_id, str(info.get("branch_name") or branch_name), forked_from


def _maybe_record_negative_results(
    workspace_root: Path | str, state: dict[str, Any]
) -> None:
    """Append negative results for completed non-control arms that do not beat control."""
    bundles = state["bundles"]
    control_scores = [
        float(b["score"])
        for b in bundles.values()
        if b["role"] == "control" and b["status"] == "completed" and b["score"] is not None and b["paired_measurement"]
    ]
    if not control_scores:
        return
    control_score = control_scores[0]
    project_id = state["project_id"]

    for b in bundles.values():
        if b["role"] == "control" or b["status"] != "completed":
            continue
        if not b["paired_measurement"] or b.get("negative_result_id"):
            continue
        score = b["score"]
        improved = b["improved_count"]
        regressed = b["regressed_count"]
        did_not_beat = score is not None and float(score) <= control_score
        more_regressed = (
            improved is not None and regressed is not None and int(regressed) > int(improved)
        )
        if not (did_not_beat or more_regressed):
            continue

        neg_id = f"neg-{_sha256_text(state['orchestration_id'] + ':' + b['bundle_id'])[:12]}"
        reason_code = "more_regressed_than_improved" if more_regressed else "did_not_beat_control"
        record = NegativeResultRecord(
            id=neg_id,
            claim_id=_safe_id(b.get("claim_id") or f"claim-{b['bundle_id']}", "claim_id"),
            hypothesis_id=str(b.get("hypothesis_id") or ""),
            summary=(
                f"Bundle '{b['bundle_id']}' ({','.join(b['method_ids'])}) did not beat "
                f"control on held-out eval '{state['held_out_eval_id']}' ({reason_code})."
            ),
            reason_code=reason_code,
            metrics={
                "control_score": control_score,
                "arm_score": score,
                "delta_vs_control": (float(score) - control_score) if score is not None else None,
                "improved_count": improved,
                "regressed_count": regressed,
                "held_out_eval_id": state["held_out_eval_id"],
                "eval_digest": state["eval_digest"],
                "model_version": state["model_version"],
                "scoring_version": state["scoring_version"],
            },
            reproduction_status="reproduced",
            scientific_outcome=(
                "refuted"
                if more_regressed or (score is not None and float(score) < control_score)
                else "null_result"
            ),
        )
        append_negative_result(workspace_root, project_id, record)
        b["negative_result_id"] = neg_id


def _recompute_orchestration_state(state: dict[str, Any]) -> None:
    if state["state"] == "cancelled":
        return
    statuses = [b["status"] for b in state["bundles"].values()]
    if any(s == "approved" for s in statuses):
        state["state"] = "running"
    elif any(s in ("failed", "blocked_by_dependency", "halted_scope", "halted_budget") for s in statuses):
        state["state"] = "completed_with_failures"
    elif all(s in ("completed", "not_run", "cancelled") for s in statuses):
        state["state"] = "completed"
    state["attribution_complete"], state["attribution_note"] = _compute_attribution(
        state["bundles"], use_completed=True
    )
    _sync_not_run_bundles(state)


def run_orchestration_bundle(
    workspace_root: Path | str,
    project_id: str,
    orchestration_id: str,
    bundle_id: str,
    *,
    idempotency_key: str,
    runner: Callable[[dict[str, Any]], Mapping[str, Any]],
    actor: str = "system",
    model_git_store: Any | None = None,
    branch_creator: Callable[[str, str, str, str], Mapping[str, Any]] | None = None,
    observed_source_scope: Sequence[str] | None = None,
    observed_code_digest: str | None = None,
    expected_revision: int | None = None,
    auto_record_negative: bool = True,
) -> dict[str, Any]:
    """Execute one approved bundle on an isolated Fork branch with idempotency and fault isolation."""
    pid = _safe_id(project_id, "project_id")
    oid = _safe_id(orchestration_id, "orchestration_id")
    bid = _safe_id(bundle_id, "bundle_id")
    idem_key = _require_non_empty_str(idempotency_key, "idempotency_key")
    actor_clean = _require_non_empty_str(actor, "actor")

    with _orchestration_lock(workspace_root, pid, oid) as state_path:
        state = _load_state_unlocked(state_path, pid, oid)

        # Idempotent replay runs BEFORE expected_revision so post-disconnect retries succeed.
        prior_ref = state["idempotency_index"].get(idem_key)
        if prior_ref is not None:
            if prior_ref["bundle_id"] != bid:
                raise BatchOrchestrationError(
                    "idempotency_conflict",
                    f"idempotency_key '{idem_key}' already bound to bundle '{prior_ref['bundle_id']}'",
                )
            replay = copy.deepcopy(state["bundles"][bid])
            replay["idempotent_replay"] = True
            return replay

        current_rev = int(state.get("revision", 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )
        if state["state"] == "cancelled":
            raise BatchOrchestrationError(
                "orchestration_cancelled", "Cannot execute bundle on a cancelled orchestration"
            )
        approval = state.get("approval")
        if not isinstance(approval, dict) or approval.get("actor_kind") != "human" or approval.get("via_mcp"):
            raise PermissionError("Orchestration lacks valid scoped human approval")

        bundles = state["bundles"]
        if bid not in bundles:
            raise BatchOrchestrationError("unknown_bundle", f"Unknown bundle_id: '{bid}'")
        bundle = bundles[bid]
        if bundle["status"] != "approved":
            raise BatchOrchestrationError(
                "bundle_not_runnable",
                f"Bundle '{bid}' is in status '{bundle['status']}' and cannot run",
            )

        now = _now_iso()
        # Runtime scope / code digest drift check halts ONLY this bundle + dependents.
        scope_violations: list[str] = []
        if observed_code_digest is not None and observed_code_digest != bundle["code_digest"]:
            scope_violations.append("code_digest_mismatch")
        if observed_source_scope is not None:
            obs = _normalize_str_list(list(observed_source_scope), "observed_source_scope")
            allowed_src = set(approval["allowed_source_scopes"]) if approval.get("allowed_source_scopes") is not None else set(bundle["source_scope"])
            bad = _scope_within(obs, allowed_src)
            if bad:
                scope_violations.append(f"source_scope_exceeded:{bad}")
        if scope_violations:
            bundle["status"] = "halted_scope"
            bundle["reason"] = "; ".join(scope_violations)
            bundle["actor"] = actor_clean
            bundle["executed_at"] = now
            bundle["idempotency_key"] = idem_key
            _block_transitive_dependents(bundles, bid, f"blocked_by_halted_scope:{bid}")
            state["idempotency_index"][idem_key] = {"bundle_id": bid}
            state["revision"] = current_rev + 1
            state["updated_at"] = now
            state["last_actor"] = actor_clean
            _recompute_orchestration_state(state)
            _append_history(state, "bundle_halted_scope", actor_clean, {"bundle_id": bid, "violations": scope_violations})
            _write_state(state_path, state)
            result = copy.deepcopy(bundle)
            result["idempotent_replay"] = False
            return result

        # A group may have been halted after human approval.
        compat, ledger = _auto_load_compat_and_conflicts(workspace_root, pid, None, None, None, None)
        _check_df153_compatibility([bundle], compat)
        _check_df155_halted_groups([bundle], ledger)

        # Dependency readiness check.
        unmet = [dep for dep in bundle["depends_on"] if bundles[dep]["status"] != "completed"]
        if unmet:
            bundle["status"] = "blocked_by_dependency"
            bundle["reason"] = f"dependency_failed_or_incomplete: {', '.join(unmet)}"
            bundle["blocked_by"] = unmet
            bundle["actor"] = actor_clean
            bundle["executed_at"] = now
            bundle["idempotency_key"] = idem_key
            state["idempotency_index"][idem_key] = {"bundle_id": bid}
            state["revision"] = current_rev + 1
            state["updated_at"] = now
            state["last_actor"] = actor_clean
            _recompute_orchestration_state(state)
            _append_history(state, "bundle_blocked", actor_clean, {"bundle_id": bid, "blocked_by": unmet})
            _write_state(state_path, state)
            result = copy.deepcopy(bundle)
            result["idempotent_replay"] = False
            return result

        # Pre-dispatch remaining budget check.
        budget_limit = approval["budget_limit"]
        est_add = {
            "wall_seconds": bundle["estimated_wall_seconds"],
            "gpu_minutes": bundle["estimated_gpu_minutes"],
            "cost_usd": bundle["estimated_cost_usd"],
            "calls": bundle["estimated_calls"],
        }
        pre_breaches = _budget_exceeds(state["budget_spent"], est_add, budget_limit)
        if pre_breaches:
            bundle["status"] = "halted_budget"
            bundle["reason"] = f"budget_exceeded: {'; '.join(pre_breaches)}"
            bundle["actor"] = actor_clean
            bundle["executed_at"] = now
            bundle["idempotency_key"] = idem_key
            _block_transitive_dependents(bundles, bid, f"blocked_by_budget:{bid}")
            state["idempotency_index"][idem_key] = {"bundle_id": bid}
            state["revision"] = current_rev + 1
            state["updated_at"] = now
            state["last_actor"] = actor_clean
            _recompute_orchestration_state(state)
            _append_history(state, "bundle_halted_budget", actor_clean, {"bundle_id": bid, "breaches": pre_breaches})
            _write_state(state_path, state)
            result = copy.deepcopy(bundle)
            result["idempotent_replay"] = False
            return result

        branch_id, branch_name, forked_from = _create_isolated_branch(
            project_id=pid,
            orchestration_id=oid,
            bundle_id=bid,
            base_checkpoint_id=state["base_checkpoint_id"],
            model_git_store=model_git_store,
            branch_creator=branch_creator,
        )
        existing_branches = {
            b["branch_id"]
            for other_id, b in bundles.items()
            if other_id != bid and b.get("branch_id")
        }
        if branch_id in existing_branches:
            raise BatchOrchestrationError(
                "branch_collision",
                f"Fork branch '{branch_id}' is already assigned to another arm",
            )

        bundle["branch_id"] = branch_id
        bundle["branch_name"] = branch_name
        bundle["forked_from_checkpoint_id"] = forked_from
        bundle["idempotency_key"] = idem_key
        bundle["attempts"] = int(bundle.get("attempts", 0)) + 1
        bundle["actor"] = actor_clean
        bundle["executed_at"] = now

        context = {
            "project_id": pid,
            "orchestration_id": oid,
            "bundle_id": bid,
            "role": bundle["role"],
            "method_ids": list(bundle["method_ids"]),
            "branch_id": branch_id,
            "branch_name": branch_name,
            "base_checkpoint_id": state["base_checkpoint_id"],
            "forked_from_checkpoint_id": forked_from,
            "held_out_eval_id": state["held_out_eval_id"],
            "eval_digest": state["eval_digest"],
            "model_version": state["model_version"],
            "scoring_version": state["scoring_version"],
            "budget_limit": copy.deepcopy(budget_limit),
            "budget_spent": copy.deepcopy(state["budget_spent"]),
            "idempotency_key": idem_key,
            "actor": actor_clean,
            "safety_flags": dict(_SAFETY_FLAGS),
        }

        try:
            output = runner(context)
            if not isinstance(output, Mapping):
                raise BatchOrchestrationError(
                    "invalid_runner_output", "runner must return a mapping"
                )
            _validate_safety_flags(output)
        except Exception as exc:  # noqa: BLE001 - intentional fault isolation per bundle
            bundle["status"] = "failed"
            bundle["error"] = f"{type(exc).__name__}: {exc}"
            bundle["reason"] = "execution_failed"
            _block_transitive_dependents(bundles, bid, f"blocked_by_failure:{bid}")
            state["idempotency_index"][idem_key] = {"bundle_id": bid}
            state["revision"] = current_rev + 1
            state["updated_at"] = _now_iso()
            state["last_actor"] = actor_clean
            _recompute_orchestration_state(state)
            _append_history(state, "bundle_failed", actor_clean, {"bundle_id": bid, "error": bundle["error"]})
            _write_state(state_path, state)
            result = copy.deepcopy(bundle)
            result["idempotent_replay"] = False
            return result

        raw_cost = output.get("cost_summary") or {}
        cost_summary = {
            "wall_seconds": _require_nonneg_float(raw_cost.get("wall_seconds"), "cost_summary.wall_seconds", default=bundle["estimated_wall_seconds"]),
            "gpu_minutes": _require_nonneg_float(raw_cost.get("gpu_minutes"), "cost_summary.gpu_minutes", default=bundle["estimated_gpu_minutes"]),
            "cost_usd": _require_nonneg_float(raw_cost.get("cost_usd"), "cost_summary.cost_usd", default=bundle["estimated_cost_usd"]),
            "calls": _require_nonneg_int(raw_cost.get("calls"), "cost_summary.calls", default=bundle["estimated_calls"]),
        }
        post_breaches = _budget_exceeds(state["budget_spent"], cost_summary, budget_limit)

        state["budget_spent"]["wall_seconds"] += cost_summary["wall_seconds"]
        state["budget_spent"]["gpu_minutes"] += cost_summary["gpu_minutes"]
        state["budget_spent"]["cost_usd"] += cost_summary["cost_usd"]
        state["budget_spent"]["calls"] += cost_summary["calls"]
        bundle["cost_summary"] = cost_summary

        bundle["held_out_eval_id"] = str(output.get("held_out_eval_id") or state["held_out_eval_id"])
        bundle["eval_digest"] = str(output.get("eval_digest") or state["eval_digest"])
        bundle["model_version"] = str(output.get("model_version") or state["model_version"])
        bundle["scoring_version"] = str(output.get("scoring_version") or state["scoring_version"])

        if output.get("score") is not None:
            raw_score = output["score"]
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)) or not math.isfinite(float(raw_score)):
                raise BatchOrchestrationError("invalid_runner_output", "score must be a finite number")
            bundle["score"] = float(raw_score)
        if output.get("improved_count") is not None:
            bundle["improved_count"] = _require_nonneg_int(output["improved_count"], "improved_count")
        if output.get("regressed_count") is not None:
            bundle["regressed_count"] = _require_nonneg_int(output["regressed_count"], "regressed_count")
        if output.get("sample_count") is not None:
            bundle["sample_count"] = _require_nonneg_int(output["sample_count"], "sample_count")
        bundle["paired_measurement"] = bool(
            output.get("paired_measurement")
            if output.get("paired_measurement") is not None
            else (
                bundle["score"] is not None
                and bundle["improved_count"] is not None
                and bundle["regressed_count"] is not None
            )
        )

        ev_refs = output.get("evidence_refs") or []
        norm_ev: list[dict[str, Any]] = []
        for item in ev_refs:
            if isinstance(item, Mapping) and item.get("id") and item.get("kind") and _is_sha256_hex(item.get("sha256")):
                entry: dict[str, Any] = {
                    "id": str(item["id"]),
                    "kind": str(item["kind"]),
                    "sha256": str(item["sha256"]),
                }
                if item.get("path"):
                    entry["path"] = str(item["path"])
                norm_ev.append(entry)
        bundle["evidence_refs"] = norm_ev

        if post_breaches:
            bundle["status"] = "halted_budget"
            bundle["reason"] = f"budget_exceeded_runtime: {'; '.join(post_breaches)}"
            _block_transitive_dependents(bundles, bid, f"blocked_by_budget:{bid}")
            event = "bundle_halted_budget"
        else:
            bundle["status"] = "completed"
            bundle["reason"] = "completed"
            event = "bundle_completed"
            if auto_record_negative:
                _maybe_record_negative_results(workspace_root, state)

        state["idempotency_index"][idem_key] = {"bundle_id": bid}
        state["revision"] = current_rev + 1
        state["updated_at"] = _now_iso()
        state["last_actor"] = actor_clean
        _recompute_orchestration_state(state)
        _append_history(
            state,
            event,
            actor_clean,
            {
                "bundle_id": bid,
                "branch_id": branch_id,
                "status": bundle["status"],
                "score": bundle["score"],
                "cost_summary": cost_summary,
            },
        )
        _write_state(state_path, state)
        result = copy.deepcopy(bundle)
        result["idempotent_replay"] = False
        return result


def execute_orchestration(
    workspace_root: Path | str,
    project_id: str,
    orchestration_id: str,
    *,
    runner: Callable[[dict[str, Any]], Mapping[str, Any]],
    actor: str = "system",
    model_git_store: Any | None = None,
    branch_creator: Callable[[str, str, str, str], Mapping[str, Any]] | None = None,
    idempotency_keys: Mapping[str, str] | None = None,
    auto_record_negative: bool = True,
) -> dict[str, Any]:
    """Run all approved bundles in probe-first order with fault isolation."""
    initial = load_batch_orchestration(workspace_root, project_id, orchestration_id)
    for bid in initial["execution_order"]:
        current = load_batch_orchestration(workspace_root, project_id, orchestration_id)
        if current["state"] == "cancelled":
            break
        if current["bundles"][bid]["status"] != "approved":
            continue
        idem = (
            idempotency_keys[bid]
            if idempotency_keys and bid in idempotency_keys
            else f"{orchestration_id}:{bid}:exec"
        )
        run_orchestration_bundle(
            workspace_root,
            project_id,
            orchestration_id,
            bid,
            idempotency_key=idem,
            runner=runner,
            actor=actor,
            model_git_store=model_git_store,
            branch_creator=branch_creator,
            auto_record_negative=auto_record_negative,
        )
    return load_batch_orchestration(workspace_root, project_id, orchestration_id)


def cancel_orchestration(
    workspace_root: Path | str,
    project_id: str,
    orchestration_id: str,
    *,
    actor: str,
    reason: str = "cancelled_by_user",
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Cancel pending bundles safely while preserving all completed arm results and history."""
    pid = _safe_id(project_id, "project_id")
    oid = _safe_id(orchestration_id, "orchestration_id")
    actor_clean = _require_non_empty_str(actor, "actor")
    reason_clean = _require_non_empty_str(reason, "reason")

    with _orchestration_lock(workspace_root, pid, oid) as state_path:
        state = _load_state_unlocked(state_path, pid, oid)
        current_rev = int(state.get("revision", 0))
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )
        now = _now_iso()
        cancelled_bundles: list[str] = []
        for bid, bundle in state["bundles"].items():
            if bundle["status"] in ("scheduled", "approved"):
                bundle["status"] = "cancelled"
                bundle["reason"] = f"cancelled: {reason_clean}"
                cancelled_bundles.append(bid)
        state["state"] = "cancelled"
        state["cancelled_by"] = actor_clean
        state["cancelled_reason"] = reason_clean
        state["cancelled_at"] = now
        state["last_actor"] = actor_clean
        state["revision"] = current_rev + 1
        state["updated_at"] = now
        state["attribution_complete"], state["attribution_note"] = _compute_attribution(
            state["bundles"], use_completed=True
        )
        _sync_not_run_bundles(state)
        _append_history(
            state,
            "cancelled",
            actor_clean,
            {"reason": reason_clean, "cancelled_bundles": cancelled_bundles},
        )
        _write_state(state_path, state)
    return state


def held_out_spec(workspace_root, project_id, *, held_out):
    """Pin the exact prompts, targets, order and unique IDs before approving a plan."""
    if not isinstance(held_out, list) or not held_out:
        raise ValueError("Provide a nonempty held_out array")
    seen = set()
    for row in held_out:
        if not isinstance(row, dict) or set(row) != {"id", "prompt", "expected"}:
            raise ValueError("Held-out rows require id, prompt, expected")
        if not all(isinstance(v, str) and v.strip() for v in row.values()) or row["id"] in seen:
            raise ValueError("Held-out rows require nonempty strings and unique IDs")
        seen.add(row["id"])
    return {"eval_digest": _sha256_obj(held_out), "scoring_version": "exact-match-v1"}


def _paired_predictions(store, pid, state, arm, targets):
    from ..security.paths import open_artifact_file

    branch = store.get_branch(pid, arm["branch_name"])
    head = branch["head_checkpoint_id"]
    base = state["base_checkpoint_id"]
    checkpoint = store.get_checkpoint(pid, head)
    if (
        branch["branch_id"] != arm["branch_id"]
        or branch["forked_from_checkpoint_id"] != base
        or checkpoint["branch_id"] != branch["branch_id"]
        or checkpoint["is_draft"]
        or base not in {m["checkpoint_id"] for m in store.trace_checkpoint_ancestry(pid, head)}
        or checkpoint["base_model"]["sha256"] != state["model_version"]
        or "eval" not in arm["permission_scope"]
    ):
        raise ValueError(f"Invalid evaluation scope for {arm['bundle_id']}")
    files = [f for f in checkpoint["output_artifacts"] if f.get("name") == "predictions.json"]
    if len(files) != 1 or files[0].get("storage") != "managed_blob":
        raise ValueError(f"Missing managed predictions.json for {arm['bundle_id']}")
    digest = files[0]["sha256"]
    if not _is_sha256_hex(digest):
        raise ValueError("Invalid prediction digest")
    with open_artifact_file(store.blob_root / "sha256" / digest[:2] / digest) as stream:
        raw = stream.read(16_777_217)
    if len(raw) > 16_777_216 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Prediction file too large or changed")
    report = json.loads(raw)
    if not isinstance(report, dict):
        raise TypeError("Invalid prediction report")
    pins = {
        "eval_digest": state["eval_digest"], "held_out_eval_id": state["held_out_eval_id"],
        "model_version": state["model_version"], "branch_id": arm["branch_id"],
        "code_digest": arm["code_digest"], "base_checkpoint_id": base,
        "adapter_sha256": (checkpoint["adapter_ref"] or {}).get("sha256"),
    }
    if any(k not in report or report[k] != v for k, v in pins.items()):
        raise ValueError("Prediction provenance mismatch")
    predictions = report.get("predictions")
    if not isinstance(predictions, dict) or predictions.keys() != targets.keys() or not all(
        isinstance(pred, str) for pred in predictions.values()
    ):
        raise ValueError("Predictions must cover the same held-out IDs exactly")
    passed = {key for key, expected in targets.items() if predictions[key].strip() == expected.strip()}
    return passed, {"id": head, "kind": "checkpoint_predictions", "sha256": digest}


def measure_orchestration(workspace_root, project_id, orchestration_id, *, expected_revision, held_out):
    """Rescore immutable branch outputs. Never accept caller-supplied aggregate metrics."""
    from time import monotonic

    from ..labs.model_git import ModelGitStore
    from ..security.paths import reject_link_ancestors
    from ..security.project_gate import verify_project_target
    from ..studio.fork_history_ops import resolve_model_git_db_path

    pins = held_out_spec(workspace_root, project_id, held_out=held_out)
    targets = {row["id"]: row["expected"] for row in held_out}
    pid = _safe_id(project_id)
    oid = _safe_id(orchestration_id)
    workspace = Path(workspace_root).absolute()
    identity = verify_project_target(workspace, require_persisted_identity=True)
    db = resolve_model_git_db_path(workspace)
    reject_link_ancestors(db)
    if not db.is_file():
        raise ValueError("Missing Studio model store")
    with _orchestration_lock(workspace_root, pid, oid) as path:
        state = _load_state_unlocked(path, pid, oid)
        if type(expected_revision) is not int or state["revision"] != expected_revision:
            raise RevisionConflictError("Stale batch revision")
        if any(state[k] != v for k, v in pins.items()):
            raise ValueError("Held-out digest or scorer mismatch")
        if state["state"] not in ("completed", "completed_with_failures") or state.get("measurement"):
            raise ValueError("Require a finished, unmeasured batch")
        arms = [b for b in state["bundles"].values() if b["status"] == "completed"]
        controls = [b for b in arms if b["role"] == "control"]
        if len(controls) != 1 or len(arms) < 2:
            raise ValueError("Require one completed control and at least one candidate")
        approval = state["approval"]
        if approval["actor_kind"] != "human" or approval["via_mcp"] or any(
            arm["bundle_id"] not in approval["active_approved_bundle_ids"] for arm in arms
        ):
            raise PermissionError("Batch scope is not approved")
        if any(
            arm[k] != state[k] for arm in arms
            for k in ("held_out_eval_id", "eval_digest", "model_version", "scoring_version")
        ):
            raise ValueError("Evaluation pins changed after approval")
        start = monotonic()
        with ModelGitStore(db) as store:
            base = store.get_checkpoint(identity.project_id, state["base_checkpoint_id"])
            if base["base_model"]["sha256"] != state["model_version"]:
                raise ValueError("Pin model_version to the base model SHA-256")
            measured = {}
            for arm in arms:
                measured[arm["bundle_id"]] = _paired_predictions(
                    store, identity.project_id, state, arm, targets
                )
        elapsed = monotonic() - start
        if _budget_exceeds(state["budget_spent"], {**_zero_cost(), "wall_seconds": elapsed},
                           state["approval"]["budget_limit"]):
            raise ValueError("Insufficient wall budget for scoring")
        state["budget_spent"]["wall_seconds"] += elapsed
        baseline = measured[controls[0]["bundle_id"]][0]
        for arm in arms:
            passed, ref = measured[arm["bundle_id"]]
            arm.update(
                probe_score=arm["score"], score=len(passed) / len(targets), sample_count=len(targets),
                improved_count=len(passed - baseline), regressed_count=len(baseline - passed),
                paired_measurement=True, evidence_refs=[*arm["evidence_refs"], ref],
                measured_checkpoint_id=ref["id"],
            )
        state["measurement"] = {"source": "checkpoint_predictions", "scoring_seconds": elapsed}
        state["revision"] += 1
        state["updated_at"] = _now_iso()
        _append_history(state, "paired_measurement", "human", state["measurement"])
        _write_state(path, state)
    return summarize_orchestration_comparison(workspace_root, pid, oid)


def summarize_orchestration_comparison(
    workspace_root: Path | str,
    project_id: str,
    orchestration_id: str,
    *,
    expected_held_out_eval_id: str | None = None,
    expected_eval_digest: str | None = None,
    expected_model_version: str | None = None,
    expected_scoring_version: str | None = None,
) -> dict[str, Any]:
    """Compare completed arms on fixed pinned eval/model/scoring with DF-126 scope."""
    state = load_batch_orchestration(workspace_root, project_id, orchestration_id)
    pinned_eval = state["held_out_eval_id"]
    pinned_digest = state["eval_digest"]
    pinned_model = state["model_version"]
    pinned_scoring = state["scoring_version"]

    if expected_held_out_eval_id is not None and expected_held_out_eval_id != pinned_eval:
        raise BatchOrchestrationError(
            "comparison_mismatch",
            f"held_out_eval_id mismatch: expected {expected_held_out_eval_id!r}, got {pinned_eval!r}",
        )
    if expected_eval_digest is not None and expected_eval_digest != pinned_digest:
        raise BatchOrchestrationError(
            "comparison_mismatch",
            f"eval_digest mismatch: expected {expected_eval_digest!r}, got {pinned_digest!r}",
        )
    if expected_model_version is not None and expected_model_version != pinned_model:
        raise BatchOrchestrationError(
            "comparison_mismatch",
            f"model_version mismatch: expected {expected_model_version!r}, got {pinned_model!r}",
        )
    if expected_scoring_version is not None and expected_scoring_version != pinned_scoring:
        raise BatchOrchestrationError(
            "comparison_mismatch",
            f"scoring_version mismatch: expected {expected_scoring_version!r}, got {pinned_scoring!r}",
        )

    completed_bundles = [
        state["bundles"][bid]
        for bid in state["execution_order"]
        if state["bundles"][bid]["status"] == "completed"
    ]
    for b in completed_bundles:
        if (
            b["held_out_eval_id"] != pinned_eval
            or b["eval_digest"] != pinned_digest
            or b["model_version"] != pinned_model
            or b["scoring_version"] != pinned_scoring
        ):
            raise BatchOrchestrationError(
                "comparison_mismatch",
                f"Arm '{b['bundle_id']}' used mismatched eval/model/scoring pins "
                f"(eval={b['held_out_eval_id']}, digest={b['eval_digest']}, "
                f"model={b['model_version']}, scoring={b['scoring_version']})",
            )

    control_bundle = next((b for b in completed_bundles if b["role"] == "control"), None)
    control_score = control_bundle["score"] if control_bundle and control_bundle["paired_measurement"] else None

    arms: list[dict[str, Any]] = []
    evidence_refs: list[dict[str, Any]] = []
    sample_counts: list[int] = []
    non_control_conclusions: list[str] = []

    for bid in state["execution_order"]:
        b = state["bundles"][bid]
        delta: float | None = None
        conclusion = "UNVERIFIED"
        if b["status"] == "completed":
            if b["paired_measurement"] and b["score"] is not None and control_score is not None:
                delta = float(b["score"]) - float(control_score)
            if b["role"] == "control":
                conclusion = "baseline" if (b["score"] is not None and b["paired_measurement"]) else "UNVERIFIED"
            elif (
                b["paired_measurement"]
                and b["score"] is not None
                and control_score is not None
                and b["improved_count"] is not None
                and b["regressed_count"] is not None
            ):
                if float(b["score"]) > float(control_score) and int(b["improved_count"]) >= int(b["regressed_count"]):
                    conclusion = "improved"
                elif float(b["score"]) < float(control_score) or int(b["regressed_count"]) > int(b["improved_count"]):
                    conclusion = "regressed"
                else:
                    conclusion = "no_improvement"
            else:
                conclusion = "UNVERIFIED"
            non_control_conclusions.append(conclusion) if b["role"] != "control" else None
            if b["sample_count"] is not None:
                sample_counts.append(int(b["sample_count"]))
            evidence_refs.extend(b.get("evidence_refs") or [])

        arms.append(
            {
                "bundle_id": bid,
                "role": b["role"],
                "method_ids": list(b["method_ids"]),
                "status": b["status"],
                "branch_id": b["branch_id"],
                "forked_from_checkpoint_id": b["forked_from_checkpoint_id"],
                "cost_summary": copy.deepcopy(b["cost_summary"]),
                "score": b["score"],
                "delta_vs_control": delta,
                "measured_checkpoint_id": b.get("measured_checkpoint_id"),
                "improved_count": b["improved_count"],
                "regressed_count": b["regressed_count"],
                "sample_count": b["sample_count"],
                "paired_measurement": b["paired_measurement"],
                "conclusion": conclusion,
                "negative_result_id": b.get("negative_result_id"),
            }
        )

    attribution_complete, attribution_note = _compute_attribution(
        state["bundles"], use_completed=True
    )

    if any(c == "improved" for c in non_control_conclusions):
        overall_conclusion = "improved"
    elif not non_control_conclusions or all(c == "UNVERIFIED" for c in non_control_conclusions):
        overall_conclusion = "UNVERIFIED"
    elif all(c == "regressed" for c in non_control_conclusions if c != "UNVERIFIED"):
        overall_conclusion = "regressed"
    else:
        overall_conclusion = "no_improvement"

    # Build deterministic DF-126 verification_scope record.
    state_digest = _sha256_obj(
        {
            "orchestration_id": state["orchestration_id"],
            "revision": state["revision"],
            "bundles_digest": state["bundles_digest"],
        }
    )
    not_checked = [
        f"not_run:{item['bundle_id']} ({item['reason']})"
        for item in state["not_run_bundles"]
    ]
    if not attribution_complete:
        not_checked.append("full_factorial_attribution_incomplete")
    not_checked.extend(["auto_research_idle", "rented_gpu", "model_swap", "weight_merge"])

    if not evidence_refs and any(c != "UNVERIFIED" for c in non_control_conclusions):
        evidence_refs = [
            {
                "id": f"orch-{state['orchestration_id']}-rev-{state['revision']}",
                "kind": "orchestration_state",
                "sha256": state_digest,
            }
        ]

    if state.get("measurement"):
        not_checked.extend(["prediction_generation", "training_holdout_overlap"])
    if overall_conclusion == "UNVERIFIED" or not evidence_refs:
        scope_verdict = "UNVERIFIED"
    elif state.get("measurement") or not attribution_complete or any(b["status"] == "failed" for b in state["bundles"].values()):
        scope_verdict = "INCONCLUSIVE"
    elif overall_conclusion == "improved":
        scope_verdict = "PASS"
    else:
        scope_verdict = "FAIL"

    raw_scope = build_verification_scope(
        method="paper2exec_batch_orchestration",
        inputs=[
            {
                "role": "orchestration_plan",
                "path_or_id": f"research_map/orchestrations/{state['project_id']}/{state['orchestration_id']}.json",
                "sha256": state_digest,
            }
        ],
        versions=dict(state["pinned_versions"]),
        assumptions=[
            "All compared arms share the exact same base_checkpoint_id.",
            "All compared arms share pinned held_out_eval_id, eval_digest, model_version, and scoring_version.",
        ],
        sample_count=min(sample_counts) if sample_counts else 0,
        split=f"held_out:{pinned_eval}",
        holdout_isolated=not state.get("measurement") and overall_conclusion != "UNVERIFIED",
        not_checked=not_checked,
        verdict=scope_verdict,
        evidence_refs=evidence_refs,
    )
    validated_scope = validate_verification_scope(raw_scope, verify_digest=True)

    return {
        "project_id": state["project_id"],
        "orchestration_id": state["orchestration_id"],
        "base_checkpoint_id": state["base_checkpoint_id"],
        "held_out_eval_id": pinned_eval,
        "eval_digest": pinned_digest,
        "model_version": pinned_model,
        "scoring_version": pinned_scoring,
        "arms": arms,
        "measurement": state.get("measurement"),
        "not_run_bundles": list(state["not_run_bundles"]),
        "attribution_complete": attribution_complete,
        "attribution_note": attribution_note,
        "total_cost_summary": copy.deepcopy(state["budget_spent"]),
        "overall_conclusion": overall_conclusion,
        "verification_scope": validated_scope,
        "safety_flags": dict(_SAFETY_FLAGS),
    }


__all__ = [
    "ORCHESTRATION_SCHEMA_VERSION",
    "BatchOrchestrationError",
    "approve_batch_orchestration",
    "cancel_orchestration",
    "compute_bundles_digest",
    "execute_orchestration",
    "load_batch_orchestration",
    "plan_batch_orchestration",
    "run_orchestration_bundle",
    "summarize_orchestration_comparison",
]
