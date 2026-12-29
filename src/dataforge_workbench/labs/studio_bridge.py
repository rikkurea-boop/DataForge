"""Thin adapter bridge connecting labs/ workflows to studio/ and impact/."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dataforge_workbench.impact.gate import ImpactGatePolicy, evaluate_impact_gate
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.recipes import (
    JobPlan,
    RecipeCapabilities,
    RecipeRegistry,
    build_default_recipe_registry,
)
from dataforge_workbench.studio.surgery_policy import check_tensor_surgery_allowed

from .intelligence_lab import IntelligenceLabSession
from .model_git import ModelGitStore
from .multi_adapter import AdapterSpec, compose_adapters
from .node_graph import NodeGraph


def compile_node_graph_recipes(
    graph: NodeGraph,
    *,
    capabilities: RecipeCapabilities,
    bundle_lookup: Mapping[str, Any],
    registry: RecipeRegistry | None = None,
) -> dict[str, JobPlan]:
    """Validate DAG acyclicity and compile every ``recipe`` node via RecipeRegistry."""
    order = graph.topological_order()
    reg = registry or build_default_recipe_registry()
    compiled: dict[str, JobPlan] = {}
    for node_id in order:
        spec = graph.nodes[node_id]
        if spec.op != "recipe":
            continue
        cfg = spec.config
        task = str(cfg["task"])
        model_family = str(cfg["model_family"])
        bundle_key = str(cfg.get("bundle_id") or "")
        bundle = bundle_lookup.get(bundle_key, cfg.get("bundle"))
        if bundle is None:
            raise StudioError("DF618", f"Node '{node_id}' missing bundle reference {bundle_key!r}")
        options = dict(cfg.get("options") or {})
        compiled[node_id] = reg.compile(
            task=task,
            model_family=model_family,
            bundle=bundle,
            capabilities=capabilities,
            options=options,
        )
    return compiled


def verify_adapter_composition_policy(
    adapters: Sequence[AdapterSpec],
    *,
    model_family: str,
    target_tensors: Sequence[str],
    allow_unsafe_override: bool = False,
    work_dir: Any = None,
    source_artifact: Any = None,
) -> dict[str, Any]:
    """Check target tensors against fail-closed surgery policy before optional composition."""
    decisions = []
    blocked = []
    for tensor in target_tensors:
        res = check_tensor_surgery_allowed(
            tensor,
            model_family=model_family,
            operation="adapter_compose",
            allow_unsafe_override=allow_unsafe_override,
        )
        decisions.append(res.to_dict())
        if not res.allowed:
            blocked.append(res.to_dict())
    if blocked:
        return {
            "allowed": False,
            "model_family": model_family,
            "composition": None,
            "decisions": decisions,
            "blocked": blocked,
        }
    composed = None
    if work_dir is not None and source_artifact is not None:
        composed = compose_adapters(
            list(adapters),
            work_dir=work_dir,
            source_artifact=source_artifact,
        )
    return {
        "allowed": True,
        "model_family": model_family,
        "composition": composed,
        "decisions": decisions,
        "blocked": [],
    }


def gate_intelligence_stage(
    session: IntelligenceLabSession,
    stage: str,
    comparison: dict[str, Any],
    *,
    policy: ImpactGatePolicy | None = None,
    xray: dict[str, Any] | None = None,
    store: ModelGitStore | None = None,
    commit_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate Impact Gate for an IntelligenceLab stage and persist evidence."""
    gate_result = evaluate_impact_gate(comparison, policy=policy, xray=xray)
    verdict = str(gate_result.get("verdict") or "INCONCLUSIVE")
    summary = f"Impact gate verdict={verdict} for stage={stage}"
    rec = session.record_stage(stage, summary, evidence={"gate": gate_result})
    if store is not None and commit_id is not None:
        score = {"PASS": 1.0, "INCONCLUSIVE": 0.5, "FAIL": 0.0}.get(verdict, 0.0)
        store.record_evaluation(
            f"{session.session_id}:{stage}",
            commit_id,
            f"impact_gate.{stage}",
            score,
        )
    return {"verdict": verdict, "gate": gate_result, "stage_record": rec}


def fork_checkpoint_branch(
    store: ModelGitStore,
    *,
    project_id: str,
    branch_name: str,
    from_checkpoint_id: str,
    idempotency_key: str | None = None,
    create_draft: bool = False,
    draft_name: str | None = None,
    draft_config_patch: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Thin bridge creating a project-scoped fork branch via ModelGitStore (DF-148)."""
    return store.fork_branch(
        project_id,
        branch_name,
        from_checkpoint_id,
        idempotency_key=idempotency_key,
        create_draft=create_draft,
        draft_name=draft_name,
        draft_config_patch=draft_config_patch,
    )


def save_verified_checkpoint(
    store: ModelGitStore,
    *,
    project_id: str,
    branch_name: str,
    dataset: Mapping[str, Any],
    base_model: Mapping[str, Any] | Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Save an immutable checkpoint and return both commit result and integrity check."""
    result = store.save_checkpoint(
        project_id,
        branch_name,
        dataset=dataset,
        base_model=base_model,
        **kwargs,
    )
    integrity = store.verify_checkpoint_integrity(project_id, result["checkpoint_id"])
    return {**result, "integrity": integrity}


def prepare_fork_training_dispatch(
    store: ModelGitStore,
    **kwargs: Any,
) -> Any:
    """Thin bridge preparing an immutable, fail-closed DF-149 fork training target."""
    from dataforge_workbench.studio.fork_resume import prepare_fork_training

    return prepare_fork_training(store, **kwargs)


def finalize_fork_training_dispatch(
    store: ModelGitStore,
    target: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Thin bridge finalizing a bound DF-149 fork training run with head-drift quarantine."""
    from dataforge_workbench.studio.fork_resume import finalize_fork_training

    return finalize_fork_training(store, target, **kwargs)


def scope_fork_agent_context(
    store: ModelGitStore,
    **kwargs: Any,
) -> dict[str, Any]:
    """Thin bridge returning strictly project- and branch-scoped lineage context for agents."""
    from dataforge_workbench.studio.fork_resume import build_scoped_branch_context

    return build_scoped_branch_context(store, **kwargs)
