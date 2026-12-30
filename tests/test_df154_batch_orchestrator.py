"""Tests for DF-154: Fork-based Paper2Exec batch experiment orchestrator."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.impact.verification_scope import validate_verification_scope
from dataforge_workbench.labs import ModelGitStore
from dataforge_workbench.research_map.batch_orchestrator import (
    BatchOrchestrationError,
    approve_batch_orchestration,
    cancel_orchestration,
    compute_bundles_digest,
    execute_orchestration,
    load_batch_orchestration,
    plan_batch_orchestration,
    run_orchestration_bundle,
    summarize_orchestration_comparison,
)
from dataforge_workbench.research_map.compatibility import (
    EvidenceRef,
    MethodSpec,
    ProjectConstraints,
    WeightRegionAccess,
    save_compatibility_plan,
)
from dataforge_workbench.research_map.conflict_resolution import (
    ConflictDescriptor,
    ConflictingRequirement,
    explain_and_halt,
)
from dataforge_workbench.research_map.discovery import list_negative_results
from dataforge_workbench.research_map.store import RevisionConflictError

EVAL_DIGEST = hashlib.sha256(b"held-out-eval-v1").hexdigest()
EV_REF_A = hashlib.sha256(b"evidence-arm-a").hexdigest()
EV_REF_B = hashlib.sha256(b"evidence-arm-b").hexdigest()
EV_REF_AB = hashlib.sha256(b"evidence-arm-ab").hexdigest()
EV_REF_CTRL = hashlib.sha256(b"evidence-control").hexdigest()


def _factorial_bundles() -> list[dict[str, Any]]:
    return [
        {
            "bundle_id": "arm-ab",
            "role": "combined",
            "method_ids": ["method-a", "method-b"],
            "depends_on": ["arm-a", "arm-b"],
            "tier": "gpu",
            "is_probe": False,
            "source_scope": ["paper:a", "paper:b"],
            "permission_scope": ["read", "eval"],
            "estimated_wall_seconds": 30.0,
            "estimated_gpu_minutes": 4.0,
            "estimated_cost_usd": 0.40,
            "estimated_calls": 2,
        },
        {
            "bundle_id": "arm-b",
            "role": "single",
            "method_ids": ["method-b"],
            "tier": "gpu",
            "is_probe": False,
            "source_scope": ["paper:b"],
            "permission_scope": ["read", "eval"],
            "estimated_wall_seconds": 20.0,
            "estimated_gpu_minutes": 2.0,
            "estimated_cost_usd": 0.20,
            "estimated_calls": 1,
        },
        {
            "bundle_id": "arm-a",
            "role": "single",
            "method_ids": ["method-a"],
            "tier": "cpu",
            "is_probe": False,
            "source_scope": ["paper:a"],
            "permission_scope": ["read", "eval"],
            "estimated_wall_seconds": 15.0,
            "estimated_gpu_minutes": 0.0,
            "estimated_cost_usd": 0.10,
            "estimated_calls": 1,
        },
        {
            "bundle_id": "control",
            "role": "control",
            "method_ids": [],
            "tier": "probe",
            "is_probe": True,
            "source_scope": ["baseline"],
            "permission_scope": ["read", "eval"],
            "estimated_wall_seconds": 5.0,
            "estimated_gpu_minutes": 0.0,
            "estimated_cost_usd": 0.0,
            "estimated_calls": 1,
        },
    ]


def _default_budget() -> dict[str, Any]:
    return {
        "max_wall_seconds": 120.0,
        "max_gpu_minutes": 10.0,
        "max_cost_usd": 2.0,
        "max_calls": 10,
    }


def _seed_model_git_checkpoint(tmp_path: Path, project_id: str) -> tuple[ModelGitStore, str]:
    base_file = tmp_path / "fixtures" / "base.safetensors"
    base_file.parent.mkdir(parents=True, exist_ok=True)
    base_file.write_bytes(b"BASE-MODEL-FOR-DF154" * 32)
    ds_file = tmp_path / "fixtures" / "train.jsonl"
    ds_file.write_bytes(b'{"prompt":"hi","completion":"xin chao"}\n')
    store = ModelGitStore(tmp_path / "model_git.db", blob_root=tmp_path / "blobs")
    ckpt = store.save_checkpoint(
        project_id,
        "main",
        dataset={"name": "vi-eval", "version": "v1", "split": "train", "path": str(ds_file), "row_count": 1},
        base_model=base_file,
        name="base-v0",
        auto_create_branch=True,
    )
    return store, str(ckpt["checkpoint_id"])


def test_happy_path_full_factorial_isolated_forks_and_probe_first(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    store, base_ckpt = _seed_model_git_checkpoint(tmp_path, "proj-154")
    try:
        plan = plan_batch_orchestration(
            ws,
            "proj-154",
            "orch-happy",
            base_checkpoint_id=base_ckpt,
            held_out_eval_id="eval-vi-v1",
            eval_digest=EVAL_DIGEST,
            model_version="qwen-2b-v1",
            scoring_version="bleu-rouge-v2",
            bundles=_factorial_bundles(),
            budget_limit=_default_budget(),
            actor="alice",
        )
        # Probe-first ordering puts control (probe) -> arm-a (cpu) -> arm-b (gpu) -> arm-ab (gpu)
        assert plan["execution_order"] == ["control", "arm-a", "arm-b", "arm-ab"]
        assert plan["attribution_complete"] is True
        assert plan["not_run_bundles"] == []
        assert plan["safety_flags"] == {
            "auto_research_idle": False,
            "rented_gpu": False,
            "model_swap_triggered": False,
            "weights_merged": False,
        }

        approved = approve_batch_orchestration(
            ws,
            "proj-154",
            "orch-happy",
            human_actor="alice",
            actor_kind="human",
            approved_bundle_ids=plan["execution_order"],
            expected_bundles_digest=plan["bundles_digest"],
            budget_limit=_default_budget(),
            via_mcp=False,
            expected_revision=plan["revision"],
        )
        assert approved["state"] == "approved"

        scores = {
            "control": (0.50, 0, 0, EV_REF_CTRL),
            "arm-a": (0.56, 8, 2, EV_REF_A),
            "arm-b": (0.54, 6, 3, EV_REF_B),
            "arm-ab": (0.63, 14, 1, EV_REF_AB),
        }
        call_order: list[str] = []

        def runner(ctx: dict[str, Any]) -> dict[str, Any]:
            bid = ctx["bundle_id"]
            call_order.append(bid)
            assert ctx["forked_from_checkpoint_id"] == base_ckpt
            sc, imp, reg, ev = scores[bid]
            return {
                "score": sc,
                "improved_count": imp,
                "regressed_count": reg,
                "sample_count": 100,
                "paired_measurement": True,
                "held_out_eval_id": ctx["held_out_eval_id"],
                "eval_digest": ctx["eval_digest"],
                "model_version": ctx["model_version"],
                "scoring_version": ctx["scoring_version"],
                "evidence_refs": [{"id": f"ev-{bid}", "kind": "eval_report", "sha256": ev}],
            }

        finished = execute_orchestration(
            ws,
            "proj-154",
            "orch-happy",
            runner=runner,
            actor="alice",
            model_git_store=store,
        )
        assert finished["state"] == "completed"
        assert call_order == ["control", "arm-a", "arm-b", "arm-ab"]

        branch_ids = {b["branch_id"] for b in finished["bundles"].values()}
        assert len(branch_ids) == 4
        assert all(
            b["forked_from_checkpoint_id"] == base_ckpt
            for b in finished["bundles"].values()
        )

        summary = summarize_orchestration_comparison(ws, "proj-154", "orch-happy")
        assert summary["attribution_complete"] is True
        assert summary["overall_conclusion"] == "improved"
        assert summary["not_run_bundles"] == []
        validated = validate_verification_scope(summary["verification_scope"], verify_digest=True)
        assert validated["verdict"] == "PASS"
        assert validated["holdout_isolated"] is True
        ab_arm = next(a for a in summary["arms"] if a["bundle_id"] == "arm-ab")
        assert ab_arm["delta_vs_control"] == pytest.approx(0.13)
        assert ab_arm["conclusion"] == "improved"
        assert list_negative_results(ws, "proj-154") == []
    finally:
        store.close()


def test_partial_budget_lists_not_run_and_flags_incomplete_attribution(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    tight_budget = {
        "max_wall_seconds": 45.0,
        "max_gpu_minutes": 3.0,
        "max_cost_usd": 0.50,
        "max_calls": 3,
    }
    plan = plan_batch_orchestration(
        ws,
        "proj-budget",
        "orch-budget",
        base_checkpoint_id="ckpt-001",
        held_out_eval_id="eval-vi-v1",
        eval_digest=EVAL_DIGEST,
        model_version="qwen-2b-v1",
        scoring_version="bleu-v1",
        bundles=_factorial_bundles(),
        budget_limit=tight_budget,
    )
    not_run_ids = {item["bundle_id"] for item in plan["not_run_bundles"]}
    assert "arm-ab" in not_run_ids
    assert plan["attribution_complete"] is False
    assert "Cannot attribute gain to individual methods because arm(s) are missing:" in plan["attribution_note"]


def test_approval_rejects_agent_mcp_wrong_digest_and_isolates_scope_overrun(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    bundles = _factorial_bundles()
    plan = plan_batch_orchestration(
        ws,
        "proj-auth",
        "orch-auth",
        base_checkpoint_id="ckpt-auth",
        held_out_eval_id="eval-vi-v1",
        eval_digest=EVAL_DIGEST,
        model_version="qwen-2b-v1",
        scoring_version="bleu-v1",
        bundles=bundles,
    )

    with pytest.raises(PermissionError, match="actor_kind"):
        approve_batch_orchestration(
            ws,
            "proj-auth",
            "orch-auth",
            human_actor="alice",
            actor_kind="agent",
            approved_bundle_ids=plan["execution_order"],
            expected_bundles_digest=plan["bundles_digest"],
            budget_limit=_default_budget(),
        )

    with pytest.raises(PermissionError, match="MCP"):
        approve_batch_orchestration(
            ws,
            "proj-auth",
            "orch-auth",
            human_actor="alice",
            actor_kind="human",
            approved_bundle_ids=plan["execution_order"],
            expected_bundles_digest=plan["bundles_digest"],
            budget_limit=_default_budget(),
            via_mcp=True,
        )

    with pytest.raises(BatchOrchestrationError) as exc:
        approve_batch_orchestration(
            ws,
            "proj-auth",
            "orch-auth",
            human_actor="alice",
            actor_kind="human",
            approved_bundle_ids=plan["execution_order"],
            expected_bundles_digest="0" * 64,
            budget_limit=_default_budget(),
        )
    assert exc.value.code == "bundle_digest_mismatch"

    # Subset source scope allows control & arm-a, halts arm-b and arm-ab ONLY.
    # Also test a clean-scope dependent on arm-b becomes blocked_by_dependency.
    approved = approve_batch_orchestration(
        ws,
        "proj-auth",
        "orch-auth",
        human_actor="alice",
        actor_kind="human",
        approved_bundle_ids=plan["execution_order"],
        expected_bundles_digest=compute_bundles_digest(list(plan["bundles"].values())),
        budget_limit=_default_budget(),
        allowed_source_scopes=["baseline", "paper:a"],
    )
    assert approved["bundles"]["control"]["status"] == "approved"
    assert approved["bundles"]["arm-a"]["status"] == "approved"
    assert approved["bundles"]["arm-b"]["status"] == "halted_scope"
    assert approved["bundles"]["arm-ab"]["status"] == "halted_scope"

    # When a bundle with clean scope depends on a halted bundle, it is blocked_by_dependency.
    dep_bundles = [
        dict(b) if b["bundle_id"] != "arm-ab" else {**b, "source_scope": ["paper:a"]}
        for b in bundles
    ]
    dep_plan = plan_batch_orchestration(
        ws,
        "proj-auth",
        "orch-auth-dep",
        base_checkpoint_id="ckpt-auth",
        held_out_eval_id="eval-vi-v1",
        eval_digest=EVAL_DIGEST,
        model_version="qwen-2b-v1",
        scoring_version="bleu-v1",
        bundles=dep_bundles,
    )
    dep_approved = approve_batch_orchestration(
        ws,
        "proj-auth",
        "orch-auth-dep",
        human_actor="alice",
        actor_kind="human",
        approved_bundle_ids=dep_plan["execution_order"],
        expected_bundles_digest=dep_plan["bundles_digest"],
        budget_limit=_default_budget(),
        allowed_source_scopes=["baseline", "paper:a"],
    )
    assert dep_approved["bundles"]["arm-b"]["status"] == "halted_scope"
    assert dep_approved["bundles"]["arm-ab"]["status"] == "blocked_by_dependency"

    # Runtime code_digest drift halts only arm-a while control still runs cleanly.
    res_drift = run_orchestration_bundle(
        ws,
        "proj-auth",
        "orch-auth",
        "arm-a",
        idempotency_key="idem-drift-a",
        runner=lambda _: pytest.fail("must not execute drifted bundle"),
        observed_code_digest="tampered-digest",
    )
    assert res_drift["status"] == "halted_scope"

    res_ctrl = run_orchestration_bundle(
        ws,
        "proj-auth",
        "orch-auth",
        "control",
        idempotency_key="idem-ctrl-ok",
        runner=lambda ctx: {
            "score": 0.5,
            "improved_count": 0,
            "regressed_count": 0,
            "sample_count": 20,
            "paired_measurement": True,
        },
    )
    assert res_ctrl["status"] == "completed"


def test_fault_isolation_and_negative_result_auto_recording(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    plan = plan_batch_orchestration(
        ws,
        "proj-fault",
        "orch-fault",
        base_checkpoint_id="ckpt-fault",
        held_out_eval_id="eval-vi-v1",
        eval_digest=EVAL_DIGEST,
        model_version="qwen-2b-v1",
        scoring_version="bleu-v1",
        bundles=_factorial_bundles(),
    )
    approve_batch_orchestration(
        ws,
        "proj-fault",
        "orch-fault",
        human_actor="alice",
        actor_kind="human",
        approved_bundle_ids=plan["execution_order"],
        expected_bundles_digest=plan["bundles_digest"],
        budget_limit=_default_budget(),
    )

    def runner(ctx: dict[str, Any]) -> dict[str, Any]:
        bid = ctx["bundle_id"]
        if bid == "arm-a":
            raise RuntimeError("OOM on arm-a")
        if bid == "control":
            return {"score": 0.70, "improved_count": 0, "regressed_count": 0, "sample_count": 50, "paired_measurement": True}
        if bid == "arm-b":
            return {"score": 0.65, "improved_count": 2, "regressed_count": 7, "sample_count": 50, "paired_measurement": True}
        pytest.fail(f"Dependent bundle {bid} should have been blocked")

    finished = execute_orchestration(ws, "proj-fault", "orch-fault", runner=runner)
    assert finished["state"] == "completed_with_failures"
    assert finished["bundles"]["control"]["status"] == "completed"
    assert finished["bundles"]["arm-a"]["status"] == "failed"
    assert finished["bundles"]["arm-b"]["status"] == "completed"
    assert finished["bundles"]["arm-ab"]["status"] == "blocked_by_dependency"
    assert finished["attribution_complete"] is False

    negs = list_negative_results(ws, "proj-fault")
    assert len(negs) == 1
    assert negs[0]["reason_code"] == "more_regressed_than_improved"
    assert finished["bundles"]["arm-b"]["negative_result_id"] == negs[0]["id"]


def test_idempotent_replay_and_cancel_preserves_completed_arms(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    plan = plan_batch_orchestration(
        ws,
        "proj-idem",
        "orch-idem",
        base_checkpoint_id="ckpt-idem",
        held_out_eval_id="eval-vi-v1",
        eval_digest=EVAL_DIGEST,
        model_version="qwen-2b-v1",
        scoring_version="bleu-v1",
        bundles=_factorial_bundles(),
    )
    approve_batch_orchestration(
        ws,
        "proj-idem",
        "orch-idem",
        human_actor="alice",
        actor_kind="human",
        approved_bundle_ids=plan["execution_order"],
        expected_bundles_digest=plan["bundles_digest"],
        budget_limit=_default_budget(),
    )
    invocations = 0

    def runner(ctx: dict[str, Any]) -> dict[str, Any]:
        nonlocal invocations
        invocations += 1
        return {"score": 0.52, "sample_count": 10, "paired_measurement": False}

    first = run_orchestration_bundle(
        ws, "proj-idem", "orch-idem", "control", idempotency_key="retry-key-1", runner=runner
    )
    second = run_orchestration_bundle(
        ws, "proj-idem", "orch-idem", "control", idempotency_key="retry-key-1", runner=runner
    )
    assert invocations == 1
    assert first["status"] == "completed"
    assert second["idempotent_replay"] is True
    assert second["branch_id"] == first["branch_id"]

    cancelled = cancel_orchestration(
        ws, "proj-idem", "orch-idem", actor="alice", reason="stop_after_probe"
    )
    assert cancelled["state"] == "cancelled"
    assert cancelled["bundles"]["control"]["status"] == "completed"
    assert cancelled["bundles"]["arm-a"]["status"] == "cancelled"

    summary = summarize_orchestration_comparison(ws, "proj-idem", "orch-idem")
    assert summary["overall_conclusion"] == "UNVERIFIED"


def test_df153_incompatible_df155_halted_and_comparison_mismatch_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()

    # DF-153 incompatible pair
    spec_a = MethodSpec(
        method_id="method-a",
        item_id="item-a",
        paper_id="p1",
        purpose="update attention weights",
        weight_regions=[WeightRegionAccess(region="attn", access="update", step="step1")],
        evidence_refs=[EvidenceRef(location="p1#s2")],
    )
    spec_b = MethodSpec(
        method_id="method-b",
        item_id="item-b",
        paper_id="p2",
        purpose="freeze attention weights",
        weight_regions=[WeightRegionAccess(region="attn", access="freeze", step="step1")],
        evidence_refs=[EvidenceRef(location="p2#s3")],
    )
    save_compatibility_plan(
        ws, "proj-compat", [spec_a, spec_b], ProjectConstraints()
    )
    with pytest.raises(BatchOrchestrationError) as exc:
        plan_batch_orchestration(
            ws,
            "proj-compat",
            "orch-bad-compat",
            base_checkpoint_id="ckpt-1",
            held_out_eval_id="eval-1",
            eval_digest=EVAL_DIGEST,
            model_version="m1",
            scoring_version="s1",
            bundles=_factorial_bundles(),
        )
    assert exc.value.code == "compatibility_blocked"

    # DF-155 halted group
    conflict = ConflictDescriptor(
        conflict_id="cf-1",
        group_id="grp-ab",
        plan_revision=1,
        methods=["method-a", "method-b"],
        requirement_a=ConflictingRequirement(
            method_id="method-a",
            requirement="update attn during step1",
            region="attn",
            access="update",
            step="step1",
            evidence_refs=[EvidenceRef(location="p1#s2")],
        ),
        requirement_b=ConflictingRequirement(
            method_id="method-b",
            requirement="freeze attn during step1",
            region="attn",
            access="freeze",
            step="step1",
            evidence_refs=[EvidenceRef(location="p2#s3")],
        ),
        condition="incompatible attn access",
        change_needed="freeze or adapt",
        independent_approved_groups=["grp-c"],
    )
    bundles_halted = _factorial_bundles()
    bundles_halted[0]["compatibility_group_id"] = "grp-ab"
    pending = plan_batch_orchestration(
        ws, "proj-halted", "previous", base_checkpoint_id="ckpt-1", held_out_eval_id="eval-1",
        eval_digest=EVAL_DIGEST, model_version="m1", scoring_version="s1", bundles=bundles_halted,
    )
    approve_batch_orchestration(
        ws, "proj-halted", "previous", human_actor="alice", actor_kind="human",
        approved_bundle_ids=pending["execution_order"], expected_bundles_digest=pending["bundles_digest"],
        budget_limit=_default_budget(),
    )
    explain_and_halt(
        ws,
        "proj-halted",
        conflict=conflict,
        actor="alice",
        rationale="Wait for user choice",
        idempotency_key="halt-cf-1",
    )
    with pytest.raises(BatchOrchestrationError) as late:
        run_orchestration_bundle(
            ws, "proj-halted", "previous", "arm-ab", idempotency_key="late",
            runner=lambda ctx: pytest.fail("halted bundle ran"),
        )
    assert late.value.code == "conflict_halted"
    with pytest.raises(BatchOrchestrationError) as exc2:
        plan_batch_orchestration(
            ws,
            "proj-halted",
            "orch-halted",
            base_checkpoint_id="ckpt-1",
            held_out_eval_id="eval-1",
            eval_digest=EVAL_DIGEST,
            model_version="m1",
            scoring_version="s1",
            bundles=bundles_halted,
        )
    assert exc2.value.code == "conflict_halted"

    # Eval/model/scoring mismatch rejected in comparison
    plan_ok = plan_batch_orchestration(
        ws,
        "proj-mismatch",
        "orch-mismatch",
        base_checkpoint_id="ckpt-1",
        held_out_eval_id="eval-1",
        eval_digest=EVAL_DIGEST,
        model_version="m1",
        scoring_version="s1",
        bundles=_factorial_bundles(),
    )
    approve_batch_orchestration(
        ws,
        "proj-mismatch",
        "orch-mismatch",
        human_actor="alice",
        actor_kind="human",
        approved_bundle_ids=["control", "arm-a"],
        expected_bundles_digest=compute_bundles_digest(
            [plan_ok["bundles"]["control"], plan_ok["bundles"]["arm-a"]]
        ),
        budget_limit=_default_budget(),
    )
    run_orchestration_bundle(
        ws,
        "proj-mismatch",
        "orch-mismatch",
        "control",
        idempotency_key="mm-ctrl",
        runner=lambda ctx: {"score": 0.5, "improved_count": 0, "regressed_count": 0, "sample_count": 10},
    )
    run_orchestration_bundle(
        ws,
        "proj-mismatch",
        "orch-mismatch",
        "arm-a",
        idempotency_key="mm-a",
        runner=lambda ctx: {
            "score": 0.9,
            "improved_count": 5,
            "regressed_count": 0,
            "sample_count": 10,
            "scoring_version": "s2-DIFFERENT",
        },
    )
    with pytest.raises(BatchOrchestrationError) as exc3:
        summarize_orchestration_comparison(ws, "proj-mismatch", "orch-mismatch")
    assert exc3.value.code == "comparison_mismatch"


def test_two_actor_handoff_and_expected_revision_cas(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    plan = plan_batch_orchestration(
        ws,
        "proj-handoff",
        "orch-handoff",
        base_checkpoint_id="ckpt-h",
        held_out_eval_id="eval-h",
        eval_digest=EVAL_DIGEST,
        model_version="m1",
        scoring_version="s1",
        bundles=_factorial_bundles(),
        actor="agent-1",
    )
    assert plan["revision"] == 1
    assert plan["last_actor"] == "agent-1"

    # Stale expected_revision rejected
    with pytest.raises(RevisionConflictError):
        approve_batch_orchestration(
            ws,
            "proj-handoff",
            "orch-handoff",
            human_actor="alice",
            actor_kind="human",
            approved_bundle_ids=plan["execution_order"],
            expected_bundles_digest=plan["bundles_digest"],
            budget_limit=_default_budget(),
            expected_revision=99,
        )

    approved = approve_batch_orchestration(
        ws,
        "proj-handoff",
        "orch-handoff",
        human_actor="alice",
        actor_kind="human",
        approved_bundle_ids=plan["execution_order"],
        expected_bundles_digest=plan["bundles_digest"],
        budget_limit=_default_budget(),
        expected_revision=1,
    )
    assert approved["revision"] == 2

    # Actor-1 executes control, actor-2 takes over arm-a without duplicating control
    run_orchestration_bundle(
        ws,
        "proj-handoff",
        "orch-handoff",
        "control",
        idempotency_key="handoff-ctrl",
        actor="agent-1",
        runner=lambda ctx: {"score": 0.5, "improved_count": 0, "regressed_count": 0, "sample_count": 20},
    )
    run_orchestration_bundle(
        ws,
        "proj-handoff",
        "orch-handoff",
        "arm-a",
        idempotency_key="handoff-a",
        actor="agent-2",
        runner=lambda ctx: {"score": 0.6, "improved_count": 4, "regressed_count": 1, "sample_count": 20},
    )
    loaded = load_batch_orchestration(ws, "proj-handoff", "orch-handoff")
    assert loaded["last_actor"] == "agent-2"
    assert loaded["bundles"]["control"]["actor"] == "agent-1"
    assert loaded["bundles"]["arm-a"]["actor"] == "agent-2"
    assert loaded["bundles"]["control"]["attempts"] == 1
    assert loaded["bundles"]["arm-a"]["attempts"] == 1
    actors_seen = [entry["actor"] for entry in loaded["history"]]
    assert "agent-1" in actors_seen and "alice" in actors_seen and "agent-2" in actors_seen


def _prediction_batch(ws, held_out, model, outputs, *, budget=None, wrong_branch=False):
    import json

    from dataforge_workbench.cli.research_tools import research_tool
    from dataforge_workbench.state import create_project
    from dataforge_workbench.studio.fork_history_ops import resolve_model_git_db_path

    pid = create_project(ws, display_name="Local experiment").project_id
    pins = research_tool(ws, pid, {"operation": "batch-held-out", "inputs": {"held_out": held_out}})
    train = ws / "train.jsonl"
    train.write_text('{"prompt":"train","completion":"example"}\n')
    ds = {"name":"train", "path":str(train), "row_count":1, "version":"v1", "split":"train"}
    with ModelGitStore(resolve_model_git_db_path(ws)) as store:
        base = store.save_checkpoint(pid, "main", dataset=ds, base_model=model, auto_create_branch=True)
        sha = store.get_checkpoint(pid, base["checkpoint_id"])["base_model"]["sha256"]
        plan = plan_batch_orchestration(
            ws, pid, "paired", base_checkpoint_id=base["checkpoint_id"], held_out_eval_id="words",
            model_version=sha, bundles=_factorial_bundles(), budget_limit=budget, **pins,
        )
        approve_batch_orchestration(
            ws, pid, "paired", human_actor="alice", actor_kind="human",
            approved_bundle_ids=[bid for bid in plan["execution_order"] if plan["bundles"][bid]["status"] == "scheduled"],
            expected_bundles_digest=compute_bundles_digest([b for b in plan["bundles"].values() if b["status"]=="scheduled"]), budget_limit=budget or _default_budget(),
        )

        def run(ctx):
            bid = ctx["bundle_id"]
            report = {k: ctx[k] for k in ("eval_digest","held_out_eval_id","model_version","branch_id","base_checkpoint_id")}
            report.update(code_digest=plan["bundles"][bid]["code_digest"], adapter_sha256=None,
                          predictions=outputs[bid]["predictions"])
            if wrong_branch and bid == "arm-a":
                report["branch_id"] = "other"
            path = ws / "predictions.json"
            path.write_text(json.dumps(report))
            store.save_checkpoint(
                pid, ctx["branch_name"], dataset=ds, base_model=model, output_files=[path],
                config={"prefix":outputs[bid].get("prompt_prefix",bid)},
            )
            return {"score":0.12, "paired_measurement":False, "cost_summary":{
                "wall_seconds":outputs[bid].get("wall",0.1),"gpu_minutes":0,"cost_usd":0,"calls":1,
            }}

        state = execute_orchestration(ws, pid, "paired", runner=run, model_git_store=store)
    return pid, {"operation":"batch-measure", "inputs":{
        "orchestration_id":"paired", "held_out":held_out, "expected_revision":state["revision"],
    }}


@pytest.mark.parametrize("case", ["full", "limited", "wrong_branch", "missing_id"])
def test_checkpoint_predictions(tmp_path, case):
    from dataforge_workbench.cli.research_tools import research_tool

    model = tmp_path / "tiny-model"
    tmp_path = tmp_path / "workspace"
    tmp_path.mkdir()
    model.write_bytes(b"fixture")
    rows = [{"id":"x","prompt":"cat","expected":"meo"},{"id":"y","prompt":"dog","expected":"cho"}]
    outputs = {k: {"predictions":{"x":"wrong","y":"cho"}} for k in ["control","arm-a","arm-b","arm-ab"]}
    outputs["arm-a"]["predictions"]["x"] = "meo"
    outputs["arm-b"]["predictions"]["y"] = "wrong"
    if case == "missing_id":
        del outputs["arm-a"]["predictions"]["x"]
    budget = dict(_default_budget(), max_calls=3) if case == "limited" else None
    pid, payload = _prediction_batch(tmp_path,rows,model,outputs,budget=budget,wrong_branch=case=="wrong_branch")
    with pytest.raises(ValueError, match="Unsupported"):
        research_tool(tmp_path,pid,payload)
    rows.reverse()
    with pytest.raises(ValueError, match="digest"):
        research_tool(tmp_path,pid,payload,review=True)
    rows.reverse()
    if case in ("wrong_branch","missing_id"):
        with pytest.raises(ValueError, match="provenance|same held-out"):
            research_tool(tmp_path,pid,payload,review=True)
        return
    result = research_tool(tmp_path,pid,payload,review=True)
    arms = {a["bundle_id"]:a for a in result["arms"]}
    assert arms["control"]["score"] == 0.5
    assert arms["arm-a"]["improved_count"] == arms["arm-b"]["regressed_count"] == 1
    assert result["verification_scope"]["verdict"] == "INCONCLUSIVE"
    assert result["attribution_complete"] == (case == "full")
    if case == "limited":
        assert result["not_run_bundles"][0]["bundle_id"] == "arm-ab"
    with pytest.raises(RevisionConflictError):
        research_tool(tmp_path,pid,payload,review=True)
