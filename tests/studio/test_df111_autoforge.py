"""Unit tests for DF-111 AutoForge orchestrator scaffold."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.impact.gate import ImpactGatePolicy
from dataforge_workbench.impact.verification_scope import build_verification_scope
from dataforge_workbench.studio.autoforge import (
    AUTOFORGE_STAGES,
    AutoForgeBudget,
    AutoForgeExecutors,
    AutoForgeIntentStore,
    AutoForgeOrchestrator,
    AutoForgeRequest,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.swap_evidence import SwapAuthorization, SwapPolicy

BASE_SHA = "a" * 64
CAND_SHA = "b" * 64
OTHER_SHA = "c" * 64

DEFAULT_ROWS = (
    '{"messages":[{"role":"user","content":"Say alpha"},{"role":"assistant","content":"alpha"}]}',
    '{"messages":[{"role":"user","content":"Say beta"},{"role":"assistant","content":"beta"}]}',
    '{"messages":[{"role":"user","content":"Say gamma"},{"role":"assistant","content":"gamma"}]}',
    '{"messages":[{"role":"user","content":"Say delta"},{"role":"assistant","content":"delta"}]}',
)


def _make_request(**overrides: Any) -> AutoForgeRequest:
    params: dict[str, Any] = {
        "project_id": "proj-alpha",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "dataset_rows": DEFAULT_ROWS,
        "available_vram_gb": 16.0,
        "active_sha256": BASE_SHA,
        "serving_active": True,
        "same_gpu": True,
        "impact_policy": ImpactGatePolicy(min_samples=20, max_regression_rate=0.02, min_pass_rate=0.5),
    }
    params.update(overrides)
    return AutoForgeRequest(**params)


def _passing_eval_payload(
    *,
    candidate_sha: str = CAND_SHA,
    policy_digest: str,
    status: str = "COMPARABLE",
    regression_rate: float = 0.0,
    candidate_pass_rate: float = 0.9,
    n_paired: int = 30,
    contamination_status: str = "CLEAN",
    verification_tier: str = "VERIFIED_LOCAL",
    stale: bool = False,
    release_sha: str | None = None,
    candidate_eval_sha: str | None = None,
) -> dict[str, Any]:
    rel_sha = candidate_sha if release_sha is None else release_sha
    ev_sha = candidate_sha if candidate_eval_sha is None else candidate_eval_sha
    return {
        "policy_digest": policy_digest,
        "release_artifact": {"content_digest": rel_sha},
        "candidate_eval": {
            "content_digest": ev_sha,
            "verification_tier": verification_tier,
            "stale": stale,
            "contamination_status": contamination_status,
        },
        "comparison": {
            "status": status,
            "contamination_status": contamination_status,
            "n_paired": n_paired,
            "regression_rate": regression_rate,
            "candidate_pass_rate": candidate_pass_rate,
            "score_source": "live_eval",
        },
    }


def _verified_payload(*, candidate_sha: str, policy_digest: str) -> dict[str, Any]:
    return {
        **_passing_eval_payload(candidate_sha=candidate_sha, policy_digest=policy_digest),
        "swap_policy": SwapPolicy(policy_digest=policy_digest, min_samples=20),
        "swap_authorization": SwapAuthorization(
            caller_id="test", role="autonomous_gate", permissions=frozenset({"swap:promote"}),
            approved=True, target_sha256=candidate_sha, policy_digest=policy_digest,
        ),
        "verification_scope": build_verification_scope(
            method="paired_eval",
            inputs=[
                {"role": "baseline", "path_or_id": "base", "sha256": BASE_SHA},
                {"role": "candidate", "path_or_id": "candidate", "sha256": candidate_sha},
            ],
            versions={"app_version": "1", "model_id": "test", "model_sha256": candidate_sha,
                      "dataset_version": "1", "evaluator_version": "1"},
            assumptions=[], sample_count=30, split="holdout", holdout_isolated=True,
            not_checked=[], verdict="PASS",
            evidence_refs=[{"id": "report", "kind": "paired_eval_report", "sha256": OTHER_SHA}],
        ),
        "artifact_hashes": {"base": BASE_SHA, "candidate": candidate_sha},
        "evidence_hashes": {"report": OTHER_SHA},
    }


def _happy_executors(
    *,
    calls: dict[str, int],
    served: dict[str, str],
    artifact_file: Path | None = None,
    eval_override: dict[str, Any] | None = None,
) -> AutoForgeExecutors:
    def release_gpu(_ctx: dict[str, Any]) -> bool:
        calls["release"] = calls.get("release", 0) + 1
        return True

    def train(ctx: dict[str, Any]) -> dict[str, Any]:
        calls["train"] = calls.get("train", 0) + 1
        return {
            "checkpoint_path": f"/tmp/ckpt-{ctx['run_id']}",
            "adapter_path": f"/tmp/adapter-{ctx['run_id']}",
            "steps_completed": 10,
            "cost_usd": 0.25,
        }

    def export(_ctx: dict[str, Any]) -> dict[str, Any]:
        calls["export"] = calls.get("export", 0) + 1
        payload: dict[str, Any] = {"candidate_sha256": CAND_SHA, "cost_usd": 0.05}
        if artifact_file is not None:
            payload["artifact_path"] = str(artifact_file)
        return payload

    def impact_eval(ctx: dict[str, Any]) -> dict[str, Any]:
        calls["eval"] = calls.get("eval", 0) + 1
        if eval_override is not None:
            return eval_override
        return _verified_payload(
            candidate_sha=ctx["candidate_sha256"],
            policy_digest=ctx["policy_digest"],
        )

    def served_sha() -> str:
        calls["served_probe"] = calls.get("served_probe", 0) + 1
        return served["sha"]

    return AutoForgeExecutors(
        release_gpu_fn=release_gpu,
        train_fn=train,
        export_fn=export,
        impact_eval_fn=impact_eval,
        served_sha256_fn=served_sha,
    )


def test_dry_run_plan_has_no_side_effects(tmp_path: Path) -> None:
    state_dir = tmp_path / "autoforge_state"
    orch = AutoForgeOrchestrator(state_dir)
    rows_with_dup = (*DEFAULT_ROWS, DEFAULT_ROWS[0])
    req = _make_request(dataset_rows=rows_with_dup)

    result = orch.run(req, dry_run=True)

    assert result["outcome"] == "dry_run"
    assert result["mutated_models"] is False
    assert result["training_started"] is False
    assert result["promoted"] is False
    assert result["serving_model_untouched"] is True
    assert tuple(stage["stage"] for stage in result["stages"]) == AUTOFORGE_STAGES
    assert result["plan"]["dedup_summary"]["exact_duplicate_count"] == 1
    assert result["plan"]["split_summary"]["status"] == "disjoint"
    assert result["plan"]["vram_estimate"]["status"] == "fits"
    assert not (state_dir / "intents.json").exists()
    assert list((state_dir / "runs").iterdir()) == []


def test_plan_only_when_no_train_executor(tmp_path: Path) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    req = _make_request(serving_active=False)

    result = orch.run(req)

    assert result["outcome"] == "plan_only"
    assert result["reason"] == "no_train_executor"
    assert result["training_started"] is False
    assert result["promoted"] is False
    assert result["serving_model_untouched"] is True


def test_full_simulated_end_to_end_happy_path(tmp_path: Path) -> None:
    artifact_bytes = b"simulated-gguf-payload"
    artifact_sha = hashlib.sha256(artifact_bytes).hexdigest()
    artifact_file = tmp_path / "candidate.gguf"
    artifact_file.write_bytes(artifact_bytes)

    orch = AutoForgeOrchestrator(tmp_path / "state")
    req = _make_request()
    plan = orch.build_plan(req)
    calls: dict[str, int] = {}

    def export(_ctx: dict[str, Any]) -> dict[str, Any]:
        calls["export"] = calls.get("export", 0) + 1
        return {"candidate_sha256": artifact_sha, "artifact_path": str(artifact_file)}

    executors = AutoForgeExecutors(
        release_gpu_fn=lambda _ctx: (calls.__setitem__("release", 1) or True),
        train_fn=lambda _ctx: (calls.__setitem__("train", 1) or {"checkpoint_path": str(tmp_path / "ckpt")}),
        export_fn=export,
        impact_eval_fn=lambda ctx: _verified_payload(
            candidate_sha=ctx["candidate_sha256"],
            policy_digest=plan.policy_digest,
        ),
        served_sha256_fn=lambda: artifact_sha,
    )

    result = orch.run(req, executors=executors, confirm_swap=True, intent_key="run-001")

    assert result["outcome"] == "promoted"
    assert result["promoted"] is True
    assert result["serving_model_untouched"] is False
    assert result["active_sha256"] == artifact_sha
    assert result["candidate_sha256"] == artifact_sha
    assert result["swap_receipt"]["verified"] is True
    assert result["swap_receipt"]["previous_sha256"] == BASE_SHA
    assert result["impact_gate"]["verdict"] == "PASS"
    assert calls == {"release": 1, "train": 1, "export": 1}


def test_disconnect_replay_idempotency_and_cross_project_isolation(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    orch_before = AutoForgeOrchestrator(state_dir)
    req_a = _make_request(project_id="proj-a")
    calls: dict[str, int] = {}
    served = {"sha": CAND_SHA}
    executors = _happy_executors(calls=calls, served=served)

    first = orch_before.run(req_a, intent_key="shared-key-1", executors=executors, confirm_swap=True)
    assert first["outcome"] == "promoted"
    assert calls["train"] == 1

    # Simulate disconnect & process restart with a brand-new orchestrator instance.
    orch_after = AutoForgeOrchestrator(state_dir)
    replay = orch_after.run(req_a, intent_key="shared-key-1", executors=executors, confirm_swap=True)
    assert replay["run_id"] == first["run_id"]
    assert replay["idempotent_replay"] is True
    assert replay["duplicate_launch_prevented"] is True
    assert calls["train"] == 1

    # Replay by exact (project_id, step, input_digest) without explicit intent_key also reuses run_id.
    replay_tuple = orch_after.run(req_a, executors=executors, confirm_swap=True)
    assert replay_tuple["run_id"] == first["run_id"]
    assert replay_tuple["duplicate_launch_prevented"] is True
    assert calls["train"] == 1

    # Cross-project reuse of intent_key is strictly rejected.
    req_b = _make_request(project_id="proj-b")
    with pytest.raises(StudioError, match="Cross-project idempotency key reuse rejected"):
        orch_after.run(req_b, intent_key="shared-key-1", executors=executors, confirm_swap=True)

    # Late cross-project state overwrite attempts are rejected directly in the store.
    store = AutoForgeIntentStore(state_dir)
    with pytest.raises(StudioError, match="Cross-project intent overwrite rejected"):
        store.update_intent("shared-key-1", project_id="proj-b", status="tampered")
    with pytest.raises(StudioError, match="Cross-project run record overwrite rejected"):
        store.save_run({**first, "project_id": "proj-b"})


def test_missing_checkpoint_stops_honestly_without_restarting(tmp_path: Path) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    req = _make_request(serving_active=False)
    calls: dict[str, int] = {}
    served = {"sha": CAND_SHA}
    executors = _happy_executors(calls=calls, served=served)
    missing_ckpt = str(tmp_path / "does_not_exist_ckpt")

    result = orch.run(req, executors=executors, resume_from_checkpoint=missing_ckpt, confirm_swap=True)

    assert result["outcome"] == "blocked"
    assert result["reason"] == "missing_checkpoint"
    assert result["training_started"] is False
    assert result["promoted"] is False
    assert result["serving_model_untouched"] is True
    assert calls.get("train", 0) == 0


def test_gpu_release_failure_blocks_training_fail_closed(tmp_path: Path) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    req = _make_request(serving_active=True, same_gpu=True)

    for label, hook in (
        ("missing", None),
        ("false", lambda _ctx: False),
        ("error", lambda _ctx: (_ for _ in ()).throw(RuntimeError("llama-server busy"))),
    ):
        train_called = False

        def train(_ctx: dict[str, Any]) -> dict[str, Any]:
            nonlocal train_called
            train_called = True
            return {}

        result = orch.run(
            req,
            intent_key=f"gpu-fail-{label}",
            executors=AutoForgeExecutors(release_gpu_fn=hook, train_fn=train),
        )
        assert result["outcome"] == "blocked"
        assert result["reason"] in {
            "gpu_release_hook_missing",
            "gpu_release_unconfirmed",
            "gpu_release_failed",
        }
        assert train_called is False
        assert result["training_started"] is False
        assert result["serving_model_untouched"] is True


def test_budget_guards_block_new_run_but_allow_replay(tmp_path: Path) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    budget = AutoForgeBudget(max_runs=1, max_wall_time_s=60.0, max_cost_usd=1.0)
    req1 = _make_request(project_id="proj-budget", budget=budget)
    calls: dict[str, int] = {}
    served = {"sha": CAND_SHA}
    executors = _happy_executors(calls=calls, served=served)

    first = orch.run(req1, intent_key="b-1", executors=executors, confirm_swap=True)
    assert first["outcome"] == "promoted"
    assert calls["train"] == 1

    # Replaying the existing intent must still succeed even though max_runs == 1.
    replay = orch.run(req1, intent_key="b-1", executors=executors, confirm_swap=True)
    assert replay["run_id"] == first["run_id"]
    assert replay["idempotent_replay"] is True
    assert calls["train"] == 1

    # Starting a new run with different inputs exceeds max_runs.
    req2 = _make_request(project_id="proj-budget", budget=budget, lora_r=32)
    blocked_runs = orch.run(req2, intent_key="b-2", executors=executors, confirm_swap=True)
    assert blocked_runs["outcome"] == "blocked"
    assert blocked_runs["reason"] == "budget_max_runs_exceeded"
    assert calls["train"] == 1

    # Wall-time and cost limits block cleanly before launch.
    req_time = _make_request(project_id="proj-time", budget=AutoForgeBudget(max_runs=5, max_wall_time_s=10.0))
    blocked_time = orch.run(req_time, elapsed_s=10.5, executors=executors)
    assert blocked_time["outcome"] == "blocked"
    assert blocked_time["reason"] == "budget_wall_time_exceeded"

    req_cost = _make_request(project_id="proj-cost", budget=AutoForgeBudget(max_runs=5, max_cost_usd=0.5))
    blocked_cost = orch.run(req_cost, spent_cost_usd=0.5, executors=executors)
    assert blocked_cost["outcome"] == "blocked"
    assert blocked_cost["reason"] == "budget_cost_exceeded"
    assert calls["train"] == 1


def test_digest_change_invalidates_stale_checkpoint_and_verdict(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    orch = AutoForgeOrchestrator(state_dir)
    req_v1 = _make_request(project_id="proj-drift", base_model="Qwen/Qwen2.5-0.5B-Instruct")
    calls: dict[str, int] = {}
    served = {"sha": CAND_SHA}
    executors = _happy_executors(calls=calls, served=served)

    run_v1 = orch.run(req_v1, intent_key="drift-key", executors=executors, confirm_swap=True)
    assert run_v1["outcome"] == "promoted"

    # Reusing same intent_key with changed dataset/config/model blocks and invalidates.
    req_v2 = _make_request(project_id="proj-drift", base_model="Qwen/Qwen2.5-0.5B-Instruct", epochs=3)
    blocked_same_key = orch.run(
        req_v2,
        intent_key="drift-key",
        executors=executors,
        confirm_swap=True,
    )
    assert blocked_same_key["outcome"] == "blocked"
    assert blocked_same_key["reason"] == "stale_digest_invalidated"
    assert blocked_same_key["invalidated_artifacts"]
    assert calls["train"] == 1

    # Confirm persisted intents.json recorded status=invalidated with mismatched_fields.
    raw_state = json.loads((state_dir / "intents.json").read_text(encoding="utf-8"))
    assert raw_state["intents"]["drift-key"]["status"] == "invalidated"
    assert "config_digest" in raw_state["intents"]["drift-key"]["mismatched_fields"]

    # New intent_key after base_model change with explicit resume refuses stale resume.
    req_v3 = _make_request(project_id="proj-drift-2", base_model="Qwen/Qwen2.5-0.5B-Instruct")
    orch.run(req_v3, intent_key="k1", executors=executors, confirm_swap=True)
    req_v4 = _make_request(
        project_id="proj-drift-2",
        base_model="Qwen/Qwen2.5-3B-Instruct",
        resume_checkpoint_path=str(tmp_path / "old-ckpt"),
    )
    blocked_resume = orch.run(req_v4, intent_key="k2", executors=executors, confirm_swap=True)
    assert blocked_resume["outcome"] == "blocked"
    assert blocked_resume["reason"] == "stale_digest_invalidated"
    assert any("base_model" in item["mismatched_fields"] for item in blocked_resume["invalidated_artifacts"])


@pytest.mark.parametrize(
    ("case", "expected_outcome", "expected_reason"),
    [
        ("fail", "blocked", "impact_gate_fail"),
        ("stale", "blocked", "impact_gate_stale"),
        ("inconclusive", "candidate_only", "impact_gate_inconclusive"),
        ("missing_evidence", "candidate_only", "missing_impact_evidence"),
        ("sha_mismatch", "blocked", "impact_sha_mismatch"),
        ("policy_mismatch", "blocked", "impact_policy_mismatch"),
        ("policy_missing", "candidate_only", "impact_policy_missing"),
    ],
)
def test_forge_impact_gate_leaves_serving_model_untouched(
    tmp_path: Path,
    case: str,
    expected_outcome: str,
    expected_reason: str,
) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    req = _make_request(project_id=f"proj-{case}")
    plan = orch.build_plan(req)
    eval_payload: dict[str, Any] | None

    if case == "fail":
        eval_payload = _passing_eval_payload(policy_digest=plan.policy_digest, regression_rate=0.25)
    elif case == "stale":
        eval_payload = _passing_eval_payload(policy_digest=plan.policy_digest, status="STALE", stale=True)
    elif case == "inconclusive":
        eval_payload = _passing_eval_payload(policy_digest=plan.policy_digest, status="INCONCLUSIVE", n_paired=5)
    elif case == "missing_evidence":
        eval_payload = None
    elif case == "sha_mismatch":
        eval_payload = _passing_eval_payload(policy_digest=plan.policy_digest, release_sha=OTHER_SHA)
    elif case == "policy_mismatch":
        eval_payload = _passing_eval_payload(policy_digest="0" * 64)
    else:
        eval_payload = _passing_eval_payload(policy_digest=plan.policy_digest)
        del eval_payload["policy_digest"]

    served_called = False

    def served_sha() -> str:
        nonlocal served_called
        served_called = True
        return CAND_SHA

    executors = AutoForgeExecutors(
        release_gpu_fn=lambda _ctx: True,
        train_fn=lambda _ctx: {"checkpoint_path": str(tmp_path / "ckpt")},
        export_fn=lambda _ctx: {"candidate_sha256": CAND_SHA},
        impact_eval_fn=None if eval_payload is None else (lambda _ctx: eval_payload),
        served_sha256_fn=served_sha,
    )

    result = orch.run(req, executors=executors, confirm_swap=True)

    assert result["outcome"] == expected_outcome
    assert result["reason"] == expected_reason
    assert result["promoted"] is False
    assert result["serving_model_untouched"] is True
    assert result["active_sha256"] == BASE_SHA
    assert served_called is False


def test_split_leakage_and_vram_exceeded_block_fail_closed(tmp_path: Path) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    calls: dict[str, int] = {}
    served = {"sha": CAND_SHA}
    executors = _happy_executors(calls=calls, served=served)

    leaked = _make_request(
        project_id="proj-leak",
        dataset_rows=(),
        train_rows=(DEFAULT_ROWS[0], DEFAULT_ROWS[1]),
        valid_rows=(DEFAULT_ROWS[1], DEFAULT_ROWS[2]),
    )
    res_leak = orch.run(leaked, executors=executors, confirm_swap=True)
    assert res_leak["outcome"] == "blocked"
    assert res_leak["reason"] == "split_leakage_detected"
    assert calls.get("train", 0) == 0

    tight_vram = _make_request(
        project_id="proj-vram",
        base_model="Qwen/Qwen2.5-7B-Instruct",
        available_vram_gb=1.0,
    )
    res_vram = orch.run(tight_vram, executors=executors, confirm_swap=True)
    assert res_vram["outcome"] == "blocked"
    assert res_vram["reason"] == "vram_exceeds_budget"
    assert calls.get("release", 0) == 0
    assert calls.get("train", 0) == 0


def test_confirm_swap_false_keeps_candidate_only(tmp_path: Path) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    req = _make_request()
    calls: dict[str, int] = {}
    served = {"sha": CAND_SHA}
    executors = _happy_executors(calls=calls, served=served)

    result = orch.run(req, executors=executors, confirm_swap=False)

    assert result["outcome"] == "candidate_only"
    assert result["reason"] == "swap_confirmation_required"
    assert result["promoted"] is False
    assert result["serving_model_untouched"] is True
    assert result["active_sha256"] == BASE_SHA
    assert result["candidate_sha256"] == CAND_SHA
    assert calls.get("served_probe", 0) == 0


@pytest.mark.parametrize("mode", [None, "legacy", "manual_override"])
def test_autoforge_cannot_downgrade_swap_without_evidence(tmp_path: Path, mode: str | None) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    req = _make_request(impact_policy=None)
    payload = _passing_eval_payload(policy_digest=req.policy_digest())
    if mode:
        payload["swap_mode"] = mode
    calls: dict[str, int] = {}
    executors = _happy_executors(calls=calls, served={"sha": CAND_SHA}, eval_override=payload)
    result = orch.run(req, executors=executors, confirm_swap=True)
    assert result["reason"] == "swap_rejected"
    assert result["serving_model_untouched"] is True
    assert result["active_sha256"] == BASE_SHA
    assert "served_probe" not in calls


@pytest.mark.parametrize("case", ["policy", "authority", "scope", "digest", "samples", "permission"])
def test_autoforge_rejects_weakened_or_missing_policy_inputs(tmp_path: Path, case: str) -> None:
    orch = AutoForgeOrchestrator(tmp_path / "state")
    req = _make_request()
    payload = _verified_payload(candidate_sha=CAND_SHA, policy_digest=req.policy_digest())
    overrides: dict[str, Any] = {"policy_digest": req.policy_digest(), "min_samples": 20}
    if case == "policy":
        payload["swap_policy"] = {}
    elif case == "authority":
        payload["swap_authorization"] = {}
    else:
        overrides.update({
            "scope": {"require_verification_scope": False},
            "digest": {"policy_digest": OTHER_SHA},
            "samples": {"min_samples": 1},
            "permission": {"required_permissions": frozenset()},
        }[case])
        payload["swap_policy"] = SwapPolicy(**overrides)
    calls: dict[str, int] = {}
    executors = _happy_executors(calls=calls, served={"sha": CAND_SHA}, eval_override=payload)
    result = orch.run(req, executors=executors, confirm_swap=True)
    assert result["reason"] == "swap_rejected"
    assert result["serving_model_untouched"] is True
    assert "served_probe" not in calls
