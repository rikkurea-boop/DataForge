"""DF-140 tests: Level C controlled hypothesis lab."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dataforge_workbench.impact.verification_scope import (
    build_verification_scope,
    validate_verification_scope,
)
from dataforge_workbench.research_map.compatibility import EvidenceRef
from dataforge_workbench.research_map.conflict_resolution import (
    BudgetLimit,
    ConflictDescriptor,
    ConflictingRequirement,
    HypothesisProposal,
    explore_new_hypothesis,
)
from dataforge_workbench.research_map.discovery import (
    SeedManifest,
    StatisticalAnalysisPlan,
    list_negative_results,
)
from dataforge_workbench.research_map.formal_gate import ProofReceipt
from dataforge_workbench.research_map.hypothesis_lab import (
    BaselineSpec,
    HypothesisLabError,
    IndependentEvaluatorSpec,
    approve_hypothesis_run,
    get_hypothesis_experiment,
    intake_from_df155_proposal,
    list_hypothesis_experiments,
    propose_hypothesis_experiment,
    run_hypothesis_experiment,
)
from dataforge_workbench.research_map.receipt_broker import sign_broker_receipt
from dataforge_workbench.research_map.store import RevisionConflictError

TRAIN_DIGEST = hashlib.sha256(b"train-dataset-v1").hexdigest()
TUNING_DIGEST = hashlib.sha256(b"tuning-dataset-v1").hexdigest()
EVAL_DIGEST = hashlib.sha256(b"held-out-eval-v1").hexdigest()
OTHER_EVAL_DIGEST = hashlib.sha256(b"other-held-out-eval-v2").hexdigest()
MODEL_SHA = hashlib.sha256(b"base-model-weights-v1").hexdigest()


def _evaluator(
    *,
    author: str = "independent-eval-bot",
    eval_digest: str = EVAL_DIGEST,
    train_digest: str = TRAIN_DIGEST,
    tuning_digests: list[str] | None = None,
    scoring_version: str = "eval-v1.0",
) -> IndependentEvaluatorSpec:
    return IndependentEvaluatorSpec(
        evaluator_id="eval-suite-01",
        evaluator_author=author,
        eval_digest=eval_digest,
        scoring_version=scoring_version,
        held_out_eval_id="bench-holdout-v1",
        train_dataset_digest=train_digest,
        tuning_dataset_digests=tuning_digests or [],
    )


def _baseline(
    *,
    method_id: str = "known-baseline-v1",
    eval_digest: str = EVAL_DIGEST,
    scoring_version: str = "eval-v1.0",
    score: float | None = 0.72,
    observations: list[float] | None = None,
) -> BaselineSpec:
    return BaselineSpec(
        baseline_method_id=method_id,
        description="Known published baseline method",
        eval_digest=eval_digest,
        scoring_version=scoring_version,
        baseline_score=score,
        baseline_observations=observations,
    )


def _seed_df155_mode_c(tmp_path: Path, project_id: str = "proj-alpha") -> str:
    conflict = ConflictDescriptor(
        conflict_id="cnf-emb-01",
        group_id="grp-blocked-01",
        plan_revision=1,
        methods=["freeze_emb", "update_emb"],
        requirement_a=ConflictingRequirement(
            method_id="freeze_emb",
            requirement="Freeze embeddings at step_1",
            region="embeddings",
            access="freeze",
            step="step_1",
            timing_mandatory=True,
            evidence_refs=[EvidenceRef(location="paperA Sec 3.1", evidence_id="ev-a1")],
        ),
        requirement_b=ConflictingRequirement(
            method_id="update_emb",
            requirement="Update embeddings at step_1",
            region="embeddings",
            access="update",
            step="step_1",
            timing_mandatory=True,
            evidence_refs=[EvidenceRef(location="paperB Sec 2.2", evidence_id="ev-b1")],
        ),
        condition="freeze_emb and update_emb conflict on embeddings at step_1",
        change_needed="Introduce a separate residual adapter hypothesis",
        independent_approved_groups=["grp-ok-01"],
    )
    proposal = HypothesisProposal(
        statement="Residual adapter avoids overwriting frozen embeddings while adding capacity",
        prediction="Macro F1 improves by >= 0.03 over known baseline on held-out eval",
        falsifiable_test="Paired multi-seed run on bench-holdout-v1 against known-baseline-v1",
        baseline_control="known-baseline-v1",
        budget_limit=BudgetLimit(
            max_cost_usd=5.0, max_minutes=30.0, max_runs=2, max_vram_gb=16.0
        ),
        stop_condition="Stop immediately on regression or budget exhaustion",
    )
    decision = explore_new_hypothesis(
        tmp_path,
        project_id,
        conflict_id=conflict.conflict_id,
        hypothesis=proposal,
        actor="human-researcher",
        rationale="Direct Mode C selection with small finite budget",
        idempotency_key="df155-mode-c-01",
        conflict=conflict,
    )
    assert decision["status"] == "pending_df140"
    assert decision["payload"]["handoff_target"] == "DF-140"
    return conflict.conflict_id


def _signed_proof_receipt(tmp_path: Path, *, tamper: bool = False) -> dict:
    scope = build_verification_scope(
        method="exact_oracle",
        inputs=[{"role": "model", "path_or_id": "lemma.lean", "sha256": MODEL_SHA}],
        versions={
            "app_version": "dataforge-test-1.0",
            "model_id": "test-model",
            "model_sha256": MODEL_SHA,
            "dataset_version": "bench-holdout-v1",
            "evaluator_version": "lean4-4.12.0",
        },
        assumptions=["Bounded real arithmetic theorem only."],
        sample_count=1,
        split="theorem",
        holdout_isolated=True,
        not_checked=["real_gpu_hardware"],
        verdict="PASS",
        evidence_refs=[{"id": "ev-lean-1", "kind": "proof", "sha256": EVAL_DIGEST}],
    )
    receipt = ProofReceipt(
        id="proof-001",
        claim_id="exp-claim-001",
        invariant_id="inv-001",
        engine="lean4",
        evidence_ids=("ev-lean-1",),
        evidence_manifest_sha256=EVAL_DIGEST,
        statement_sha256=EVAL_DIGEST,
        kernel_expr_sha256=EVAL_DIGEST,
        definition_closure_sha256=EVAL_DIGEST,
        proof_sha256=MODEL_SHA,
        toolchain="leanprover/lean4:v4.12.0",
        toolchain_sha256=MODEL_SHA,
        dependency_lock_sha256=MODEL_SHA,
        mathlib_revision=None,
        checker_sha256=MODEL_SHA,
        theorem_name="residual_bound_ok",
        axioms=("propext",),
        forbidden_axioms_detected=(),
        non_vacuity_witness="x = 0",
        numeric_domain_scope="THEOREM_REAL_MODEL_ONLY",
        implementation_binding={"binding_status": "VERIFIED", "implementation_sha256": MODEL_SHA},
        sandbox_audit_id="audit-001",
        statement_matches=True,
        kernel_replay_passed=True,
        proof_status="proved",
        reason_code="verified",
        lean_version="4.12.0",
        verification_scope=scope,
    )
    signed = sign_broker_receipt(tmp_path, receipt.to_dict())
    if tamper:
        signed["theorem_name"] = "tampered_theorem"
    return signed


def test_happy_path_df155_mode_c_to_supported_with_df126_scope(tmp_path: Path) -> None:
    conflict_id = _seed_df155_mode_c(tmp_path, "proj-alpha")

    exp = intake_from_df155_proposal(
        tmp_path,
        "proj-alpha",
        conflict_id=conflict_id,
        hypothesis_author="researcher-alice",
        idempotency_key="intake-01",
        experiment_id="exp-happy-01",
        evaluator=_evaluator(),
        baseline=_baseline(score=None, observations=[0.70, 0.71, 0.69]),
        model_id="tiny-llama-dev",
        model_sha256=MODEL_SHA,
    )
    assert exp["status"] == "proposed"
    assert exp["is_invention"] is False
    assert exp["model_swap_triggered"] is False
    assert exp["auto_promoted"] is False
    assert exp["df155_handoff"]["conflict_id"] == conflict_id

    approved = approve_hypothesis_run(
        tmp_path,
        "proj-alpha",
        "exp-happy-01",
        actor="researcher-alice",
        actor_kind="human",
        rationale="Small finite budget approved for controlled experiment",
        idempotency_key="approve-01",
        expected_revision=exp["revision"],
    )
    assert approved["status"] == "approved"
    assert approved["execution_allowed"] is True

    valid_proof = _signed_proof_receipt(tmp_path, tamper=False)
    ran = run_hypothesis_experiment(
        tmp_path,
        "proj-alpha",
        "exp-happy-01",
        idempotency_key="run-01",
        experiment_fn=lambda ctx: {"artifact": "residual_adapter_v1", "cost_usd": 1.25, "minutes": 8.0, "peak_vram_gb": 10.0},
        evaluator_fn=lambda artifact, ev: {
            "eval_digest": ev["eval_digest"],
            "scoring_version": ev["scoring_version"],
            "candidate_observations": [0.78, 0.80, 0.79],
            "baseline_observations": [0.70, 0.71, 0.69],
            "p_values": [0.008],
        },
        statistical_plan=StatisticalAnalysisPlan(
            primary_metric="macro_f1",
            weighting_mode="macro_benchmark",
            alpha=0.05,
            min_seeds=3,
        ),
        seed_manifest=SeedManifest(seeds=[1, 2, 3], completed_seeds=[1, 2, 3]),
        proof_receipt=valid_proof,
        current_implementation_sha256=MODEL_SHA,
        expected_revision=approved["revision"],
    )

    assert ran["status"] == "supported"
    assert ran["is_invention"] is False
    assert ran["model_swap_triggered"] is False
    assert ran["auto_promoted"] is False
    assert ran["latest_outcome"]["metrics"]["statistically_verified"] is True
    assert ran["latest_outcome"]["metrics"]["effective_delta"] > 0.08
    assert ran["proof_check"]["effective_valid"] is True
    iv = ran["independent_verification"]
    assert iv["engine"] == "verification_core"
    assert iv["ok"] is True
    assert iv["verdict"] == "PASS"
    assert len(iv["content_sha256"]) == 64
    assert ran["latest_outcome"]["independent_verification"] == iv
    assert ran["runs"][-1]["independent_verification"] == iv

    scope = validate_verification_scope(ran["verification_scope"], verify_digest=True)
    assert scope["verdict"] == "PASS"
    assert scope["holdout_isolated"] is True
    assert "deep_weight_surgery_df116" in scope["not_checked"]
    assert "production_model_swap" in scope["not_checked"]
    assert "real_gpu_hardware" in scope["not_checked"]
    assert list_negative_results(tmp_path, "proj-alpha") == []


def test_deep_weight_surgery_deferred_waiting_df116(tmp_path: Path) -> None:
    exp = propose_hypothesis_experiment(
        tmp_path,
        "proj-surgery",
        statement="Directly patch raw MLP weight matrix rows",
        prediction="Higher exact match",
        falsifiable_test="Compare patched weights against baseline",
        baseline_control="known-baseline-v1",
        stop_condition="Stop on regression",
        budget_limit=BudgetLimit(max_runs=1, max_cost_usd=2.0),
        hypothesis_author="alice",
        idempotency_key="surg-01",
        experiment_id="exp-surg-01",
        weight_surgery_requested=True,
    )
    assert exp["status"] == "deferred_waiting_df116"
    assert exp["deferred_on"] == "DF-116"
    assert exp["blocked"] is True
    assert exp["execution_allowed"] is False
    assert exp["model_swap_triggered"] is False

    with pytest.raises(HypothesisLabError) as exc_approve:
        approve_hypothesis_run(
            tmp_path,
            "proj-surgery",
            "exp-surg-01",
            actor="alice",
            actor_kind="human",
            rationale="Try to approve anyway",
            idempotency_key="surg-app-01",
        )
    assert exc_approve.value.code == "deferred_waiting_df116"

    exp_op = propose_hypothesis_experiment(
        tmp_path,
        "proj-surgery",
        statement="Edit tensor entries in place",
        prediction="Better calibration",
        falsifiable_test="Holdout eval",
        baseline_control="known-baseline-v1",
        stop_condition="Stop on ECE rise",
        budget_limit=BudgetLimit(max_runs=1),
        hypothesis_author="alice",
        idempotency_key="surg-op-01",
        experiment_id="exp-surg-op-01",
        requested_ops=["raw_weight_patch"],
    )
    assert exp_op["status"] == "deferred_waiting_df116"
    assert "op:raw_weight_patch" in exp_op["surgery_reasons"]


def test_forbidden_novelty_labels_and_self_approval_rejected(tmp_path: Path) -> None:
    for bad_label in ("invention", "breakthrough", "phát minh"):
        with pytest.raises(HypothesisLabError) as exc:
            propose_hypothesis_experiment(
                tmp_path,
                "proj-guard",
                statement="New unverified trick",
                prediction="Improves score",
                falsifiable_test="Holdout test",
                baseline_control="base",
                stop_condition="Stop on fail",
                budget_limit=BudgetLimit(max_runs=1),
                hypothesis_author="alice",
                idempotency_key=f"bad-label-{bad_label}",
                novelty_label=bad_label,
            )
        assert exc.value.code == "forbidden_novelty_label"

    with pytest.raises(HypothesisLabError) as exc_inv:
        propose_hypothesis_experiment(
            tmp_path,
            "proj-guard",
            statement="Trick",
            prediction="Improves score",
            falsifiable_test="Holdout test",
            baseline_control="base",
            stop_condition="Stop on fail",
            budget_limit=BudgetLimit(max_runs=1),
            hypothesis_author="alice",
            idempotency_key="bad-inv-flag",
            is_invention=True,
        )
    assert exc_inv.value.code == "forbidden_novelty_label"

    with pytest.raises(HypothesisLabError) as exc_ceiling:
        propose_hypothesis_experiment(
            tmp_path,
            "proj-guard",
            statement="Huge budget attempt",
            prediction="Improves score",
            falsifiable_test="Holdout test",
            baseline_control="base",
            stop_condition="Stop on cap",
            budget_limit=BudgetLimit(max_cost_usd=9999.0),
            hypothesis_author="alice",
            idempotency_key="huge-budget",
        )
    assert exc_ceiling.value.code == "budget_ceiling_exceeded"

    exp = propose_hypothesis_experiment(
        tmp_path,
        "proj-guard",
        statement="Modest hypothesis",
        prediction="Improves score",
        falsifiable_test="Holdout test",
        baseline_control="base",
        stop_condition="Stop on fail",
        budget_limit=BudgetLimit(max_runs=1, max_cost_usd=1.0),
        hypothesis_author="alice",
        idempotency_key="good-prop",
        experiment_id="exp-guard-01",
    )
    with pytest.raises(HypothesisLabError) as exc_agent:
        approve_hypothesis_run(
            tmp_path,
            "proj-guard",
            exp["experiment_id"],
            actor="agent-runner",
            actor_kind="agent",
            rationale="Self approve",
            idempotency_key="agent-app",
        )
    assert exc_agent.value.code == "agent_self_approval_rejected"

    with pytest.raises(HypothesisLabError) as exc_mcp:
        approve_hypothesis_run(
            tmp_path,
            "proj-guard",
            exp["experiment_id"],
            actor="alice",
            actor_kind="human",
            rationale="MCP approve attempt",
            idempotency_key="mcp-app",
            via_mcp=True,
        )
    assert exc_mcp.value.code == "mcp_approval_rejected"


def test_independent_evaluator_guards_block_self_eval_and_leakage(tmp_path: Path) -> None:
    called = False

    def _should_not_run(ctx):
        nonlocal called
        called = True
        return {}

    with pytest.raises(HypothesisLabError) as exc_self:
        propose_hypothesis_experiment(
            tmp_path,
            "proj-eval",
            statement="Hyp A",
            prediction="Better",
            falsifiable_test="Holdout eval",
            baseline_control="base",
            stop_condition="Stop",
            budget_limit=BudgetLimit(max_runs=1),
            hypothesis_author="Alice",
            idempotency_key="self-eval-intake",
            evaluator=_evaluator(author="  alice "),
            baseline=_baseline(),
        )
    assert exc_self.value.code == "self_evaluation_rejected"

    exp = propose_hypothesis_experiment(
        tmp_path,
        "proj-eval",
        statement="Hyp B",
        prediction="Better",
        falsifiable_test="Holdout eval",
        baseline_control="base",
        stop_condition="Stop",
        budget_limit=BudgetLimit(max_runs=1),
        hypothesis_author="alice",
        idempotency_key="ok-intake",
        experiment_id="exp-leak-01",
    )
    approve_hypothesis_run(
        tmp_path,
        "proj-eval",
        exp["experiment_id"],
        actor="alice",
        actor_kind="human",
        rationale="Approved for eval separation test",
        idempotency_key="app-leak-01",
    )

    with pytest.raises(HypothesisLabError) as exc_self_run:
        run_hypothesis_experiment(
            tmp_path,
            "proj-eval",
            exp["experiment_id"],
            idempotency_key="run-self-01",
            evaluator=_evaluator(author="alice"),
            baseline=_baseline(),
            experiment_fn=_should_not_run,
        )
    assert exc_self_run.value.code == "self_evaluation_rejected"
    assert called is False

    with pytest.raises(HypothesisLabError) as exc_leak:
        run_hypothesis_experiment(
            tmp_path,
            "proj-eval",
            exp["experiment_id"],
            idempotency_key="run-leak-01",
            evaluator=_evaluator(eval_digest=TRAIN_DIGEST, train_digest=TRAIN_DIGEST),
            baseline=_baseline(eval_digest=TRAIN_DIGEST),
            experiment_fn=_should_not_run,
        )
    assert exc_leak.value.code == "data_leakage_rejected"
    assert called is False

    with pytest.raises(HypothesisLabError) as exc_tune_leak:
        run_hypothesis_experiment(
            tmp_path,
            "proj-eval",
            exp["experiment_id"],
            idempotency_key="run-tune-leak-01",
            evaluator=_evaluator(eval_digest=TUNING_DIGEST, tuning_digests=[TUNING_DIGEST]),
            baseline=_baseline(eval_digest=TUNING_DIGEST),
            experiment_fn=_should_not_run,
        )
    assert exc_tune_leak.value.code == "data_leakage_rejected"
    assert called is False

    with pytest.raises(HypothesisLabError) as exc_mismatch:
        run_hypothesis_experiment(
            tmp_path,
            "proj-eval",
            exp["experiment_id"],
            idempotency_key="run-base-mismatch",
            evaluator=_evaluator(),
            baseline=_baseline(eval_digest=OTHER_EVAL_DIGEST),
            experiment_fn=_should_not_run,
        )
    assert exc_mismatch.value.code == "baseline_eval_mismatch"
    assert called is False


def test_negative_results_persisted_for_not_supported_regressed_and_budget_exhausted(
    tmp_path: Path,
) -> None:
    def _setup(eid: str, budget: BudgetLimit) -> dict:
        exp = propose_hypothesis_experiment(
            tmp_path,
            "proj-neg",
            statement=f"Statement {eid}",
            prediction="Beat baseline",
            falsifiable_test="Holdout comparison",
            baseline_control="known-baseline-v1",
            stop_condition="Stop on fail or budget",
            budget_limit=budget,
            hypothesis_author="alice",
            idempotency_key=f"intake-{eid}",
            experiment_id=eid,
            evaluator=_evaluator(),
            baseline=_baseline(score=0.75),
        )
        return approve_hypothesis_run(
            tmp_path,
            "proj-neg",
            eid,
            actor="alice",
            actor_kind="human",
            rationale="Approved",
            idempotency_key=f"approve-{eid}",
            expected_revision=exp["revision"],
        )

    _setup("exp-null", BudgetLimit(max_runs=1, max_cost_usd=2.0))
    res_null = run_hypothesis_experiment(
        tmp_path,
        "proj-neg",
        "exp-null",
        idempotency_key="run-null",
        eval_result={"candidate_score": 0.75, "baseline_score": 0.75},
        run_cost_usd=0.5,
    )
    assert res_null["status"] == "not_supported"
    assert res_null["negative_result_refs"]

    _setup("exp-reg", BudgetLimit(max_runs=1, max_cost_usd=2.0))
    res_reg = run_hypothesis_experiment(
        tmp_path,
        "proj-neg",
        "exp-reg",
        idempotency_key="run-reg",
        eval_result={"candidate_score": 0.62, "baseline_score": 0.75},
        run_cost_usd=0.5,
    )
    assert res_reg["status"] == "regressed"
    assert res_reg["negative_result_refs"]

    _setup("exp-bud", BudgetLimit(max_runs=2, max_cost_usd=1.0))
    res_bud = run_hypothesis_experiment(
        tmp_path,
        "proj-neg",
        "exp-bud",
        idempotency_key="run-bud-over",
        eval_result={"candidate_score": 0.90, "baseline_score": 0.75},
        run_cost_usd=1.5,
    )
    assert res_bud["status"] == "budget_exhausted"
    assert res_bud["budget_usage"]["exhausted"] is True
    assert res_bud["negative_result_refs"]
    assert res_bud["model_swap_triggered"] is False

    negs = list_negative_results(tmp_path, "proj-neg")
    assert len(negs) == 3
    outcomes = {n["reason_code"] for n in negs}
    assert outcomes == {"no_improvement_over_baseline", "regressed_vs_baseline", "budget_exhausted"}
    assert any(n["scientific_outcome"] == "refuted" for n in negs)
    assert any(n["scientific_outcome"] == "null_result" for n in negs)
    assert any(n["scientific_outcome"] == "inconclusive" for n in negs)


def test_tampered_proof_rejected_and_missing_baseline_stays_unverified(tmp_path: Path) -> None:
    for eid in ("exp-proof", "exp-missing-base"):
        propose_hypothesis_experiment(
            tmp_path,
            "proj-proof",
            statement=f"Test {eid}",
            prediction="Better",
            falsifiable_test="Holdout",
            baseline_control="base",
            stop_condition="Stop",
            budget_limit=BudgetLimit(max_runs=2),
            hypothesis_author="alice",
            idempotency_key=f"in-{eid}",
            experiment_id=eid,
            evaluator=_evaluator(),
            baseline=_baseline(score=None),
        )
        approve_hypothesis_run(
            tmp_path,
            "proj-proof",
            eid,
            actor="alice",
            actor_kind="human",
            rationale="Approved",
            idempotency_key=f"ap-{eid}",
        )

    tampered = _signed_proof_receipt(tmp_path, tamper=True)
    res_proof = run_hypothesis_experiment(
        tmp_path,
        "proj-proof",
        "exp-proof",
        idempotency_key="run-tampered",
        proof_receipt=tampered,
        current_implementation_sha256=MODEL_SHA,
        eval_result={"candidate_score": 0.99, "baseline_score": 0.50},
    )
    assert res_proof["status"] == "rejected_invalid_proof"
    assert res_proof["latest_outcome"]["verdict"] == "UNVERIFIED"
    assert res_proof["verification_scope"]["verdict"] == "UNVERIFIED"
    assert res_proof["proof_check"]["effective_valid"] is False

    res_missing = run_hypothesis_experiment(
        tmp_path,
        "proj-proof",
        "exp-missing-base",
        idempotency_key="run-missing-base",
        eval_result={"candidate_score": 0.91},
    )
    assert res_missing["status"] == "UNVERIFIED"
    assert res_missing["reason_code"] == "missing_paired_measurements"
    assert res_missing["verification_scope"]["verdict"] == "UNVERIFIED"


def test_idempotency_revision_conflict_and_project_isolation(tmp_path: Path) -> None:
    exp_a = propose_hypothesis_experiment(
        tmp_path,
        "proj-one",
        statement="Isolated hypothesis",
        prediction="Improves metric",
        falsifiable_test="Holdout test",
        baseline_control="base-v1",
        stop_condition="Stop on cap",
        budget_limit=BudgetLimit(max_runs=2, max_cost_usd=5.0),
        hypothesis_author="alice",
        idempotency_key="idem-intake",
        experiment_id="exp-iso-01",
        evaluator=_evaluator(),
        baseline=_baseline(score=0.70),
    )
    exp_a_replay = propose_hypothesis_experiment(
        tmp_path,
        "proj-one",
        statement="Isolated hypothesis",
        prediction="Improves metric",
        falsifiable_test="Holdout test",
        baseline_control="base-v1",
        stop_condition="Stop on cap",
        budget_limit=BudgetLimit(max_runs=2, max_cost_usd=5.0),
        hypothesis_author="alice",
        idempotency_key="idem-intake",
        experiment_id="exp-iso-01",
        evaluator=_evaluator(),
        baseline=_baseline(score=0.70),
    )
    assert exp_a_replay["revision"] == exp_a["revision"] == 1

    with pytest.raises(RevisionConflictError):
        approve_hypothesis_run(
            tmp_path,
            "proj-one",
            "exp-iso-01",
            actor="alice",
            actor_kind="human",
            rationale="Stale revision",
            idempotency_key="idem-app-stale",
            expected_revision=99,
        )

    approved = approve_hypothesis_run(
        tmp_path,
        "proj-one",
        "exp-iso-01",
        actor="alice",
        actor_kind="human",
        rationale="Fresh revision",
        idempotency_key="idem-app-ok",
        expected_revision=1,
    )
    assert approved["revision"] == 2
    assert (
        approve_hypothesis_run(
            tmp_path,
            "proj-one",
            "exp-iso-01",
            actor="alice",
            actor_kind="human",
            rationale="Fresh revision",
            idempotency_key="idem-app-ok",
            expected_revision=1,
        )["revision"]
        == 2
    )

    run1 = run_hypothesis_experiment(
        tmp_path,
        "proj-one",
        "exp-iso-01",
        idempotency_key="idem-run-1",
        eval_result={"candidate_score": 0.60, "baseline_score": 0.70},
        expected_revision=2,
    )
    run1_replay = run_hypothesis_experiment(
        tmp_path,
        "proj-one",
        "exp-iso-01",
        idempotency_key="idem-run-1",
        eval_result={"candidate_score": 0.60, "baseline_score": 0.70},
        expected_revision=2,
    )
    assert run1_replay["revision"] == run1["revision"] == 3
    assert len(run1_replay["runs"]) == 1
    assert len(list_negative_results(tmp_path, "proj-one")) == 1

    assert list_hypothesis_experiments(tmp_path, "proj-two") == []
    with pytest.raises(FileNotFoundError):
        get_hypothesis_experiment(tmp_path, "proj-two", "exp-iso-01")
    assert len(list_hypothesis_experiments(tmp_path, "proj-one")) == 1


@pytest.mark.parametrize(
    "blocked_op",
    [
        "merge_stack",
        "weight_merge",
        "tsv_m",
        "iso_c",
        "ties",
        "dare",
        "laser",
        "lora_surgery",
        "spectral_surgery",
        "deep_weight_edit",
    ],
)
def test_df116_merge_and_deep_weight_edit_ops_blocked_in_core_lab(
    tmp_path: Path, blocked_op: str
) -> None:
    exp = propose_hypothesis_experiment(
        tmp_path,
        "proj-df116-block",
        statement=f"Attempt {blocked_op} inside core hypothesis lab",
        prediction="Higher accuracy",
        falsifiable_test="Holdout eval",
        baseline_control="known-baseline-v1",
        stop_condition="Stop on regression",
        budget_limit=BudgetLimit(max_runs=1, max_cost_usd=2.0),
        hypothesis_author="alice",
        idempotency_key=f"df116-propose-{blocked_op}",
        requested_ops=[blocked_op],
    )
    assert exp["status"] == "deferred_waiting_df116"
    assert exp["deferred_on"] == "DF-116"
    assert exp["blocked"] is True
    assert exp["execution_allowed"] is False
    assert f"op:{blocked_op}" in exp["surgery_reasons"]


def test_runtime_artifact_weight_merge_blocked_before_evaluator(tmp_path: Path) -> None:
    eval_called = False

    def _eval_should_not_run(artifact, ev):
        nonlocal eval_called
        eval_called = True
        return {"candidate_score": 0.99, "baseline_score": 0.50}

    exp = propose_hypothesis_experiment(
        tmp_path,
        "proj-rt-block",
        statement="Innocent-looking proposal that tries DF-116 merge at runtime",
        prediction="Improves score",
        falsifiable_test="Holdout eval",
        baseline_control="known-baseline-v1",
        stop_condition="Stop on fail",
        budget_limit=BudgetLimit(max_runs=1, max_cost_usd=2.0),
        hypothesis_author="alice",
        idempotency_key="rt-block-prop",
        experiment_id="exp-rt-block",
        evaluator=_evaluator(),
        baseline=_baseline(score=0.70),
    )
    approved = approve_hypothesis_run(
        tmp_path,
        "proj-rt-block",
        "exp-rt-block",
        actor="alice",
        actor_kind="human",
        rationale="Approved for runtime block test",
        idempotency_key="rt-block-app",
        expected_revision=exp["revision"],
    )
    blocked = run_hypothesis_experiment(
        tmp_path,
        "proj-rt-block",
        "exp-rt-block",
        idempotency_key="rt-block-run",
        experiment_fn=lambda ctx: {"ops_performed": ["ties"]},
        evaluator_fn=_eval_should_not_run,
        expected_revision=approved["revision"],
    )
    assert blocked["status"] == "deferred_waiting_df116"
    assert blocked["deferred_on"] == "DF-116"
    assert blocked["blocked"] is True
    assert blocked["execution_allowed"] is False
    assert "op:ties" in blocked["surgery_reasons"]
    assert eval_called is False


def test_eval_output_integrity_and_control_checks(tmp_path: Path) -> None:
    cases = [
        ("holdout_false", {"holdout_isolated": False}, "data_leakage_rejected"),
        ("split_mismatch", {"eval_split": "train"}, "eval_split_mismatch"),
        ("train_digest_leak", {"train_dataset_digest": EVAL_DIGEST}, "data_leakage_rejected"),
        ("tuning_digest_leak", {"tuning_dataset_digests": [EVAL_DIGEST]}, "data_leakage_rejected"),
        ("base_eval_mismatch", {"baseline_eval_digest": OTHER_EVAL_DIGEST}, "baseline_eval_mismatch"),
        ("base_score_ver", {"baseline_scoring_version": "eval-v9.9"}, "baseline_scoring_mismatch"),
        ("base_method", {"baseline_method_id": "different-base"}, "baseline_method_mismatch"),
    ]
    for idx, (label, bad_field, expected_code) in enumerate(cases):
        eid = f"exp-int-{idx}"
        exp = propose_hypothesis_experiment(
            tmp_path,
            "proj-integrity",
            statement=f"Integrity case {label}",
            prediction="Beat baseline",
            falsifiable_test="Holdout",
            baseline_control="known-baseline-v1",
            stop_condition="Stop",
            budget_limit=BudgetLimit(max_runs=1, max_cost_usd=2.0),
            hypothesis_author="alice",
            idempotency_key=f"int-prop-{label}",
            experiment_id=eid,
            evaluator=_evaluator(),
            baseline=_baseline(score=0.72),
        )
        approved = approve_hypothesis_run(
            tmp_path,
            "proj-integrity",
            eid,
            actor="alice",
            actor_kind="human",
            rationale="Approved",
            idempotency_key=f"int-app-{label}",
            expected_revision=exp["revision"],
        )
        eval_payload = {
            "eval_digest": EVAL_DIGEST,
            "scoring_version": "eval-v1.0",
            "candidate_score": 0.85,
            "baseline_score": 0.72,
            **bad_field,
        }
        with pytest.raises(HypothesisLabError) as exc:
            run_hypothesis_experiment(
                tmp_path,
                "proj-integrity",
                eid,
                idempotency_key=f"int-run-{label}",
                eval_result=eval_payload,
                expected_revision=approved["revision"],
            )
        assert exc.value.code == expected_code, f"{label}: got {exc.value.code}"


def test_independent_verifier_failure_downgrades_supported_to_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataforge_workbench.research_map.hypothesis_lab as lab_mod

    exp = propose_hypothesis_experiment(
        tmp_path,
        "proj-iv-fail",
        statement="Verifier gate check",
        prediction="Higher score",
        falsifiable_test="Holdout",
        baseline_control="known-baseline-v1",
        stop_condition="Stop",
        budget_limit=BudgetLimit(max_runs=1, max_cost_usd=2.0),
        hypothesis_author="alice",
        idempotency_key="iv-fail-prop",
        experiment_id="exp-iv-fail",
        evaluator=_evaluator(),
        baseline=_baseline(score=0.70),
    )
    approved = approve_hypothesis_run(
        tmp_path,
        "proj-iv-fail",
        "exp-iv-fail",
        actor="alice",
        actor_kind="human",
        rationale="Approved",
        idempotency_key="iv-fail-app",
        expected_revision=exp["revision"],
    )

    monkeypatch.setattr(
        lab_mod,
        "_run_independent_verification",
        lambda **kwargs: {
            "engine": "verification_core",
            "bundle_id": "df140-fake",
            "verdict": "FAIL",
            "ok": False,
            "content_sha256": "0" * 64,
            "blocking_reasons": ["scope_digest_mismatch"],
            "not_checked": [],
        },
    )
    res = run_hypothesis_experiment(
        tmp_path,
        "proj-iv-fail",
        "exp-iv-fail",
        idempotency_key="iv-fail-run",
        eval_result={
            "eval_digest": EVAL_DIGEST,
            "scoring_version": "eval-v1.0",
            "candidate_score": 0.90,
            "baseline_score": 0.70,
        },
        expected_revision=approved["revision"],
    )
    assert res["status"] == "UNVERIFIED"
    assert res["reason_code"] == "independent_verifier_rejected"
    assert res["verification_scope"]["verdict"] == "UNVERIFIED"
    assert "independent_verifier_rejected" in res["verification_scope"]["not_checked"]
    assert res["independent_verification"]["ok"] is False
    assert res["model_swap_triggered"] is False
    assert res["auto_promoted"] is False


def test_cli_research_tool_runs_independent_verifier_and_blocks_df116_merge(
    tmp_path: Path,
) -> None:
    from dataforge_workbench.cli.research_tools import research_tool

    blocked = research_tool(
        tmp_path,
        "proj-cli",
        {
            "operation": "experiment-propose",
            "inputs": {
                "statement": "Merge LoRA stacks inside lab",
                "prediction": "Higher score",
                "falsifiable_test": "Holdout",
                "baseline_control": "known-baseline-v1",
                "stop_condition": "Stop",
                "budget_limit": {"max_runs": 1, "max_cost_usd": 2.0},
                "hypothesis_author": "alice",
                "idempotency_key": "cli-df116",
                "requested_ops": ["merge_stack"],
            },
        },
    )
    assert blocked["status"] == "deferred_waiting_df116"
    assert blocked["deferred_on"] == "DF-116"

    proposed = research_tool(
        tmp_path,
        "proj-cli",
        {
            "operation": "experiment-propose",
            "inputs": {
                "statement": "Controlled adapter hypothesis",
                "prediction": "Higher F1",
                "falsifiable_test": "Holdout eval",
                "baseline_control": "known-baseline-v1",
                "stop_condition": "Stop on regression",
                "budget_limit": {"max_runs": 1, "max_cost_usd": 2.0},
                "hypothesis_author": "alice",
                "idempotency_key": "cli-ok",
                "experiment_id": "exp-cli-ok",
                "evaluator": _evaluator().to_dict(),
                "baseline": _baseline(score=0.72).to_dict(),
            },
        },
    )
    approved = research_tool(
        tmp_path,
        "proj-cli",
        {
            "operation": "experiment-approve",
            "inputs": {
                "experiment_id": "exp-cli-ok",
                "actor": "alice",
                "rationale": "Human approved",
                "idempotency_key": "cli-app",
                "expected_revision": proposed["revision"],
            },
        },
        review=True,
    )
    evaluated = research_tool(
        tmp_path,
        "proj-cli",
        {
            "operation": "experiment-evaluate",
            "inputs": {
                "experiment_id": "exp-cli-ok",
                "idempotency_key": "cli-run",
                "eval_result": {
                    "eval_digest": EVAL_DIGEST,
                    "scoring_version": "eval-v1.0",
                    "eval_split": "held_out",
                    "holdout_isolated": True,
                    "candidate_score": 0.81,
                    "baseline_score": 0.72,
                },
                "expected_revision": approved["revision"],
            },
        },
        review=True,
    )
    assert evaluated["status"] == "supported"
    assert evaluated["independent_verification"]["engine"] == "verification_core"
    assert evaluated["independent_verification"]["ok"] is True
    assert evaluated["independent_verification"]["verdict"] == "PASS"
    assert evaluated["model_swap_triggered"] is False
    assert evaluated["auto_promoted"] is False
