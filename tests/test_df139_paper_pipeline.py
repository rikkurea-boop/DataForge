"""Tests for DF-139 single-paper Paper2Exec execution and benefit pipeline."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.impact.verification_scope import validate_verification_scope
from dataforge_workbench.research_map.compiler import submit_compile_codegen
from dataforge_workbench.research_map.discovery import list_negative_results
from dataforge_workbench.research_map.paper_pipeline import (
    PaperPipelineError,
    approve_paper_pipeline,
    build_studio_handoff_for_pipeline,
    cancel_paper_pipeline,
    extract_method_stage,
    get_paper_pipeline,
    list_paper_pipelines,
    record_project_benefit_stage,
    record_reproduction_stage,
    run_isolated_stage,
)
from dataforge_workbench.research_map.store import RevisionConflictError

_BUDGET = {
    "max_runtime_seconds": 30.0,
    "max_output_bytes": 65_536,
    "max_cost_usd": 0.5,
}
_DUMMY_SHA = sha256(b"evidence-payload").hexdigest()
_EVAL_DIGEST = sha256(b"held-out-eval-v1").hexdigest()
_MODEL_SHA = sha256(b"model-weights-v1").hexdigest()


def _base_script() -> str:
    return (
        "import json\n"
        "def score_fn(xs):\n"
        "    return sum(xs) / len(xs)\n"
        "print(json.dumps({'checks': {'golden': 'passed'}, 'metric': score_fn([0.8, 0.84])}))\n"
    )


def _extract(
    tmp_path: Path,
    *,
    project_id: str = "proj-a",
    pipeline_id: str = "pipe-1",
    script_text: str | None = None,
    has_external_code: bool = False,
    external_code_url: str | None = None,
    auto_execute_external_code: bool = False,
    budget_limit: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    return extract_method_stage(
        tmp_path,
        project_id,
        pipeline_id,
        paper_id="arxiv-2501-00001",
        paper_title="Deterministic Verification Method",
        claims=[{"id": "claim-main", "statement": "Improves held-out accuracy by +0.04"}],
        evidence_refs=[{"id": "eq-1", "kind": "equation", "sha256": _DUMMY_SHA}],
        target_metric="accuracy",
        required_inputs=[{"name": "eval_set", "format": "jsonl"}],
        script_text=script_text or _base_script(),
        test_text="assert True\n",
        symbol_bindings=[{"symbol": "s", "function_name": "score_fn"}],
        has_external_code=has_external_code,
        external_code_url=external_code_url,
        auto_execute_external_code=auto_execute_external_code,
        budget_limit=budget_limit if budget_limit is not None else dict(_BUDGET),
        paper_baseline_metric=0.82,
        versions={
            "app_version": "1.0.0",
            "model_id": "base-model",
            "model_sha256": _MODEL_SHA,
            "dataset_version": "ds-v1",
            "evaluator_version": "eval-v1",
        },
        idempotency_key=idempotency_key,
    )


def _studio_project(project_id: str = "proj-a") -> dict[str, Any]:
    return {
        "id": project_id,
        "revision": 3,
        "branches": {
            "main": {
                "id": "main",
                "name": "Main Branch",
                "parameters": {"lr": 1e-4},
            }
        },
    }


def _mock_runner(metric: float = 0.82, **extra: Any):
    calls: list[dict[str, Any]] = []

    def _run(ctx: dict[str, Any]) -> dict[str, Any]:
        calls.append(ctx)
        assert ctx["allow_network"] is False
        return {
            "verified": True,
            "exit_code": 0,
            "reason_code": "ok",
            "observed_metric": metric,
            "stdout_sha256": sha256(f"metric:{metric}".encode()).hexdigest(),
            "output_bytes": 128,
            "runtime_seconds": 0.25,
            "cost_usd": 0.01,
            "env_fingerprint": {"determinism_class": ctx["determinism_class"]},
            **extra,
        }

    return _run, calls


def test_happy_path_end_to_end_and_handoff(tmp_path: Path) -> None:
    extracted = _extract(tmp_path)
    assert extracted["state"] == "awaiting_approval"
    assert extracted["executed_external_code"] is False
    assert extracted["network_allowed"] is False
    assert extracted["model_swap_triggered"] is False
    assert extracted["weights_merged"] is False

    # Draft handoff allowed before measurement, strictly marked unverified.
    draft = build_studio_handoff_for_pipeline(
        tmp_path,
        "proj-a",
        "pipe-1",
        _studio_project(),
        "main",
        target="local_ssh",
        draft=True,
    )
    assert draft["is_draft"] is True
    assert draft["evidence_verified"] is False
    assert draft["smoke_check_verified"] is False

    # Non-draft handoff blocked before benefit measurement passes.
    with pytest.raises(PaperPipelineError) as exc_info:
        build_studio_handoff_for_pipeline(
            tmp_path,
            "proj-a",
            "pipe-1",
            _studio_project(),
            "main",
            smoke_check_report={"all_passed": True, "elapsed_ms": 12},
        )
    assert exc_info.value.code == "stage_violation"

    approved = approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-1",
        expected_bundle_digest=extracted["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    assert approved["state"] == "approved"
    assert approved["approval"]["actor_kind"] == "human"

    runner, calls = _mock_runner(metric=0.82)
    ran = run_isolated_stage(
        tmp_path,
        "proj-a",
        "pipe-1",
        allow_network=False,
        runner=runner,
    )
    assert len(calls) == 1
    assert ran["state"] == "ran_isolated"
    assert ran["executed_external_code"] is False
    assert ran["isolated_run"]["network_allowed"] is False
    assert ran["isolated_run"]["observed_metric"] == pytest.approx(0.82)

    reproduced = record_reproduction_stage(
        tmp_path,
        "proj-a",
        "pipe-1",
        paper_baseline=0.82,
        candidate_metric=0.825,
        tolerance=0.01,
        sample_count=100,
        holdout_isolated=False,
        assumptions=["single_seed_deterministic"],
        not_checked=["multi_seed_variance"],
    )
    assert reproduced["state"] == "reproduction_recorded"
    assert reproduced["reproduction"]["status"] == "reproduced"
    repro_scope = validate_verification_scope(
        reproduced["reproduction"]["verification_scope"], verify_digest=True
    )
    assert repro_scope["verdict"] == "PASS"
    assert "multi_seed_variance" in repro_scope["not_checked"]
    assert "external_code_not_executed" in repro_scope["not_checked"]

    benefit = record_project_benefit_stage(
        tmp_path,
        "proj-a",
        "pipe-1",
        held_out_eval_id="eval-2026-q1",
        eval_digest=_EVAL_DIGEST,
        baseline_score=0.70,
        candidate_score=0.75,
        improved_count=18,
        regressed_count=4,
        unchanged_count=28,
        cost_summary={"runtime_seconds": 0.25, "cost_usd": 0.01},
    )
    assert benefit["state"] == "benefit_measured"
    assert benefit["benefit"]["benefit_verdict"] == "improved"
    assert benefit["benefit"]["negative_result_recorded"] is False
    assert benefit["benefit"]["model_swap_triggered"] is False
    assert benefit["benefit"]["weights_merged"] is False
    assert benefit["model_swap_triggered"] is False
    assert benefit["weights_merged"] is False
    benefit_scope = validate_verification_scope(
        benefit["benefit"]["verification_scope"], verify_digest=True
    )
    assert benefit_scope["verdict"] == "PASS"
    assert benefit_scope["holdout_isolated"] is True
    assert list_negative_results(tmp_path, "proj-a") == []

    handoff = build_studio_handoff_for_pipeline(
        tmp_path,
        "proj-a",
        "pipe-1",
        _studio_project(),
        "main",
        target="local_ssh",
        smoke_check_report={"all_passed": True, "elapsed_ms": 42},
    )
    assert handoff["is_draft"] is False
    assert handoff["evidence_verified"] is True
    assert handoff["smoke_check_verified"] is True
    assert handoff["requires_explicit_user_launch"] is True
    assert handoff["contains_secrets"] is False
    assert len(handoff["handoff_digest"]) == 64

    loaded = get_paper_pipeline(tmp_path, "proj-a", "pipe-1")
    assert loaded["revision"] == benefit["revision"]
    assert len(list_paper_pipelines(tmp_path, "proj-a")) == 1
    assert list_paper_pipelines(tmp_path, "proj-b") == []


def test_agent_self_approval_and_mcp_approval_rejected(tmp_path: Path) -> None:
    extracted = _extract(tmp_path)

    for bad_kind in ("agent", "mcp", "bot", "system", "auto", ""):
        with pytest.raises(PermissionError):
            approve_paper_pipeline(
                tmp_path,
                "proj-a",
                "pipe-1",
                expected_bundle_digest=extracted["bundle_digest"],
                actor_id="alice",
                actor_kind=bad_kind,
                budget_limit=dict(_BUDGET),
            )

    with pytest.raises(PermissionError):
        approve_paper_pipeline(
            tmp_path,
            "proj-a",
            "pipe-1",
            expected_bundle_digest=extracted["bundle_digest"],
            actor_id="agent:planner",
            actor_kind="human",
            budget_limit=dict(_BUDGET),
        )

    with pytest.raises(PermissionError):
        approve_paper_pipeline(
            tmp_path,
            "proj-a",
            "pipe-1",
            expected_bundle_digest=extracted["bundle_digest"],
            actor_id="alice",
            actor_kind="human",
            budget_limit=dict(_BUDGET),
            via_mcp=True,
        )

    state = get_paper_pipeline(tmp_path, "proj-a", "pipe-1")
    assert state["state"] == "awaiting_approval"
    assert state["approval"] is None


def test_stage_skip_rejected(tmp_path: Path) -> None:
    extracted = _extract(tmp_path)
    runner, calls = _mock_runner()

    # Cannot run isolated before human approval.
    with pytest.raises(PaperPipelineError) as exc_run:
        run_isolated_stage(tmp_path, "proj-a", "pipe-1", runner=runner)
    assert exc_run.value.code == "stage_violation"
    assert calls == []

    # Cannot record reproduction before isolated run.
    with pytest.raises(PaperPipelineError) as exc_repro:
        record_reproduction_stage(
            tmp_path,
            "proj-a",
            "pipe-1",
            paper_baseline=0.82,
            candidate_metric=0.82,
            tolerance=0.01,
        )
    assert exc_repro.value.code == "stage_violation"

    # Cannot measure benefit before reproduction check.
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-1",
        expected_bundle_digest=extracted["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    with pytest.raises(PaperPipelineError) as exc_ben_early:
        record_project_benefit_stage(
            tmp_path,
            "proj-a",
            "pipe-1",
            held_out_eval_id="eval-1",
            eval_digest=_EVAL_DIGEST,
            baseline_score=0.70,
            candidate_score=0.75,
        )
    assert exc_ben_early.value.code == "stage_violation"

    run_isolated_stage(tmp_path, "proj-a", "pipe-1", runner=runner)
    with pytest.raises(PaperPipelineError) as exc_ben_no_repro:
        record_project_benefit_stage(
            tmp_path,
            "proj-a",
            "pipe-1",
            held_out_eval_id="eval-1",
            eval_digest=_EVAL_DIGEST,
            baseline_score=0.70,
            candidate_score=0.75,
        )
    assert exc_ben_no_repro.value.code == "stage_violation"


def test_post_approval_tampering_invalidates_digest_and_blocks_run(tmp_path: Path) -> None:
    # Case 1: compile artifact modified after approval.
    extracted = _extract(tmp_path, pipeline_id="pipe-tamper-artifact")
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-tamper-artifact",
        expected_bundle_digest=extracted["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    submit_compile_codegen(
        tmp_path,
        "proj-a",
        extracted["compile_artifact_id"],
        {"script_text": _base_script() + "# tampered\n", "test_text": "assert True\n"},
    )
    runner, calls = _mock_runner()
    with pytest.raises(PaperPipelineError) as exc_art:
        run_isolated_stage(tmp_path, "proj-a", "pipe-tamper-artifact", runner=runner)
    assert exc_art.value.code == "approval_invalidated"
    assert calls == []
    assert (
        get_paper_pipeline(tmp_path, "proj-a", "pipe-tamper-artifact")["state"]
        == "approval_invalidated"
    )

    # Case 2: pipeline JSON method/budget edited directly on disk after approval.
    extracted2 = _extract(tmp_path, pipeline_id="pipe-tamper-json")
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-tamper-json",
        expected_bundle_digest=extracted2["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    path = (
        tmp_path
        / "research_map"
        / "paper_pipelines"
        / "proj-a"
        / "pipe-tamper-json.json"
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["budget_limit"]["max_cost_usd"] = 999.0
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(PaperPipelineError) as exc_json:
        run_isolated_stage(tmp_path, "proj-a", "pipe-tamper-json", runner=runner)
    assert exc_json.value.code == "approval_invalidated"
    assert calls == []


def test_external_code_network_and_budget_guards(tmp_path: Path) -> None:
    marker = tmp_path / "should_not_exist.txt"
    evil_script = (
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('EXECUTED', encoding='utf-8')\n"
        "def score_fn(xs):\n"
        "    return 0.0\n"
    )

    # Auto-execute external code blocked during extract.
    with pytest.raises(PaperPipelineError) as exc_auto:
        _extract(
            tmp_path,
            pipeline_id="pipe-auto",
            script_text=evil_script,
            external_code_url="https://example.com/repo",
            auto_execute_external_code=True,
        )
    assert exc_auto.value.code == "external_code_blocked"
    assert not marker.exists()

    # Extraction never executes script_text.
    extracted = _extract(
        tmp_path,
        pipeline_id="pipe-ext",
        script_text=evil_script,
        external_code_url="https://example.com/repo",
        has_external_code=True,
    )
    assert not marker.exists()
    assert extracted["method"]["has_external_code"] is True
    assert extracted["executed_external_code"] is False

    # Approving without explicit external-code approval blocks run_isolated.
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-ext",
        expected_bundle_digest=extracted["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
        approve_external_code=False,
    )
    runner, calls = _mock_runner()
    with pytest.raises(PaperPipelineError) as exc_ext:
        run_isolated_stage(tmp_path, "proj-a", "pipe-ext", runner=runner)
    assert exc_ext.value.code == "external_code_blocked"
    assert calls == []

    # Network enabled rejected fail-closed.
    with pytest.raises(PaperPipelineError) as exc_net:
        run_isolated_stage(
            tmp_path, "proj-a", "pipe-ext", allow_network=True, runner=runner
        )
    assert exc_net.value.code == "network_forbidden"

    # auto_execute_external_code rejected on run_isolated.
    with pytest.raises(PaperPipelineError) as exc_run_auto:
        run_isolated_stage(
            tmp_path,
            "proj-a",
            "pipe-ext",
            auto_execute_external_code=True,
            runner=runner,
        )
    assert exc_run_auto.value.code == "external_code_blocked"

    # Budget overrun blocked pre-run and post-run.
    extracted_b = _extract(tmp_path, pipeline_id="pipe-budget")
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-budget",
        expected_bundle_digest=extracted_b["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    with pytest.raises(PaperPipelineError) as exc_pre:
        run_isolated_stage(
            tmp_path,
            "proj-a",
            "pipe-budget",
            requested_budget={"cost_usd": 5.0},
            runner=runner,
        )
    assert exc_pre.value.code == "budget_exceeded"
    assert calls == []

    over_runner, over_calls = _mock_runner(cost_usd=1.25)
    with pytest.raises(PaperPipelineError) as exc_post:
        run_isolated_stage(
            tmp_path, "proj-a", "pipe-budget", runner=over_runner
        )
    assert exc_post.value.code == "budget_exceeded"
    assert len(over_calls) == 1
    assert get_paper_pipeline(tmp_path, "proj-a", "pipe-budget")["state"] == "failed"


@pytest.mark.parametrize(
    ("pipeline_id", "repro_cand", "baseline", "candidate", "imp", "reg", "expected_verdict", "expected_repro"),
    [
        ("pipe-neg-equal", 0.82, 0.75, 0.75, 5, 5, "no_improvement", "reproduced"),
        ("pipe-neg-regress", 0.82, 0.75, 0.71, 2, 9, "regressed", "reproduced"),
        ("pipe-neg-not-repro", 0.50, 0.75, 0.78, 8, 2, "no_improvement", "not_reproduced"),
        ("pipe-neg-counts", 0.82, 0.75, 0.76, 3, 7, "regressed", "reproduced"),
    ],
)
def test_negative_result_automatically_recorded(
    tmp_path: Path,
    pipeline_id: str,
    repro_cand: float,
    baseline: float,
    candidate: float,
    imp: int,
    reg: int,
    expected_verdict: str,
    expected_repro: str,
) -> None:
    extracted = _extract(tmp_path, pipeline_id=pipeline_id)
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        pipeline_id,
        expected_bundle_digest=extracted["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    runner, _ = _mock_runner(metric=repro_cand)
    run_isolated_stage(tmp_path, "proj-a", pipeline_id, runner=runner)
    repro = record_reproduction_stage(
        tmp_path,
        "proj-a",
        pipeline_id,
        paper_baseline=0.82,
        candidate_metric=repro_cand,
        tolerance=0.02,
    )
    assert repro["reproduction"]["status"] == expected_repro

    benefit = record_project_benefit_stage(
        tmp_path,
        "proj-a",
        pipeline_id,
        held_out_eval_id="eval-neg",
        eval_digest=_EVAL_DIGEST,
        baseline_score=baseline,
        candidate_score=candidate,
        improved_count=imp,
        regressed_count=reg,
    )
    assert benefit["benefit"]["benefit_verdict"] == expected_verdict
    assert benefit["benefit"]["negative_result_recorded"] is True
    assert benefit["benefit"]["negative_result_id"] is not None
    assert benefit["benefit"]["model_swap_triggered"] is False

    negatives = list_negative_results(tmp_path, "proj-a")
    assert any(item["id"] == benefit["benefit"]["negative_result_id"] for item in negatives)


def test_partial_reproduction_and_inconclusive_statuses(tmp_path: Path) -> None:
    e1 = _extract(tmp_path, pipeline_id="pipe-partial")
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-partial",
        expected_bundle_digest=e1["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    runner, _ = _mock_runner(metric=0.79)
    run_isolated_stage(tmp_path, "proj-a", "pipe-partial", runner=runner)
    r1 = record_reproduction_stage(
        tmp_path,
        "proj-a",
        "pipe-partial",
        paper_baseline=0.82,
        candidate_metric=0.79,
        tolerance=0.01,
        partial_tolerance=0.05,
    )
    assert r1["reproduction"]["status"] == "partially_reproduced"
    assert r1["reproduction"]["verification_scope"]["verdict"] == "INCONCLUSIVE"

    e2 = _extract(tmp_path, pipeline_id="pipe-inc")
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-inc",
        expected_bundle_digest=e2["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    run_isolated_stage(tmp_path, "proj-a", "pipe-inc", runner=runner)
    r2 = record_reproduction_stage(
        tmp_path,
        "proj-a",
        "pipe-inc",
        paper_baseline=0.82,
        candidate_metric=None,
        tolerance=0.01,
    )
    assert r2["reproduction"]["status"] == "inconclusive"
    assert r2["reproduction"]["verification_scope"]["verdict"] == "UNVERIFIED"


def test_missing_held_out_measurements_stay_unverified(tmp_path: Path) -> None:
    extracted = _extract(tmp_path)
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-1",
        expected_bundle_digest=extracted["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    runner, _ = _mock_runner(metric=0.82)
    run_isolated_stage(tmp_path, "proj-a", "pipe-1", runner=runner)
    record_reproduction_stage(
        tmp_path,
        "proj-a",
        "pipe-1",
        paper_baseline=0.82,
        candidate_metric=0.82,
        tolerance=0.01,
    )

    benefit = record_project_benefit_stage(
        tmp_path,
        "proj-a",
        "pipe-1",
        held_out_eval_id="eval-missing",
        eval_digest="",
        baseline_score=None,
        candidate_score=0.82,
    )
    assert benefit["benefit"]["benefit_verdict"] == "UNVERIFIED"
    assert benefit["benefit"]["verification_scope"]["verdict"] == "UNVERIFIED"
    assert benefit["benefit"]["negative_result_recorded"] is False
    assert benefit["benefit"]["model_swap_triggered"] is False

    # Non-draft handoff stays blocked for UNVERIFIED benefit.
    with pytest.raises(PaperPipelineError) as exc:
        build_studio_handoff_for_pipeline(
            tmp_path,
            "proj-a",
            "pipe-1",
            _studio_project(),
            "main",
            smoke_check_report={"all_passed": True, "elapsed_ms": 10},
        )
    assert exc.value.code == "stage_violation"


def test_idempotency_revision_conflict_project_isolation_and_cancel(tmp_path: Path) -> None:
    # Idempotent extract replay.
    e1 = _extract(tmp_path, idempotency_key="k-extract")
    e2 = _extract(tmp_path, idempotency_key="k-extract")
    assert e1["revision"] == e2["revision"] == 1

    # CAS revision conflict.
    with pytest.raises(RevisionConflictError):
        approve_paper_pipeline(
            tmp_path,
            "proj-a",
            "pipe-1",
            expected_bundle_digest=e1["bundle_digest"],
            actor_id="alice",
            actor_kind="human",
            budget_limit=dict(_BUDGET),
            expected_revision=99,
        )

    approved = approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-1",
        expected_bundle_digest=e1["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
        idempotency_key="k-approve",
        expected_revision=1,
    )
    assert approved["revision"] == 2

    # Idempotent isolated execution does not call runner twice.
    runner, calls = _mock_runner(metric=0.82)
    r1 = run_isolated_stage(
        tmp_path,
        "proj-a",
        "pipe-1",
        runner=runner,
        idempotency_key="k-run",
        expected_revision=2,
    )
    r2 = run_isolated_stage(
        tmp_path,
        "proj-a",
        "pipe-1",
        runner=runner,
        idempotency_key="k-run",
    )
    assert len(calls) == 1
    assert r1["revision"] == r2["revision"] == 3

    # Project mismatch rejected (caller proj-b cannot read/mutate proj-a's pipeline copied in).
    wrong_dir = tmp_path / "research_map" / "paper_pipelines" / "proj-b"
    wrong_dir.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "research_map" / "paper_pipelines" / "proj-a" / "pipe-1.json"
    (wrong_dir / "pipe-1.json").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(PaperPipelineError) as exc_proj:
        get_paper_pipeline(tmp_path, "proj-b", "pipe-1")
    assert exc_proj.value.code == "project_mismatch"

    with pytest.raises(PaperPipelineError) as exc_handoff_proj:
        build_studio_handoff_for_pipeline(
            tmp_path,
            "proj-a",
            "pipe-1",
            _studio_project("proj-other"),
            "main",
            draft=True,
        )
    assert exc_handoff_proj.value.code == "project_mismatch"

    # Cancellation preserves full prior history & artifacts and blocks further stages.
    cancelled = cancel_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-1",
        reason="superseded",
        actor_id="alice",
        expected_revision=3,
    )
    assert cancelled["state"] == "cancelled"
    assert cancelled["cancelled"] is True
    assert cancelled["isolated_run"] is not None
    assert cancelled["approval"] is not None
    assert [h["stage"] for h in cancelled["history"]] == [
        "extract",
        "approve",
        "run_isolated",
        "cancel",
    ]

    with pytest.raises(PaperPipelineError) as exc_after_cancel:
        record_reproduction_stage(
            tmp_path,
            "proj-a",
            "pipe-1",
            paper_baseline=0.82,
            candidate_metric=0.82,
            tolerance=0.01,
        )
    assert exc_after_cancel.value.code == "cancelled"


def test_real_os_sandbox_runner_integration(tmp_path: Path) -> None:
    # Verify default runner path delegates cleanly to SandboxedResearchRunner (offline).
    if not Path(sys.executable).is_file():
        pytest.skip("Python executable unavailable")
    extracted = _extract(tmp_path, pipeline_id="pipe-real-sbx")
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        "pipe-real-sbx",
        expected_bundle_digest=extracted["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    ran = run_isolated_stage(
        tmp_path,
        "proj-a",
        "pipe-real-sbx",
        allow_network=False,
    )
    assert ran["state"] == "ran_isolated"
    assert ran["isolated_run"]["runner_kind"] == "os_sandbox_bridge"
    assert ran["isolated_run"]["network_allowed"] is False
    assert ran["isolated_run"]["executed_external_code"] is False
    assert ran["isolated_run"]["verified"] is True
    assert ran["isolated_run"]["observed_metric"] == pytest.approx(0.82)


def _run_to_reproduction(
    tmp_path: Path,
    pipeline_id: str,
    *,
    source_lineage: dict[str, str] | None = None,
    prior_pipeline_id: str | None = None,
    versions: dict[str, str] | None = None,
) -> dict[str, Any]:
    extracted = extract_method_stage(
        tmp_path,
        "proj-a",
        pipeline_id,
        paper_id="arxiv-2501-00001",
        paper_title="Deterministic Verification Method",
        claims=[{"id": "claim-main", "statement": "Improves held-out accuracy"}],
        evidence_refs=[{"id": "eq-1", "kind": "equation", "sha256": _DUMMY_SHA}],
        target_metric="accuracy",
        script_text=_base_script(),
        budget_limit=dict(_BUDGET),
        paper_baseline_metric=0.82,
        versions=versions
        or {
            "app_version": "1.0.0",
            "model_id": "base-model",
            "model_sha256": _MODEL_SHA,
            "dataset_version": "ds-v1",
            "evaluator_version": "eval-v1",
        },
        source_lineage=source_lineage,
        prior_pipeline_id=prior_pipeline_id,
    )
    approve_paper_pipeline(
        tmp_path,
        "proj-a",
        pipeline_id,
        expected_bundle_digest=extracted["bundle_digest"],
        actor_id="alice",
        actor_kind="human",
        budget_limit=dict(_BUDGET),
    )
    runner, _ = _mock_runner(metric=0.82)
    run_isolated_stage(tmp_path, "proj-a", pipeline_id, runner=runner)
    return record_reproduction_stage(
        tmp_path,
        "proj-a",
        pipeline_id,
        paper_baseline=0.82,
        candidate_metric=0.82,
        tolerance=0.01,
    )


def _signed_held_out_artifact(**overrides: Any) -> dict[str, Any]:
    from dataforge_workbench.research_map.schema_v2 import canonical_bytes

    body: dict[str, Any] = {
        "held_out_eval_id": "eval-2026-q1",
        "eval_digest": _EVAL_DIGEST,
        "baseline_score": 0.70,
        "candidate_score": 0.76,
        "improved_count": 20,
        "regressed_count": 2,
        "unchanged_count": 28,
        "cost_summary": {"runtime_seconds": 0.3, "cost_usd": 0.02},
        **overrides,
    }
    body["content_sha256"] = sha256(canonical_bytes(body)).hexdigest()
    return body


def test_direct_held_out_artifact_and_digest_guards(tmp_path: Path) -> None:
    _run_to_reproduction(tmp_path, "pipe-art-ok")
    dataset_sha = sha256(b"dataset-v1").hexdigest()
    artifact = _signed_held_out_artifact(dataset_digest=dataset_sha)

    benefit = record_project_benefit_stage(
        tmp_path,
        "proj-a",
        "pipe-art-ok",
        held_out_eval_id="eval-2026-q1",
        eval_digest=None,
        baseline_score=None,
        candidate_score=None,
        held_out_artifact=artifact,
    )
    b = benefit["benefit"]
    assert b["benefit_verdict"] == "improved"
    assert b["held_out_source"] == "direct_artifact"
    assert b["eval_digest"] == _EVAL_DIGEST
    assert b["baseline_score"] == pytest.approx(0.70)
    assert b["candidate_score"] == pytest.approx(0.76)
    assert b["improved_count"] == 20
    assert b["regressed_count"] == 2
    assert b["held_out_artifact_digest"] == artifact["content_sha256"]
    assert b["source_lineage"]["dataset_digest"] == dataset_sha
    assert any(
        ref["kind"] == "held_out_artifact" and ref["sha256"] == artifact["content_sha256"]
        for ref in b["verification_scope"]["evidence_refs"]
    )

    # Non-SHA256 eval_digest fails closed.
    _run_to_reproduction(tmp_path, "pipe-bad-digest")
    with pytest.raises(PaperPipelineError) as exc_hex:
        record_project_benefit_stage(
            tmp_path,
            "proj-a",
            "pipe-bad-digest",
            held_out_eval_id="eval-2026-q1",
            eval_digest="not-a-valid-sha256",
            baseline_score=0.70,
            candidate_score=0.76,
        )
    assert exc_hex.value.code == "invalid_input"

    # Mismatched eval_id in artifact fails closed.
    with pytest.raises(PaperPipelineError) as exc_id:
        record_project_benefit_stage(
            tmp_path,
            "proj-a",
            "pipe-bad-digest",
            held_out_eval_id="eval-other",
            eval_digest=_EVAL_DIGEST,
            baseline_score=None,
            candidate_score=None,
            held_out_artifact=artifact,
        )
    assert exc_id.value.code == "digest_mismatch"

    # Tampered artifact content_sha256 fails closed.
    tampered = dict(artifact)
    tampered["candidate_score"] = 0.99
    with pytest.raises(PaperPipelineError) as exc_tamper:
        record_project_benefit_stage(
            tmp_path,
            "proj-a",
            "pipe-bad-digest",
            held_out_eval_id="eval-2026-q1",
            eval_digest=_EVAL_DIGEST,
            baseline_score=None,
            candidate_score=None,
            held_out_artifact=tampered,
        )
    assert exc_tamper.value.code == "digest_mismatch"

    # Caller metric contradicting artifact fails closed.
    with pytest.raises(PaperPipelineError) as exc_metric:
        record_project_benefit_stage(
            tmp_path,
            "proj-a",
            "pipe-bad-digest",
            held_out_eval_id="eval-2026-q1",
            eval_digest=_EVAL_DIGEST,
            baseline_score=0.70,
            candidate_score=0.95,
            held_out_artifact=artifact,
        )
    assert exc_metric.value.code == "digest_mismatch"


def test_prior_run_lineage_cross_check(tmp_path: Path) -> None:
    ds_v1 = sha256(b"dataset-v1").hexdigest()
    ds_v2 = sha256(b"dataset-v2").hexdigest()
    src_v1 = sha256(b"source-v1").hexdigest()
    base_lineage = {
        "dataset_digest": ds_v1,
        "source_digest": src_v1,
        "base_checkpoint_id": "ckpt-base-1",
    }

    # Prior baseline run.
    _run_to_reproduction(tmp_path, "pipe-prior", source_lineage=base_lineage)
    record_project_benefit_stage(
        tmp_path,
        "proj-a",
        "pipe-prior",
        held_out_eval_id="eval-2026-q1",
        eval_digest=_EVAL_DIGEST,
        baseline_score=0.70,
        candidate_score=0.72,
    )

    # Matching lineage allows positive conclusion and non-draft handoff.
    _run_to_reproduction(
        tmp_path,
        "pipe-next-ok",
        source_lineage=base_lineage,
        prior_pipeline_id="pipe-prior",
    )
    ok_benefit = record_project_benefit_stage(
        tmp_path,
        "proj-a",
        "pipe-next-ok",
        held_out_eval_id="eval-2026-q1",
        eval_digest=_EVAL_DIGEST,
        baseline_score=None,
        candidate_score=None,
        held_out_artifact=_signed_held_out_artifact(**base_lineage),
    )
    assert ok_benefit["benefit"]["benefit_verdict"] == "improved"
    assert ok_benefit["benefit"]["lineage_check"]["status"] == "matched"
    assert ok_benefit["benefit"]["lineage_check"]["mismatches"] == []
    assert any(
        ref["kind"] == "prior_run_lineage_check"
        for ref in ok_benefit["benefit"]["verification_scope"]["evidence_refs"]
    )
    handoff = build_studio_handoff_for_pipeline(
        tmp_path,
        "proj-a",
        "pipe-next-ok",
        _studio_project(),
        "main",
        smoke_check_report={"all_passed": True, "elapsed_ms": 15},
    )
    assert handoff["evidence_verified"] is True

    # Diverged dataset_digest & base_checkpoint_id marks INCONCLUSIVE and blocks handoff.
    _run_to_reproduction(
        tmp_path,
        "pipe-next-diverged",
        source_lineage={
            "dataset_digest": ds_v2,
            "source_digest": src_v1,
            "base_checkpoint_id": "ckpt-other",
        },
        prior_pipeline_id="pipe-prior",
    )
    div_benefit = record_project_benefit_stage(
        tmp_path,
        "proj-a",
        "pipe-next-diverged",
        held_out_eval_id="eval-2026-q1",
        eval_digest=_EVAL_DIGEST,
        baseline_score=0.70,
        candidate_score=0.80,
    )
    assert div_benefit["benefit"]["benefit_verdict"] == "INCONCLUSIVE"
    assert div_benefit["benefit"]["verification_scope"]["verdict"] == "INCONCLUSIVE"
    assert div_benefit["benefit"]["reason_code"] == "prior_run_lineage_mismatch"
    assert div_benefit["benefit"]["lineage_check"]["status"] == "diverged"
    assert "dataset_digest:diverged" in div_benefit["benefit"]["lineage_check"]["mismatches"]
    assert "base_checkpoint_id:diverged" in div_benefit["benefit"]["lineage_check"]["mismatches"]
    with pytest.raises(PaperPipelineError) as exc_handoff:
        build_studio_handoff_for_pipeline(
            tmp_path,
            "proj-a",
            "pipe-next-diverged",
            _studio_project(),
            "main",
            smoke_check_report={"all_passed": True, "elapsed_ms": 15},
        )
    assert exc_handoff.value.code == "stage_violation"

    # Missing prior_pipeline_id fails closed.
    _run_to_reproduction(tmp_path, "pipe-missing-prior", prior_pipeline_id="pipe-does-not-exist")
    with pytest.raises(PaperPipelineError) as exc_missing:
        record_project_benefit_stage(
            tmp_path,
            "proj-a",
            "pipe-missing-prior",
            held_out_eval_id="eval-2026-q1",
            eval_digest=_EVAL_DIGEST,
            baseline_score=0.70,
            candidate_score=0.80,
        )
    assert exc_missing.value.code == "lineage_mismatch"

    # External prior_run_lineage with diverged eval_digest marks INCONCLUSIVE.
    _run_to_reproduction(tmp_path, "pipe-ext-prior", source_lineage=base_lineage)
    ext_benefit = record_project_benefit_stage(
        tmp_path,
        "proj-a",
        "pipe-ext-prior",
        held_out_eval_id="eval-2026-q1",
        eval_digest=_EVAL_DIGEST,
        baseline_score=0.70,
        candidate_score=0.80,
        prior_run_lineage={
            "run_id": "run-prev-99",
            "dataset_digest": ds_v1,
            "base_checkpoint_id": "ckpt-base-1",
            "eval_digest": sha256(b"different-held-out").hexdigest(),
        },
    )
    assert ext_benefit["benefit"]["benefit_verdict"] == "INCONCLUSIVE"
    assert ext_benefit["benefit"]["lineage_check"]["prior_run_id"] == "run-prev-99"
    assert "eval_digest:diverged" in ext_benefit["benefit"]["lineage_check"]["mismatches"]


def test_research_tool_catalog_exposes_held_out_and_lineage_inputs(tmp_path: Path) -> None:
    from dataforge_workbench.cli.research_tools import research_tool

    catalog = research_tool(tmp_path, "proj-a", {"operation": "catalog"})
    benefit_inputs = catalog["requires_review"]["paper-benefit"]
    assert benefit_inputs["held_out_artifact"] == "optional"
    assert benefit_inputs["source_lineage"] == "optional"
    assert benefit_inputs["prior_pipeline_id"] == "optional"
    assert benefit_inputs["prior_run_lineage"] == "optional"
