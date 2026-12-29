"""Tests for DF-117 retrieval evaluation gate and MoE routing balance math."""

from __future__ import annotations

import math

import pytest

from dataforge_workbench.impact.retrieval_gate import (
    EXTERNAL_SGLANG_STATUS_NOT_RUN,
    MTEB_BENCHMARK_STATUS_LOCAL_ONLY,
    ExpertRoutingProfile,
    MoeRoutingComparison,
    RetrievalGateReport,
    RetrievalGateVerdict,
    RetrievalQueryCase,
    RetrievalRunResult,
    compare_moe_routing,
    compute_expert_balance_metrics,
    compute_retrieval_metrics,
    dedup_ranked_docs,
    evaluate_retrieval_gate,
)


def _make_cases(n: int, *, split: str = "holdout", prefix: str = "q") -> list[RetrievalQueryCase]:
    return [
        RetrievalQueryCase(
            query_id=f"{prefix}{i}",
            group_id=f"grp-{prefix}-{i}",
            relevant_doc_ids={f"doc-{prefix}-{i}-a": 2.0, f"doc-{prefix}-{i}-b": 1.0},
            split=split,
        )
        for i in range(n)
    ]


def test_hand_verified_binary_and_graded_retrieval_metrics() -> None:
    cases = [
        RetrievalQueryCase(
            query_id="q1",
            group_id="g1",
            relevant_doc_ids={"d1": 1.0, "d2": 1.0},
            split="holdout",
        )
    ]
    run = RetrievalRunResult(
        run_id="r1",
        model_id="embed-v1",
        rankings={"q1": ("d3", "d1", "d4", "d2")},
        scores={"q1": (0.9, 0.8, 0.7, 0.6)},
    )
    metrics = compute_retrieval_metrics(cases, run, k_values=(1, 2, 5))

    assert metrics.recall_at_k[1] == pytest.approx(0.0)
    assert metrics.precision_at_k[1] == pytest.approx(0.0)
    assert metrics.recall_at_k[2] == pytest.approx(0.5)
    assert metrics.precision_at_k[2] == pytest.approx(0.5)
    assert metrics.recall_at_k[5] == pytest.approx(1.0)
    assert metrics.precision_at_k[5] == pytest.approx(0.4)
    assert metrics.mrr == pytest.approx(0.5)

    expected_dcg5 = (1.0 / math.log2(3)) + (1.0 / math.log2(5))
    expected_idcg5 = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert metrics.ndcg_at_k[5] == pytest.approx(expected_dcg5 / expected_idcg5)

    # Graded relevance (linear gain matches BEIR / pytrec_eval / MTEB convention)
    graded_case = [
        RetrievalQueryCase(
            query_id="qg",
            group_id="gg",
            relevant_doc_ids={"a": 3.0, "b": 1.0},
            split="holdout",
        )
    ]
    graded_run = RetrievalRunResult(run_id="rg", model_id="m", rankings={"qg": ("b", "a")})
    g_metrics = compute_retrieval_metrics(graded_case, graded_run, k_values=(2,))
    dcg_lin = (1.0 / math.log2(2)) + (3.0 / math.log2(3))
    idcg_lin = (3.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert g_metrics.ndcg_at_k[2] == pytest.approx(dcg_lin / idcg_lin)

    # Exponential gain option
    g_exp = compute_retrieval_metrics(graded_case, graded_run, k_values=(2,), dcg_gain="exponential")
    dcg_exp = ((2.0**1 - 1) / math.log2(2)) + ((2.0**3 - 1) / math.log2(3))
    idcg_exp = ((2.0**3 - 1) / math.log2(2)) + ((2.0**1 - 1) / math.log2(3))
    assert g_exp.ndcg_at_k[2] == pytest.approx(dcg_exp / idcg_exp)


def test_duplicate_ranked_docs_dedup_keeps_first_rank_and_empty_relevant_safe() -> None:
    deduped, dropped = dedup_ranked_docs(["d1", "d2", "d1", "d3", "d2"], scores=[0.9, 0.8, 0.7, 0.6, 0.5])
    assert deduped == ("d1", "d2", "d3")
    assert dropped == 2

    cases = [
        RetrievalQueryCase(query_id="q1", group_id="g1", relevant_doc_ids={"d2": 1.0}, split="holdout"),
        RetrievalQueryCase(query_id="q_empty", group_id="g2", relevant_doc_ids={}, split="holdout"),
    ]
    run = RetrievalRunResult(
        run_id="dup-run",
        model_id="m",
        rankings={
            "q1": ("d1", "d1", "d2", "d2"),
            "q_empty": ("d1", "d2"),
        },
    )
    metrics = compute_retrieval_metrics(cases, run, k_values=(1, 2, 5))
    # After deduping q1 -> ("d1", "d2"), d2 sits at rank 2 (NOT rank 3!)
    assert metrics.mrr == pytest.approx(0.5)
    assert metrics.recall_at_k[2] == pytest.approx(1.0)
    assert metrics.query_count == 2
    assert metrics.scored_query_count == 1
    assert metrics.empty_relevant_count == 1
    assert metrics.duplicate_rank_count == 2


def test_non_finite_scores_and_negative_relevance_rejected() -> None:
    for bad_score in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            RetrievalRunResult(
                run_id="r",
                model_id="m",
                rankings={"q1": ("d1",)},
                scores={"q1": (bad_score,)},
            )
        with pytest.raises(ValueError, match="finite"):
            dedup_ranked_docs(["d1"], scores=[bad_score])

    with pytest.raises(ValueError, match="non-negative"):
        RetrievalQueryCase(query_id="q1", group_id="g1", relevant_doc_ids={"d1": -1.0})

    with pytest.raises(TypeError, match="numeric"):
        RetrievalRunResult(run_id="r", model_id="m", rankings={"q1": ("d1",)}, scores={"q1": (True,)})  # type: ignore[arg-type]


def test_leak_guard_detects_dev_holdout_group_and_train_doc_overlap() -> None:
    cases = [
        RetrievalQueryCase(query_id="qd", group_id="shared-grp", relevant_doc_ids={"dd": 1.0}, split="dev"),
        RetrievalQueryCase(query_id="qh", group_id="shared-grp", relevant_doc_ids={"dh": 1.0}, split="holdout"),
    ]
    base = RetrievalRunResult(run_id="b", model_id="m1", rankings={"qd": ("dd",), "qh": ("dh",)})
    cand = RetrievalRunResult(run_id="c", model_id="m2", rankings={"qd": ("dd",), "qh": ("dh",)})

    report = evaluate_retrieval_gate(cases, base, cand, k_values=(1, 5), primary_metric="ndcg@5")
    assert report.verdict is RetrievalGateVerdict.LEAK_DETECTED
    assert report.baseline_metrics is None
    assert report.candidate_metrics is None
    assert report.comparison is None
    assert any("dev_holdout_group_overlap" in f for f in report.leak_findings)
    assert report.external_sglang_status == EXTERNAL_SGLANG_STATUS_NOT_RUN
    assert report.mteb_benchmark_status == MTEB_BENCHMARK_STATUS_LOCAL_ONLY

    # Train doc overlap with holdout relevant docs
    clean_cases = _make_cases(5, split="holdout")
    rankings = {c.query_id: (f"doc-q-{i}-a",) for i, c in enumerate(clean_cases)}
    base2 = RetrievalRunResult(run_id="b2", model_id="m1", rankings=rankings)
    cand2 = RetrievalRunResult(
        run_id="c2",
        model_id="m2",
        rankings=rankings,
        train_doc_ids=frozenset({"doc-q-2-a"}),
    )
    rep2 = evaluate_retrieval_gate(clean_cases, base2, cand2, k_values=(1, 5), primary_metric="recall@5")
    assert rep2.verdict is RetrievalGateVerdict.LEAK_DETECTED
    assert any("train_doc_holdout_overlap" in f for f in rep2.leak_findings)

    # Explicit run.dev_group_ids overlap with holdout group_id
    cand3 = RetrievalRunResult(
        run_id="c3",
        model_id="m2",
        rankings=rankings,
        dev_group_ids=frozenset({"grp-q-0"}),
    )
    rep3 = evaluate_retrieval_gate(clean_cases, base2, cand3, k_values=(1, 5), primary_metric="recall@5")
    assert rep3.verdict is RetrievalGateVerdict.LEAK_DETECTED
    assert any("run_dev_group_overlap" in f for f in rep3.leak_findings)


def test_missing_query_id_mismatch_raises() -> None:
    cases = _make_cases(3, split="holdout")
    base = RetrievalRunResult(
        run_id="b",
        model_id="m1",
        rankings={"q0": ("d",), "q1": ("d",), "q2": ("d",)},
    )
    cand_missing = RetrievalRunResult(
        run_id="c",
        model_id="m2",
        rankings={"q0": ("d",), "q1": ("d",)},
    )
    with pytest.raises(ValueError, match="mismatched query IDs"):
        evaluate_retrieval_gate(cases, base, cand_missing, k_values=(1, 5), primary_metric="ndcg@5")

    base_missing = RetrievalRunResult(run_id="b2", model_id="m1", rankings={"q0": ("d",), "q1": ("d",)})
    with pytest.raises(ValueError, match="missing required holdout query IDs"):
        evaluate_retrieval_gate(cases, base_missing, cand_missing, k_values=(1, 5), primary_metric="ndcg@5")


def test_gate_pass_fail_and_small_sample_inconclusive_plus_json_roundtrip() -> None:
    cases = _make_cases(25, split="holdout")
    good_rank = {c.query_id: (f"doc-q-{i}-a", f"doc-q-{i}-b", "noise") for i, c in enumerate(cases)}
    bad_rank = {c.query_id: ("noise1", "noise2", "noise3", f"doc-q-{i}-b") for i, c in enumerate(cases)}

    base_bad = RetrievalRunResult(run_id="base-bad", model_id="bge-small", rankings=bad_rank)
    cand_good = RetrievalRunResult(run_id="cand-good", model_id="bge-large", rankings=good_rank)

    # Clear improvement -> PASS
    pass_report = evaluate_retrieval_gate(cases, base_bad, cand_good, min_query_count=20, seed=42, n_resamples=500)
    assert pass_report.verdict is RetrievalGateVerdict.PASS
    assert pass_report.comparison is not None
    assert pass_report.comparison.wins == 25
    assert pass_report.comparison.losses == 0
    assert pass_report.comparison.mean_delta > 0.5
    assert pass_report.comparison.sign_test_p_value < 1e-6
    assert pass_report.comparison.bootstrap_ci_low is not None and pass_report.comparison.bootstrap_ci_low > 0.0
    assert pass_report.external_sglang_status == EXTERNAL_SGLANG_STATUS_NOT_RUN

    # JSON round-trip preserves exact verdict, digest, metrics, and comparison
    restored = RetrievalGateReport.from_json(pass_report.to_json())
    assert restored == pass_report
    assert restored.to_dict()["report_digest"] == pass_report.report_digest

    # Clear regression -> FAIL
    fail_report = evaluate_retrieval_gate(cases, cand_good, base_bad, min_query_count=20, seed=42, n_resamples=500)
    assert fail_report.verdict is RetrievalGateVerdict.FAIL
    assert fail_report.comparison is not None
    assert fail_report.comparison.losses == 25
    assert fail_report.comparison.mean_delta < -0.5
    assert fail_report.comparison.bootstrap_ci_high is not None and fail_report.comparison.bootstrap_ci_high < 0.0

    # Small sample -> INCONCLUSIVE even when every query improved
    small_cases = _make_cases(6, split="holdout")
    small_base = RetrievalRunResult(run_id="sb", model_id="m1", rankings={c.query_id: ("x",) for c in small_cases})
    small_cand = RetrievalRunResult(
        run_id="sc", model_id="m2", rankings={c.query_id: (f"doc-q-{i}-a",) for i, c in enumerate(small_cases)}
    )
    inc_report = evaluate_retrieval_gate(small_cases, small_base, small_cand, min_query_count=20)
    assert inc_report.verdict is RetrievalGateVerdict.INCONCLUSIVE
    assert any("insufficient_query_coverage" in r for r in inc_report.reasons)

    # Exact tie on sufficient sample -> INCONCLUSIVE
    tie_report = evaluate_retrieval_gate(cases, cand_good, cand_good, min_query_count=20)
    assert tie_report.verdict is RetrievalGateVerdict.INCONCLUSIVE
    assert tie_report.comparison is not None
    assert tie_report.comparison.ties == 25
    assert tie_report.comparison.sign_test_p_value == pytest.approx(1.0)


def test_moe_uniform_vs_collapsed_routing_and_comparison() -> None:
    uniform = ExpertRoutingProfile(layer_index=3, total_experts=8, top_k=2, token_counts=(100,) * 8, label="uniform")
    u_metrics = compute_expert_balance_metrics(uniform)
    assert u_metrics.normalized_entropy == pytest.approx(1.0)
    assert u_metrics.load_balance_cv == pytest.approx(0.0)
    assert u_metrics.dead_expert_ids == ()
    assert u_metrics.over_concentrated_expert_ids == ()
    assert u_metrics.active_experts_at_90_pct == 8

    collapsed = ExpertRoutingProfile(
        layer_index=3,
        total_experts=8,
        top_k=2,
        token_counts=(800, 0, 0, 0, 0, 0, 0, 0),
        label="collapsed",
    )
    c_metrics = compute_expert_balance_metrics(collapsed)
    assert c_metrics.normalized_entropy == pytest.approx(0.0)
    assert c_metrics.load_balance_cv == pytest.approx(math.sqrt(7.0))
    assert c_metrics.dead_expert_ids == (1, 2, 3, 4, 5, 6, 7)
    assert c_metrics.over_concentrated_expert_ids == (0,)
    assert c_metrics.active_experts_at_90_pct == 1
    assert c_metrics.active_coverage_ratio_at_90_pct == pytest.approx(1 / 8)

    cmp_fail = compare_moe_routing(uniform, collapsed)
    assert cmp_fail.fail_closed is True
    assert cmp_fail.delta_normalized_entropy == pytest.approx(-1.0)
    assert cmp_fail.delta_dead_experts == 7
    assert cmp_fail.delta_load_balance_cv == pytest.approx(math.sqrt(7.0))
    assert any("dead_experts_increased" in w for w in cmp_fail.warnings)
    assert any("entropy_below_threshold" in w for w in cmp_fail.warnings)
    assert any("entropy_collapsed_delta" in w for w in cmp_fail.warnings)
    assert cmp_fail.external_sglang_status == EXTERNAL_SGLANG_STATUS_NOT_RUN

    # Slight healthy rebalance passes cleanly
    healthy = ExpertRoutingProfile(
        layer_index=3,
        total_experts=8,
        top_k=2,
        token_counts=(110, 105, 95, 90, 100, 100, 100, 100),
    )
    cmp_ok = compare_moe_routing(uniform, healthy)
    assert cmp_ok.fail_closed is False
    assert cmp_ok.warnings == ()

    # Round-trip serialization
    restored = MoeRoutingComparison.from_dict(cmp_fail.to_dict())
    assert restored == cmp_fail


def test_moe_validation_rejects_negative_empty_zero_and_mismatch() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ExpertRoutingProfile(layer_index=0, total_experts=1, top_k=1, token_counts=())
    with pytest.raises(ValueError, match="non-negative integer"):
        ExpertRoutingProfile(layer_index=0, total_experts=2, top_k=1, token_counts=(10, -1))
    with pytest.raises(ValueError, match="positive"):
        ExpertRoutingProfile(layer_index=0, total_experts=2, top_k=1, token_counts=(0, 0))
    with pytest.raises(ValueError, match="non-negative integer"):
        ExpertRoutingProfile(layer_index=0, total_experts=2, top_k=1, token_counts=(1, True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        ExpertRoutingProfile(layer_index=0, total_experts=2, top_k=3, token_counts=(5, 5))

    p0 = ExpertRoutingProfile(layer_index=0, total_experts=4, top_k=2, token_counts=(10, 10, 10, 10))
    p1 = ExpertRoutingProfile(layer_index=1, total_experts=4, top_k=2, token_counts=(10, 10, 10, 10))
    with pytest.raises(ValueError, match="layer_index mismatch"):
        compare_moe_routing(p0, p1)
