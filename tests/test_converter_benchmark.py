"""Tier-1 unit tests for DataForge Model Format Converter drift & MoE collapse oracle."""

from __future__ import annotations

import math

import pytest

from dataforge_workbench.converter.benchmark import (
    BenchmarkSummary,
    DriftReport,
    compute_kl_divergence,
    compute_moe_router_entropy,
    compute_top1_agreement,
    evaluate_conversion_drift,
)


class _DummyArray:
    """Minimal duck-typed array/tensor helper without requiring numpy or torch."""

    def __init__(self, data: object) -> None:
        self._data = data

    def detach(self) -> _DummyArray:
        return self

    def cpu(self) -> _DummyArray:
        return self

    def tolist(self) -> object:
        return self._data


class TestLogitDriftMetrics:
    def test_identical_logits_pass_zero_kl_full_agreement(self) -> None:
        logits = [
            [2.5, 1.0, -0.5, 0.0],
            [-1.2, 3.4, 0.2, 0.1],
            [0.0, 0.0, 4.0, -2.0],
        ]
        kl = compute_kl_divergence(logits, logits)
        agreement = compute_top1_agreement(logits, logits)
        report = evaluate_conversion_drift(logits, logits)

        assert kl == pytest.approx(0.0, abs=1e-12)
        assert agreement == pytest.approx(1.0)
        assert isinstance(report, DriftReport)
        assert report.status == "PASS"
        assert report.kl_divergence == pytest.approx(0.0, abs=1e-12)
        assert report.top1_agreement == pytest.approx(1.0)
        assert report.num_tokens == 3

    def test_identical_1d_and_large_magnitude_logits_stable(self) -> None:
        logits = [10000.0, 10002.0, 9998.0]
        assert compute_kl_divergence(logits, logits) == pytest.approx(0.0, abs=1e-12)
        assert compute_top1_agreement(logits, logits) == pytest.approx(1.0)
        assert evaluate_conversion_drift(logits, logits).status == "PASS"

    def test_severely_drifted_logits_fail(self) -> None:
        ref_logits = [
            [8.0, -4.0, -4.0, -4.0],
            [-4.0, 8.0, -4.0, -4.0],
            [-4.0, -4.0, 8.0, -4.0],
        ]
        cand_logits = [
            [-4.0, -4.0, -4.0, 8.0],
            [-4.0, -4.0, 8.0, -4.0],
            [8.0, -4.0, -4.0, -4.0],
        ]
        kl = compute_kl_divergence(ref_logits, cand_logits)
        agreement = compute_top1_agreement(ref_logits, cand_logits)
        report = evaluate_conversion_drift(ref_logits, cand_logits)

        assert kl > 1.0
        assert agreement == pytest.approx(0.0)
        assert report.status == "FAIL"

    def test_extreme_finite_logits_do_not_mask_kl_to_zero(self) -> None:
        identical_extreme = [[1e308, -1e308]]
        assert compute_kl_divergence(identical_extreme, identical_extreme) == pytest.approx(0.0, abs=1e-12)

        opposite_extreme = [[-1e308, 1e308]]
        kl = compute_kl_divergence(identical_extreme, opposite_extreme)
        assert not math.isnan(kl)
        assert kl > 1.0
        assert evaluate_conversion_drift(identical_extreme, opposite_extreme).status == "FAIL"

    def test_warn_band_triggers_warn_status(self) -> None:
        # Construct distributions where top-1 agrees (agreement=1.0) and KL falls in
        # the warn zone (0.7 * max_kl < KL <= max_kl).
        ref_logits = [[2.0, 0.0, 0.0]]
        cand_logits = [[0.9, 0.0, 0.0]]
        kl = compute_kl_divergence(ref_logits, cand_logits)
        assert 0.105 < kl <= 0.15

        report = evaluate_conversion_drift(ref_logits, cand_logits, max_kl=0.15, min_agreement=0.85)
        assert report.status == "WARN"
        assert report.top1_agreement == pytest.approx(1.0)

    def test_evaluate_drift_rejects_invalid_thresholds(self) -> None:
        logits = [[1.0, 0.0]]
        with pytest.raises(ValueError):
            evaluate_conversion_drift(logits, logits, max_kl=0.0)
        with pytest.raises(ValueError):
            evaluate_conversion_drift(logits, logits, min_agreement=1.5)

    def test_duck_typed_tensor_input_supported(self) -> None:
        ref = _DummyArray([[1.0, 3.0, 0.0], [2.0, 0.0, 1.0]])
        cand = _DummyArray([[1.0, 3.0, 0.0], [2.0, 0.0, 1.0]])
        report = evaluate_conversion_drift(ref, cand)
        assert report.status == "PASS"
        assert report.num_tokens == 2

    @pytest.mark.parametrize(
        ("ref_logits", "cand_logits"),
        [
            ([], []),
            ([[]], [[]]),
            ([1.0, 2.0], [1.0, 2.0, 3.0]),
            ([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            ([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            ([1.0, 2.0], [[1.0, 2.0]]),
            ([[1.0, 2.0], [3.0]], [[1.0, 2.0], [3.0, 4.0]]),
            ([1.0, float("nan")], [1.0, 2.0]),
            ([1.0, float("inf")], [1.0, 2.0]),
        ],
    )
    def test_invalid_or_mismatched_shapes_raise_value_error(
        self, ref_logits: object, cand_logits: object
    ) -> None:
        with pytest.raises(ValueError):
            compute_kl_divergence(ref_logits, cand_logits)
        with pytest.raises(ValueError):
            compute_top1_agreement(ref_logits, cand_logits)
        with pytest.raises(ValueError):
            evaluate_conversion_drift(ref_logits, cand_logits)

    @pytest.mark.parametrize(
        ("ref_logits", "cand_logits"),
        [
            ([True, False], [1.0, 0.0]),
            ("abc", "abc"),
        ],
    )
    def test_non_numeric_inputs_raise_type_error(
        self, ref_logits: object, cand_logits: object
    ) -> None:
        with pytest.raises(TypeError):
            compute_kl_divergence(ref_logits, cand_logits)
        with pytest.raises(TypeError):
            compute_top1_agreement(ref_logits, cand_logits)
        with pytest.raises(TypeError):
            evaluate_conversion_drift(ref_logits, cand_logits)


class TestMoeRouterEntropy:
    def test_healthy_balanced_moe_router(self) -> None:
        router_probs = [
            [0.70, 0.10, 0.10, 0.10],
            [0.10, 0.70, 0.10, 0.10],
            [0.10, 0.10, 0.70, 0.10],
            [0.10, 0.10, 0.10, 0.70],
        ]
        result = compute_moe_router_entropy(router_probs)

        assert result["collapse_detected"] is False
        assert result["collapsed_experts"] == []
        assert result["expert_utilization"] == pytest.approx([0.25, 0.25, 0.25, 0.25])
        assert result["normalized_entropy"] > 0.35
        assert result["mean_entropy"] == pytest.approx(
            -(0.7 * math.log(0.7) + 3 * 0.1 * math.log(0.1))
        )

    def test_uniform_moe_router_not_flagged_as_collapsed(self) -> None:
        router_probs = [[0.25, 0.25, 0.25, 0.25]] * 4
        result = compute_moe_router_entropy(router_probs)

        assert result["collapse_detected"] is False
        assert result["collapsed_experts"] == []
        assert result["normalized_entropy"] == pytest.approx(1.0)
        assert result["expert_utilization"] == pytest.approx([0.25, 0.25, 0.25, 0.25])

    def test_collapsed_moe_router_detected(self) -> None:
        router_probs = [
            [0.97, 0.01, 0.01, 0.01],
            [0.94, 0.02, 0.02, 0.02],
            [0.98, 0.01, 0.01, 0.00],
            [0.95, 0.02, 0.02, 0.01],
        ]
        result = compute_moe_router_entropy(router_probs)

        assert result["collapse_detected"] is True
        assert result["expert_utilization"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
        assert result["collapsed_experts"] == [1, 2, 3]
        assert result["normalized_entropy"] < 0.35

    def test_majority_route_collapse_with_moderate_entropy(self) -> None:
        # 3 of 4 tokens route to expert 0 (>50%), even though individual distributions
        # are fairly spread out (normalized entropy > 0.35).
        router_probs = [
            [0.34, 0.22, 0.22, 0.22],
            [0.34, 0.22, 0.22, 0.22],
            [0.34, 0.22, 0.22, 0.22],
            [0.10, 0.70, 0.10, 0.10],
        ]
        result = compute_moe_router_entropy(router_probs)

        assert result["normalized_entropy"] > 0.35
        assert result["expert_utilization"][0] == pytest.approx(0.75)
        assert result["collapse_detected"] is True

    def test_dead_experts_50_50_0_0_detected_as_collapsed(self) -> None:
        router_probs = [
            [0.85, 0.05, 0.05, 0.05],
            [0.05, 0.85, 0.05, 0.05],
        ]
        result = compute_moe_router_entropy(router_probs)

        assert result["expert_utilization"] == pytest.approx([0.5, 0.5, 0.0, 0.0])
        assert result["collapsed_experts"] == [2, 3]
        assert result["collapse_detected"] is True

    def test_two_expert_51_49_not_flagged_but_80_20_flagged(self) -> None:
        balanced_two = [[0.7, 0.3]] * 51 + [[0.3, 0.7]] * 49
        ok_res = compute_moe_router_entropy(balanced_two)
        assert ok_res["expert_utilization"] == pytest.approx([0.51, 0.49])
        assert ok_res["collapsed_experts"] == []
        assert ok_res["collapse_detected"] is False

        skewed_two = [[0.7, 0.3]] * 80 + [[0.3, 0.7]] * 20
        bad_res = compute_moe_router_entropy(skewed_two)
        assert bad_res["expert_utilization"] == pytest.approx([0.80, 0.20])
        assert bad_res["collapse_detected"] is True

    @pytest.mark.parametrize(
        "bad_probs",
        [
            [],
            [[-0.1, 1.1]],
            [[0.0, 0.0, 0.0]],
            [[0.5, 0.5], [1.0]],
        ],
    )
    def test_invalid_router_probs_raise_value_error(self, bad_probs: object) -> None:
        with pytest.raises(ValueError):
            compute_moe_router_entropy(bad_probs)


class TestBenchmarkSummary:
    def test_benchmark_summary_serialization(self) -> None:
        drift = evaluate_conversion_drift([[2.0, 0.0]], [[2.0, 0.0]])
        summary = BenchmarkSummary(
            tokens_per_sec=142.5,
            peak_memory_bytes=4 * 1024**3,
            size_ratio=0.31,
            drift=drift,
            notes=["Q4_K_M quantization verified"],
        )
        payload = summary.to_dict()
        assert payload["tokens_per_sec"] == 142.5
        assert payload["peak_memory_bytes"] == 4 * 1024**3
        assert payload["size_ratio"] == 0.31
        assert payload["drift"]["status"] == "PASS"
        assert payload["notes"] == ["Q4_K_M quantization verified"]
