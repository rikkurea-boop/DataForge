"""Targeted tests for DF-105: timing separation and operational-vs-quality guards."""

from __future__ import annotations

import json
import math

import pytest

from dataforge_workbench.benchmark import (
    BenchmarkSpec,
    export_benchmark_bundle,
    run_benchmark,
    to_impact_eval_rows,
)
from dataforge_workbench.impact import ImpactService


def test_timing_breakdown_separates_load_first_and_subsequent_without_guessing():
    latencies = iter([185.0, 117.0, 119.0])
    spec = BenchmarkSpec("plamo-demo", ["p1"], cold_runs=1, warm_runs=2)
    bundle = run_benchmark(
        spec,
        lambda _req: {"latency_ms": next(latencies), "content": "ok"},
    )

    tb = bundle["timing_breakdown"]
    assert tb["load_time_ms"] is None
    assert tb["load_time_status"] == "unmeasured"
    assert tb["first_request_ms"] == 185.0
    assert tb["first_request_status"] == "measured"
    assert tb["subsequent_request_ms"] == 118.0
    assert tb["subsequent_request_latencies_ms"] == [117.0, 119.0]
    assert tb["subsequent_request_count"] == 2
    assert tb["subsequent_completed_count"] == 2
    assert tb["phase_labels_are_order_only"] is True
    assert bundle["cold_summary"]["phase_semantics"] == "order_only"
    assert bundle["cold_summary"]["includes_model_load"] is False
    assert bundle["warm_summary"]["phase_semantics"] == "order_only"
    assert bundle["warm_summary"]["includes_model_load"] is False
    assert [r["request_order"] for r in bundle["all_runs"]] == [0, 1, 2]
    assert [r["request_stage"] for r in bundle["all_runs"]] == [
        "first_request",
        "subsequent_request",
        "subsequent_request",
    ]


def test_explicit_load_time_is_kept_separate_from_request_latencies():
    latencies = iter([185.0, 117.0, 119.0])
    spec = BenchmarkSpec("plamo-demo", ["p1"], cold_runs=3, warm_runs=0)
    bundle = run_benchmark(
        spec,
        lambda _req: {"latency_ms": next(latencies), "content": "ok"},
        load_time_ms=1420.5,
    )

    tb = bundle["timing_breakdown"]
    assert tb["load_time_ms"] == 1420.5
    assert tb["load_time_status"] == "measured"
    assert tb["first_request_ms"] == 185.0
    assert tb["subsequent_request_ms"] == 118.0
    assert bundle["cold_summary"]["includes_model_load"] is False


def test_missing_subsequent_and_failed_first_request_are_never_fabricated():
    single = run_benchmark(
        BenchmarkSpec("model", ["p1"], cold_runs=1, warm_runs=0),
        lambda _req: {"latency_ms": 95.0, "content": "ok"},
    )
    assert single["timing_breakdown"]["load_time_ms"] is None
    assert single["timing_breakdown"]["first_request_ms"] == 95.0
    assert single["timing_breakdown"]["subsequent_request_ms"] is None
    assert single["timing_breakdown"]["subsequent_request_latencies_ms"] == []

    responses = iter(
        [
            {"latency_ms": 999.0, "ok": False, "content": "err"},
            {"latency_ms": 110.0, "content": "ok-1"},
            {"latency_ms": 130.0, "content": "ok-2"},
        ]
    )
    failed_first = run_benchmark(
        BenchmarkSpec("model", ["p1"], cold_runs=1, warm_runs=2),
        lambda _req: next(responses),
    )
    tb = failed_first["timing_breakdown"]
    assert tb["first_request_ms"] is None
    assert tb["first_request_status"] == "failed"
    assert tb["subsequent_request_ms"] == 120.0
    assert tb["subsequent_completed_count"] == 2


@pytest.mark.parametrize("bad_value", [-1.0, math.nan, math.inf, True, "100"])
def test_invalid_load_time_ms_rejected(bad_value):
    with pytest.raises(ValueError, match="load_time_ms"):
        run_benchmark(
            BenchmarkSpec("model", ["p1"]),
            lambda _req: {"latency_ms": 10.0, "content": "ok"},
            load_time_ms=bad_value,
        )


def test_wrong_answer_counts_only_as_operational_completion_never_quality():
    spec = BenchmarkSpec(
        "model",
        ["What is 2+2?"],
        baseline_engine_label="llama.cpp",
    )
    bundle = run_benchmark(
        spec,
        lambda _req: {
            "latency_ms": 42.0,
            "content": "5",
            "ok": True,
            "correct": False,
            "quality_score": 0.0,
        },
    )
    assert bundle["all_runs"][0]["completed"] is True
    rows = to_impact_eval_rows(bundle)
    assert len(rows) == 1
    row = rows[0]
    assert row["metric_kind"] == "operational_completion"
    assert row["is_quality_score"] is False
    assert row["completion_passed"] is True
    assert row["completion_score"] == 1.0
    assert row["quality_passed"] is None
    assert row["quality_score"] is None
    assert row["metadata"]["metric_kind"] == "operational_completion"
    assert row["metadata"]["is_quality_score"] is False
    assert row["metadata"]["quality_evaluated"] is False
    assert row["metadata"]["score_semantics"] == "operational_completion_only"


@pytest.mark.parametrize("bad_purpose", ["quality", "accuracy", "release_gate"])
def test_export_rejects_quality_or_accuracy_purpose(tmp_path, bad_purpose):
    bundle = run_benchmark(
        BenchmarkSpec("model", ["p1"]),
        lambda _req: {"latency_ms": 10.0, "content": "ok"},
    )
    with pytest.raises(ValueError, match="operational completion"):
        to_impact_eval_rows(bundle, purpose=bad_purpose)

    bundle_out = tmp_path / "bundle.json"
    impact_out = tmp_path / "impact.jsonl"
    with pytest.raises(ValueError, match="operational completion"):
        export_benchmark_bundle(
            bundle, bundle_out, impact_out=impact_out, purpose=bad_purpose
        )
    assert not bundle_out.exists()
    assert not impact_out.exists()


def test_impact_ingest_labels_operational_rows_and_blocks_quality_metrics(tmp_path):
    bundle = run_benchmark(
        BenchmarkSpec("model", ["What is 2+2?"], baseline_engine_label="llama.cpp"),
        lambda _req: {"latency_ms": 50.0, "content": "5"},
    )
    impact_path = tmp_path / "bench_impact.jsonl"
    export_benchmark_bundle(bundle, impact_out=impact_path)

    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFmodel")

    with ImpactService(tmp_path / "workspace") as service:
        artifact = service.import_artifact(model)["artifact"]
        ingested = service.ingest_eval(artifact["artifact_id"], impact_path)
        assert ingested["sample_count"] == 1
        assert ingested["eval_run"]["metrics"]["metric_kind"] == "operational_completion"
        assert ingested["eval_run"]["metrics"]["is_quality_score"] is False
        assert ingested["eval_run"]["metrics"]["quality_evaluated"] is False

        for bad_metric in ("accuracy", "quality", "exact_match"):
            with pytest.raises(ValueError, match="(?i)operational completion"):
                service.ingest_eval(
                    artifact["artifact_id"], impact_path, metric_name=bad_metric
                )

        # Stripping top-level labels while keeping metadata.metric_kind is still rejected.
        stripped_row = json.loads(impact_path.read_text(encoding="utf-8"))
        stripped_row.pop("metric_kind", None)
        stripped_row.pop("is_quality_score", None)
        stripped_path = tmp_path / "stripped.jsonl"
        stripped_path.write_text(json.dumps(stripped_row) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="(?i)operational completion"):
            service.ingest_eval(
                artifact["artifact_id"], stripped_path, metric_name="accuracy"
            )

        # Mixing operational completion rows with quality rows is rejected.
        mixed_path = tmp_path / "mixed.jsonl"
        quality_row = {"sample_id": "q1", "passed": True, "score": 1.0}
        mixed_path.write_text(
            json.dumps(json.loads(impact_path.read_text(encoding="utf-8")))
            + "\n"
            + json.dumps(quality_row)
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="mix operational completion"):
            service.ingest_eval(artifact["artifact_id"], mixed_path)

        # Standard quality eval reports remain unaffected.
        quality_path = tmp_path / "quality.jsonl"
        quality_path.write_text(
            json.dumps({"sample_id": "q1", "accuracy": 0.75}) + "\n",
            encoding="utf-8",
        )
        ok_quality = service.ingest_eval(
            artifact["artifact_id"], quality_path, metric_name="accuracy"
        )
        assert ok_quality["sample_count"] == 1
        assert "metric_kind" not in ok_quality["eval_run"]["metrics"]
