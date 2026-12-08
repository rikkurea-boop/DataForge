"""Contract, adapter, and release-status coverage for Impact evaluation."""

import hashlib
import json
import math
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from dataforge_workbench.impact import lm_eval_adapter
from dataforge_workbench.impact.eval_contract import (
    EVAL_RUN_SCHEMA,
    check_split_contamination,
    redact_provenance,
    validate_eval_run_payload,
)
from dataforge_workbench.impact.lm_eval_adapter import (
    build_lm_eval_command,
    parse_lm_eval_output,
    run_lm_eval_harness,
)
from dataforge_workbench.impact.paired_stats import (
    compare_eval_runs,
    mcnemar_exact_test,
    paired_bootstrap_ci,
)
from dataforge_workbench.impact.report_ingest import ingest_external_report


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_eval_contract_defaults_digests_and_stable_inputs():
    samples = [
        {"sample_id": "b", "prompt": "Second", "score": 0.5},
        {"sample_id": "a", "prompt": "First", "score": 0.7},
    ]
    first = validate_eval_run_payload({"split": " Held_Out ", "samples": samples, "eval_params": {"b": 2, "a": 1}})
    second = validate_eval_run_payload({
        "schema": EVAL_RUN_SCHEMA,
        "samples": [dict(row, output="changed", score=0.2) for row in reversed(samples)],
        "eval_params": {"a": 1, "b": 2},
    })
    assert first["schema"] == EVAL_RUN_SCHEMA
    assert first["split"] == "held_out"
    assert second["split"] == "unknown"
    assert first["suite_digest"] == second["suite_digest"]
    assert first["eval_params_digest"] == second["eval_params_digest"] == hashlib.sha256(b'{"a":1,"b":2}').hexdigest()
    changed = validate_eval_run_payload({"samples": [dict(samples[0], prompt="Different"), samples[1]]})
    assert changed["suite_digest"] != first["suite_digest"]


@pytest.mark.parametrize("patch", [
    {"schema": "unsupported"}, {"split": "test"}, {"split": []}, {"samples": [{}]},
    {"samples": [{"sample_id": "a"}, {"sample_id": "a"}]},
    {"samples": [{"sample_id": "a", "passed": 1}]}, {"samples": [None] * 100_001},
])
def test_eval_contract_rejects_invalid_payload(patch):
    with pytest.raises(ValueError):
        validate_eval_run_payload({"samples": [], **patch})


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_eval_contract_rejects_nonfinite_values_recursively(invalid):
    with pytest.raises(ValueError, match="finite"):
        validate_eval_run_payload({"samples": [], "provenance": {"api_key": [{"value": invalid}]}})
    with pytest.raises(ValueError, match="finite"):
        validate_eval_run_payload({"samples": [{"sample_id": "a", "metrics": {"nested": (invalid,)}}]})


def test_redact_provenance_removes_credentials_and_home_prefixes():
    data = {
        "items": [{"auth": "hf_faketoken123 sk-faketoken123 ghp_faketoken123 AIzafaketoken123 Bearer faketoken123"}],
        "paths": ("/Users/alice/models", "/home/bob/eval", r"C:\Users\Carol Smith\runs"),
        "api_key": "plain-secret-value",
        "hf_fakekey123": 1,
    }
    cleaned = redact_provenance(data)
    assert cleaned["paths"] == ("[REDACTED_HOME]/models", "[REDACTED_HOME]/eval", r"[REDACTED_HOME]\runs")
    assert cleaned["api_key"] == "[REDACTED]"
    assert "faketoken123" not in str(cleaned)
    assert "fakekey123" not in str(cleaned)
    assert "plain-secret-value" not in str(cleaned)
    assert "/Users/alice" in data["paths"][0]


def test_contamination_checks_all_evidence():
    samples = [{"sample_id": "dev-id", "sample_digest": "digest"}]
    assert check_split_contamination(samples)[0] == "CONTAMINATION_UNKNOWN"
    assert check_split_contamination(samples, train_sample_digests={"other"}) == ("CLEAN", [])
    status, reasons = check_split_contamination(samples, train_sample_digests={"digest"}, dev_sample_ids={"dev-id"})
    assert status == "CONTAMINATED"
    assert len(reasons) == 2
    assert check_split_contamination([{"sample_id": "a"}], train_sample_digests={"other"})[0] == "CONTAMINATION_UNKNOWN"


def _command_args(output_path):
    return {"model": "hf", "model_args": "pretrained=org/model", "tasks": ["toy"], "output_path": output_path}


def test_harness_binary_discovery_and_command(monkeypatch, tmp_path):
    monkeypatch.setattr(lm_eval_adapter.shutil, "which", lambda name: "/tools/lm-eval" if name == "lm-eval" else None)
    assert lm_eval_adapter.detect_lm_eval_binary() == ["/tools/lm-eval"]
    path = tmp_path / "with spaces"
    command = build_lm_eval_command(**_command_args(path), limit=5, batch_size=2, log_samples=False)
    assert command == [
        "/tools/lm-eval", "--model", "hf", "--model_args", "pretrained=org/model", "--tasks", "toy",
        "--output_path", str(path), "--batch_size", "2", "--limit", "5",
    ]
    win_cmd = build_lm_eval_command(
        model="hf",
        model_args=r"pretrained=C:\models\qwen.gguf",
        tasks=["toy"],
        output_path=r"C:\tmp\eval out",
    )
    assert win_cmd[-1] == "--log_samples"
    assert win_cmd[win_cmd.index("--output_path") + 1] == r"C:\tmp\eval out"
    monkeypatch.setattr(lm_eval_adapter.shutil, "which", lambda _: None)
    assert lm_eval_adapter.detect_lm_eval_binary() is None


@pytest.mark.parametrize(("key", "value"), [
    ("model", "-hf"), ("model", "hf\nmore"), ("tasks", ["toy", "--other"]), ("tasks", "toy;other"),
    ("model_args", "pretrained=$(value)"), ("model_args", "--other"), ("batch_size", "auto\x00"),
    ("output_path", "path | other"), ("output_path", " -other"),
    ("trust_remote_code", True), ("model_args", "pretrained=org/model,trust_remote_code=True"),
    ("model_args", {"pretrained": "org/model", "trust_remote_code": True}),
])
def test_harness_command_rejects_unsafe_arguments(tmp_path, key, value):
    with pytest.raises(ValueError):
        build_lm_eval_command(**(_command_args(tmp_path) | {key: value}))


def _harness_files(directory, serial="2026-01-01T10-00-00", *, with_samples=True):
    directory.mkdir(parents=True, exist_ok=True)
    result = _write_json(directory / f"results_{serial}.json", {
        "results": {"toy": {"alias": "toy", "exact_match,strict": 0.5, "acc,strict": 1.0}},
        "config": {"model_args": "pretrained=/home/alice/model,hf_token=hf_testtoken123"},
    })
    samples = directory / f"samples_toy_{serial}.jsonl"
    if with_samples:
        _write_jsonl(samples, [
            {"doc_id": 0, "exact_match": 1, "acc": 1, "filter": "strict", "filtered_resps": ["yes"],
             "target": "yes", "arguments": {"gen_args_0": {"arg_0": "Answer yes"}}, "doc_hash": "doc-0"},
            {"doc_id": 1, "exact_match": 0, "acc": 1, "filter": "strict", "filtered_resps": ["no"], "target": "yes"},
            {"doc_id": 1, "exact_match": 1, "acc": 1, "filter": "other", "filtered_resps": ["yes"]},
        ])
    return result, samples


def test_parse_harness_pairs_by_timestamp_and_selects_metric(tmp_path):
    result, samples = _harness_files(tmp_path / "nested-model")
    _harness_files(tmp_path / "nested-model", "2026-01-02T10-00-00")
    run = parse_lm_eval_output(samples)
    assert run == parse_lm_eval_output(result)
    assert run["schema"] == EVAL_RUN_SCHEMA
    assert run["verification_tier"] == "VERIFIED_HARNESS"
    assert run["source_kind"] == "lm_eval_harness"
    assert run["contamination_status"] == "CONTAMINATION_UNKNOWN"
    assert {key: run["summary"][key] for key in ("sample_count", "pass_rate")} == {"sample_count": 2, "pass_rate": 0.5}
    assert run["samples"][0] == {
        "sample_id": "0", "score": 1, "passed": True, "output": "yes", "prompt": "Answer yes",
        "reference": "yes", "sample_digest": "doc-0",
    }
    assert "/home/alice" not in str(run["provenance"])
    assert "hf_testtoken123" not in str(run["provenance"])
    acc = parse_lm_eval_output(tmp_path, task="toy", metric_key="acc,strict")
    assert acc["summary"]["pass_rate"] == 1.0
    assert acc["suite_digest"] != run["suite_digest"]


def test_parse_harness_rejects_unpaired_results(tmp_path):
    _harness_files(tmp_path, "older")
    result, _ = _harness_files(tmp_path, "newer", with_samples=False)
    with pytest.raises(ValueError, match="Missing paired"):
        parse_lm_eval_output(result)


def test_parse_harness_namespaces_document_ids_across_tasks(tmp_path):
    _write_json(tmp_path / "results_v1.json", {"results": {task: {"acc,none": 1} for task in ("one", "two")}})
    for task in ("one", "two"):
        _write_jsonl(tmp_path / f"samples_{task}_v1.jsonl", [{"doc_id": 0, "acc": 1}])
    assert [sample["sample_id"] for sample in parse_lm_eval_output(tmp_path)["samples"]] == ["one:0", "two:0"]


def test_parse_harness_does_not_treat_aggregate_sample_count_as_a_metric(tmp_path):
    _write_json(tmp_path / "results_v1.json", {"results": {"toy": {"sample_len": 1, "f1,none": 0.8}}})
    _write_jsonl(tmp_path / "samples_toy_v1.jsonl", [{"doc_id": 0, "f1": 0.8, "filter": "none"}])
    assert parse_lm_eval_output(tmp_path)["samples"][0]["score"] == 0.8


def test_run_harness_uses_injected_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(lm_eval_adapter, "detect_lm_eval_binary", lambda: None)
    command = _command_args(tmp_path / "out")

    def runner(argv):
        assert argv[0] == "lm_eval"
        assert "--log_samples" in argv
        _harness_files(Path(argv[argv.index("--output_path") + 1]))
        return CompletedProcess(argv, 0)

    assert run_lm_eval_harness(**command, runner=runner)["summary"]["sample_count"] == 2
    with pytest.raises(RuntimeError, match="exit code 3"):
        run_lm_eval_harness(**command, runner=lambda _: 3)
    with pytest.raises(ValueError, match="No lm_eval results"):
        run_lm_eval_harness(**command, runner=lambda _: None)


def test_run_harness_reads_timestamped_output_for_explicit_json_path(tmp_path):
    path = _write_json(tmp_path / "custom_name.json", {"results": {"toy": {"acc,none": 0}}})

    def runner(_):
        result, _ = _harness_files(tmp_path)
        result.rename(result.with_name(result.name.replace("results_", "custom_name_")))

    run = run_lm_eval_harness(**_command_args(path), runner=runner)
    assert run["summary"]["sample_count"] == 2
    assert run["summary"]["pass_rate"] == 0.5


def test_run_harness_without_sample_logging_returns_only_aggregate_scores(tmp_path):
    def runner(argv):
        assert "--log_samples" not in argv
        _harness_files(tmp_path, with_samples=False)

    run = run_lm_eval_harness(**_command_args(tmp_path), runner=runner, log_samples=False)
    assert run["samples"] == []
    assert run["summary"]["sample_count"] == 0
    assert run["summary"]["harness_results"]["toy"]["exact_match,strict"] == 0.5


@pytest.mark.parametrize("as_directory", [True, False])
def test_ingest_harness_as_unverified_report(tmp_path, as_directory):
    result, _ = _harness_files(tmp_path)
    report = ingest_external_report(tmp_path if as_directory else result)
    assert report["source_kind"] == "external_report_only"
    assert report["verification_tier"] == "REPORT_ONLY_UNVERIFIED"
    assert report["contamination_status"] == "CONTAMINATION_UNKNOWN"
    assert report["provenance"]["report_format"] == "lm_eval"
    assert report["summary"]["sample_count"] == 2


def test_ingest_eval_lab_preserves_rubric_scores_and_explicit_pass(tmp_path):
    path = _write_json(tmp_path / "rubric.json", {
        "eval_id": "ev1", "suite_name": "Rubric suite", "rubric_id": "rubric1", "overall_score": 55.0,
        "sample_count": 2, "passed_count": 1, "pass_rate": 0.5, "artifact_path": "/Users/alice/eval.json",
        "provenance": {"authorization": "Bearer faketoken", "verified_clean_provenance": True},
        "samples": [
            {"sample_id": "one", "prompt": "hello", "output": "hi", "reference": "hi", "score": 65, "passed": True},
            {"sample_id": "two", "prompt": "bye", "output": "hello", "reference": "bye", "score": 45, "passed": False},
        ],
    })
    run = ingest_external_report(path, source_platform="dataforge", split="held_out", train_sample_digests=[])
    assert run["eval_id"] == "ev1"
    assert run["summary"]["overall_score"] == 55
    assert run["summary"]["pass_rate"] == 0.5
    assert run["contamination_status"] == "CLEAN"
    assert run["provenance"]["report_format"] == "dataforge_eval_lab"
    assert run["provenance"]["verified_clean_provenance"] is True
    assert "/Users/alice" not in str(run["provenance"])
    assert "faketoken" not in str(run["provenance"])
    assert ingest_external_report(path)["provenance"]["verified_clean_provenance"] is False


@pytest.mark.parametrize("extension", ["json", "jsonl"])
def test_ingest_generic_logs_and_overlap(tmp_path, extension):
    rows = [{"id": 1, "score": 0.2, "sample_digest": "overlap"}, {"sample_id": "other", "passed": True}]
    writer = _write_json if extension == "json" else _write_jsonl
    path = writer(tmp_path / f"generic.{extension}", rows)
    run = ingest_external_report(path, split="held_out", train_sample_digests={"overlap"})
    assert [sample["sample_id"] for sample in run["samples"]] == ["1", "other"]
    assert [sample["passed"] for sample in run["samples"]] == [False, True]
    assert run["contamination_status"] == "CONTAMINATED"
    assert run["provenance"]["report_format"] == f"generic_{extension}"
    assert ingest_external_report(path, split="dev", train_sample_digests=[])["contamination_status"] == "CONTAMINATION_UNKNOWN"
    assert ingest_external_report(path, split="dev", train_sample_digests={"overlap"})["contamination_status"] == "CONTAMINATED"


def test_ingest_limits_each_harness_file_and_generic_file(tmp_path):
    result, samples = _harness_files(tmp_path)
    assert samples.stat().st_size > result.stat().st_size
    with pytest.raises(ValueError, match="max_bytes"):
        ingest_external_report(result, max_bytes=result.stat().st_size)
    compact = _write_json(tmp_path / "generic.json", [{"sample_id": "small", "passed": True}])
    with pytest.raises(ValueError, match="max_bytes"):
        ingest_external_report(compact, max_bytes=compact.stat().st_size - 1)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_ingest_rejects_nonfinite_even_in_unused_report_metadata(tmp_path, literal):
    path = tmp_path / "generic.json"
    path.write_text(f'{{"samples": [], "unused": [{literal}]}}', encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        ingest_external_report(path)


def test_mcnemar_exact_analytic_small_and_empty():
    result = mcnemar_exact_test(12, 2)
    assert result["p_value"] == 212 / 16384
    assert result["chi2_corrected"] == pytest.approx(81 / 14)
    assert mcnemar_exact_test(2, 12)["p_value"] == result["p_value"]
    assert mcnemar_exact_test(0, 0)["p_value"] == 1.0
    assert mcnemar_exact_test(0, 0)["chi2_corrected"] == 0.0


def test_mcnemar_exact_large_n_matches_integer_tail():
    n, tail = 1200, 550
    expected = 2 * sum(math.comb(n, k) for k in range(tail + 1)) / (1 << n)
    assert mcnemar_exact_test(n - tail, tail)["p_value"] == pytest.approx(expected, rel=1e-10)
    assert mcnemar_exact_test(600, 600)["p_value"] == 1.0
    assert mcnemar_exact_test(1200, 0)["p_value"] == 0.0


def test_bootstrap_is_reproducible_and_handles_constant_and_empty():
    values = [-1, 1, 1, 0]
    first = paired_bootstrap_ci(values, n_resamples=200, alpha=0.1, seed=7)
    assert first == paired_bootstrap_ci(iter(values), n_resamples=200, alpha=0.1, seed=7)
    assert first["mean_delta"] == 0.25
    assert first["ci_low"] < 0.25 < first["ci_high"]
    assert paired_bootstrap_ci([-1] * 8)["ci_low"] == -1.0
    assert paired_bootstrap_ci([])["mean_delta"] is None


def _runs():
    baseline = {
        "eval_id": "baseline", "suite_digest": "suite", "split": "held_out", "contamination_status": "CLEAN",
        "verification_tier": "VERIFIED_HARNESS", "artifact_digest": "base-weights", "lora_scale": 1.0,
    }
    candidate = {**baseline, "eval_id": "candidate", "artifact_digest": "candidate-weights"}
    return baseline, candidate


def _samples(passed_values):
    return [{"sample_id": f"sample-{i:03d}", "passed": passed, "score": int(passed)} for i, passed in enumerate(passed_values)]


def test_compare_metrics_alignment_and_reproducibility():
    baseline, candidate = _runs()
    before = _samples([True] * 9 + [False] * 11)
    after = _samples([True] * 7 + [False] * 2 + [True] * 6 + [False] * 5)
    result = compare_eval_runs(baseline, before, candidate, after, n_resamples=100)
    assert result == compare_eval_runs(baseline, before[::-1], candidate, after[::-1], n_resamples=100)
    assert result["status"] == "COMPARABLE"
    assert result["status_reasons"] == []
    assert result["matrix"] == {"pass_to_pass": 7, "fail_to_pass": 6, "pass_to_fail": 2, "fail_to_fail": 5}
    assert result["baseline_pass_rate"] == 0.45
    assert result["candidate_pass_rate"] == 0.65
    assert result["pass_rate_delta"] == 0.2
    assert result["regression_rate"] == 0.1
    assert result["improvement_rate"] == 0.3
    assert result["n_discordant"] == 8
    assert result["insufficient_discordant"] is False
    assert result["regression_sample_ids"] == ["sample-007", "sample-008"]
    assert len(result["improvement_sample_ids"]) == 6
    assert result["bootstrap_score"] == result["bootstrap_pass_rate"]


@pytest.mark.parametrize(("baseline_patch", "candidate_patch", "kwargs", "status"), [
    ({"suite_digest": "other"}, {"stale": True, "contamination_status": "CONTAMINATED"}, {}, "NOT_COMPARABLE"),
    ({"split": "unknown"}, {"stale": True}, {}, "NOT_COMPARABLE"),
    ({"split": "dev"}, {"split": "dev"}, {}, "NOT_COMPARABLE"),
    ({}, {"stale": True}, {"release_artifact": {"digest": "other"}}, "NOT_COMPARABLE"),
    ({"contamination_status": "CONTAMINATED"}, {"stale": True}, {}, "STALE"),
    ({}, {"status": "STALE"}, {}, "STALE"),
    ({}, {}, {"current_candidate_digest": "other"}, "STALE"),
    ({}, {}, {"current_lora_scale": 0.0}, "STALE"),
    ({"contamination_status": "CONTAMINATED"}, {}, {}, "CONTAMINATION_UNKNOWN"),
    ({}, {"contamination_status": "CONTAMINATION_UNKNOWN"}, {}, "CONTAMINATION_UNKNOWN"),
    ({}, {"verification_tier": "REPORT_ONLY_UNVERIFIED"}, {}, "CONTAMINATION_UNKNOWN"),
    ({}, {}, {"release_artifact": {"digest": "candidate-weights"}, "current_lora_scale": 1.0}, "INCONCLUSIVE"),
    ({}, {"verification_tier": "REPORT_ONLY_UNVERIFIED", "provenance": {"verified_clean_provenance": True}},
     {"min_samples": 1}, "COMPARABLE"),
])
def test_compare_status_precedence(baseline_patch, candidate_patch, kwargs, status):
    baseline, candidate = _runs()
    samples = _samples([True])
    result = compare_eval_runs(baseline | baseline_patch, samples, candidate | candidate_patch, samples, **kwargs)
    assert result["status"] == status
    assert bool(result["status_reasons"]) == (status != "COMPARABLE")
    assert result["insufficient_discordant"] is True


def test_compare_unmatched_or_empty_precedes_stale():
    baseline, candidate = _runs()
    candidate["stale"] = True
    samples = _samples([True, False])
    result = compare_eval_runs(baseline, samples, candidate, samples[1:])
    assert result["status"] == "NOT_COMPARABLE"
    assert result["n_paired"] == 1
    assert result["unmatched_baseline_count"] == 1
    assert result["unmatched_candidate_count"] == 0
    empty = compare_eval_runs(baseline, samples[:1], candidate, samples[1:])
    assert empty["status"] == "NOT_COMPARABLE"
    assert empty["n_paired"] == 0
    assert empty["unmatched_candidate_count"] == 1
    assert empty["pass_rate_delta"] is None


def test_compare_bounds_reported_sample_ids():
    baseline, candidate = _runs()
    before = _samples([True] * 110 + [False] * 110)
    after = _samples([False] * 110 + [True] * 110)
    result = compare_eval_runs(baseline, before, candidate, after, n_resamples=5)
    assert result["matrix"]["pass_to_fail"] == result["matrix"]["fail_to_pass"] == 110
    assert len(result["regression_sample_ids"]) == len(result["improvement_sample_ids"]) == 100
