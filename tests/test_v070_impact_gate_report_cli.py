import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from dataforge_workbench.cli import main
from dataforge_workbench.cli.parser import _build_parser
from dataforge_workbench.impact import (
    ImpactArtifact,
    ImpactComparison,
    ImpactError,
    ImpactEvalRun,
    ImpactGatePolicy,
    ImpactService,
    evaluate_impact_gate,
    export_impact_report,
)


def _metrics(**changes):
    return {
        "status": "COMPARABLE", "n_paired": 24, "regression_rate": 0.0,
        "matrix": {"pass_to_pass": 17, "fail_to_pass": 6, "pass_to_fail": 0, "fail_to_fail": 1},
        "candidate_pass_rate": 23 / 24, "pass_rate_delta": 0.25,
        "mcnemar": {"p_value": 0.03125}, "bootstrap_pass_rate": {"ci_low": 0.10, "ci_high": 0.42},
        **changes,
    }


@pytest.mark.parametrize(("name", "value"), [
    ("aa_noise_band", -0.1), ("aa_noise_band", float("nan")), ("min_coverage_ratio", 1.1),
    ("min_coverage_ratio", -0.1), ("min_coverage_ratio", True),
    ("max_regression_rate", float("nan")), ("max_regression_rate", -0.1), ("max_pass_to_fail", -1),
    ("min_pass_rate", float("inf")), ("min_samples", -1), ("min_samples", 1.5),
    ("alpha", 0), ("alpha", 1), ("alpha", float("nan")), ("max_relative_weight_delta", -1),
])
def test_policy_rejects_invalid_thresholds(name, value):
    with pytest.raises(ValueError, match=name):
        ImpactGatePolicy(**{name: value})


def test_gate_accepts_stored_comparison_and_checks_exact_release_digest():
    comparison = ImpactComparison("c", "before", "after", status="COMPARABLE", contamination_status="CLEAN",
                                  metrics=_metrics())
    artifact = ImpactArtifact("original", "digest-original", "model.safetensors", "hf_checkpoint")
    candidate = ImpactEvalRun("after", "original", verification_tier="VERIFIED_LOCAL",
                              metadata={"artifact_digest": "digest-original"})
    result = evaluate_impact_gate(comparison.to_dict(), release_artifact=artifact, candidate_eval=candidate)
    assert (result["verdict"], result["exit_code"], result["release_artifact_verified"]) == ("PASS", 0, True)
    stale = replace(comparison, status="STALE")
    mismatch = evaluate_impact_gate(stale.to_dict(), release_artifact={"digest": "new"}, candidate_eval=candidate)
    assert mismatch["verdict"] == "FAIL"
    assert mismatch["exit_code"] == 1
    assert mismatch["reasons"][0] == "release_artifact_mismatch: cannot infer release quality from a different artifact digest"
    assert mismatch["release_artifact_verified"] is False
    assert evaluate_impact_gate(_metrics(), release_artifact=artifact)["verdict"] == "FAIL"
    relaxed = ImpactGatePolicy(require_exact_release_artifact=False)
    assert evaluate_impact_gate(_metrics(), release_artifact=artifact, policy=relaxed)["verdict"] == "PASS"
    assert evaluate_impact_gate(
        _metrics(), release_artifact={"artifact_digest": "other"}, candidate_eval=candidate, policy=relaxed,
    )["verdict"] == "FAIL"


@pytest.mark.parametrize("xray", [
    {"nan_tensor_count": 1}, {"candidate": {"nan_tensor_count": 1}}, {"baseline": {"inf_tensor_count": 1}},
    {"tensor_diffs": [{"name": "weight", "relative_delta": float("inf")}]},
])
def test_gate_xray_checks_override_stale(xray):
    result = evaluate_impact_gate(_metrics(status="STALE"), xray=xray)
    assert result["verdict"] == "FAIL"
    assert result["reasons"][0].startswith("xray_nan_inf:")
    assert evaluate_impact_gate(
        _metrics(),
        xray=xray,
        policy=ImpactGatePolicy(reject_xray_nan_inf=False, require_exact_release_artifact=False),
    )["exit_code"] == 0


@pytest.mark.parametrize(("metrics", "policy", "reason"), [
    ({"status": "NOT_COMPARABLE"}, {}, "not_comparable"),
    ({"status": "CONTAMINATED"}, {}, "contaminated"),
    ({"contamination_status": "CONTAMINATED", "status": "STALE"}, {}, "contaminated"),
    ({"regression_rate": 0.03}, {}, "regression_rate"),
    ({"matrix": {"pass_to_fail": 1}}, {"max_pass_to_fail": 0}, "pass_to_fail"),
    ({"candidate_pass_rate": 0.60}, {"min_pass_rate": 0.75}, "candidate_pass_rate"),
    ({"pass_rate_delta": 0}, {"require_stat_sig_improvement": True}, "no_statistically_significant_improvement"),
    ({"mcnemar": {"p_value": 0.05}}, {"require_stat_sig_improvement": True}, "no_statistically_significant_improvement"),
    ({"bootstrap_pass_rate": {"ci_low": 0}}, {"require_stat_sig_improvement": True}, "no_statistically_significant_improvement"),
])
def test_gate_rejects_failed_comparison_checks(metrics, policy, reason):
    result = evaluate_impact_gate(_metrics(**metrics), policy=ImpactGatePolicy(**policy))
    assert (result["verdict"], result["exit_code"]) == ("FAIL", 1)
    assert result["reasons"][0].startswith(reason)


def test_gate_regression_rate_two_percent_boundary():
    for losses, expected in [(2, ("PASS", 0)), (3, ("FAIL", 1))]:
        metrics = _metrics(
            n_paired=100, regression_rate=losses / 100,
            matrix={"pass_to_pass": 80 - losses, "fail_to_pass": 6, "pass_to_fail": losses, "fail_to_fail": 14},
            candidate_pass_rate=(86 - losses) / 100, pass_rate_delta=(6 - losses) / 100,
        )
        result = evaluate_impact_gate(
            metrics,
            policy=ImpactGatePolicy(max_regression_rate=0.02, require_exact_release_artifact=False),
        )
        assert (result["verdict"], result["exit_code"]) == expected
        if losses == 3:
            assert any("regression" in reason for reason in result["reasons"])


def test_gate_distinguishes_uncertainty_from_threshold_failures():
    for changes in ({"status": "STALE"}, {"status": "INCONCLUSIVE"}, {"n_paired": 19}, {"status": "CONTAMINATION_UNKNOWN"}):
        assert evaluate_impact_gate(_metrics(**changes))["exit_code"] == 2
    candidate = {"verification_tier": "REPORT_ONLY_UNVERIFIED"}
    assert evaluate_impact_gate(_metrics(), candidate_eval=candidate)["exit_code"] == 2
    assert evaluate_impact_gate(
        _metrics(status="CONTAMINATION_UNKNOWN"), candidate_eval=candidate,
        policy=ImpactGatePolicy(
            allow_contamination_unknown=True,
            allow_report_only=True,
            require_exact_release_artifact=False,
        ),
    )["exit_code"] == 0
    policy = ImpactGatePolicy(
        require_stat_sig_improvement=True,
        max_relative_weight_delta=0.5,
        require_exact_release_artifact=False,
    )
    assert evaluate_impact_gate(_metrics(), xray={"max_relative_delta": 0.5}, policy=policy)["exit_code"] == 0
    assert evaluate_impact_gate(_metrics(), xray={"max_relative_delta": 0.6}, policy=policy)["exit_code"] == 1


def test_report_redacts_every_section_and_renders_escaped_offline_html(tmp_path):
    comparison = _metrics(status='<img src="x">', provenance={"api_key": "comparison-secret"})
    gate = {"verdict": 'FAIL <svg onload="x">', "reasons": ["/home/alice/report hf_thisisafakecredential"]}
    xray = {"changed_tensor_count": 1, "top_changed_tensors": [{"name": '<b>"weight"</b>', "relative_delta": float("nan")}],
            "tensor_diffs": [{"password": "tensor-secret"}]}
    result = export_impact_report(
        comparison, gate_result=gate, xray=xray, output_dir=tmp_path / "reports", stem="release-v1.0",
        baseline_artifact={"content_digest": "digest-a", "provenance": {"url": "https://example.invalid/model"}},
        candidate_artifact={"content_digest": "digest-b", "metadata": {"path": "/Users/bob/checkpoint"}},
    )
    report_json = Path(result["json_path"]).read_text(encoding="utf-8")
    html = Path(result["html_path"]).read_text(encoding="utf-8")
    assert json.loads(report_json) == result["report"]
    assert result["schema"] == "dataforge.impact.report.v1"
    assert result["report"]["xray"]["top_changed_tensors"][0]["relative_delta"] is None
    for secret in ("comparison-secret", "tensor-secret", "hf_thisisafakecredential", "/home/alice", "/Users/bob"):
        assert secret not in report_json and secret not in html
    for unsafe in ("<script", "<img", "<svg", "<b>", "http://", "https://"):
        assert unsafe not in html
    assert "&lt;b&gt;&quot;weight&quot;&lt;/b&gt;" in html
    assert "default-src 'none'; style-src 'unsafe-inline';" in html
    for label in ("Verdict", "Comparison Status", "pass→pass", "fail→pass", "pass→fail", "fail→fail",
                  "digest-a", "digest-b", "Top changed tensors", "McNemar p-value", "Bootstrap 95% CI"):
        assert label in html


@pytest.mark.parametrize("stem", ("", "..", "before..after", "x/y", "x\\y", "space here"))
def test_report_rejects_invalid_stems(tmp_path, stem):
    out = tmp_path / "uncreated"
    with pytest.raises(ValueError, match="stem"):
        export_impact_report(_metrics(), output_dir=out, stem=stem)
    assert not out.exists()


def _report(path):
    path.write_text("".join(json.dumps({"id": i, "passed": True, "sample_digest": f"heldout-{i}"}) + "\n"
                            for i in range(24)), encoding="utf-8")
    return path


def test_service_binds_metadata_and_reimport_invalidates_saved_comparison(tmp_path):
    model = tmp_path / "candidate.gguf"
    baseline = tmp_path / "baseline.gguf"
    model.write_bytes(b"GGUFcandidate")
    baseline.write_bytes(b"GGUFbaseline")
    report = _report(tmp_path / "eval.jsonl")
    with ImpactService(tmp_path / "ws") as svc:
        before = svc.import_artifact(baseline)["artifact"]
        after = svc.import_artifact(model)["artifact"]
        evals = [svc.ingest_eval(artifact["artifact_id"], report, split="held_out", train_sample_digests=["train"])
                 for artifact in (before, after)]
        assert [result["sample_count"] for result in evals] == [24, 24]
        baseline_run, candidate_run = [result["eval_run"] for result in evals]
        eval_ids = baseline_run["eval_id"], candidate_run["eval_id"]
        assert eval_ids[0] != eval_ids[1]
        metadata = candidate_run["metadata"]
        assert metadata["artifact_digest"] == after["content_digest"]
        assert metadata["suite_digest"] == candidate_run["dataset_digest"]
        assert metadata["lora_scale"] == after["lora_scale"]
        assert metadata["verified_clean_provenance"] is True
        comparison = svc.compare_evals(*eval_ids)
        assert comparison["status"] == "COMPARABLE"
        policy = ImpactGatePolicy(allow_report_only=True)
        assert svc.run_gate(comparison["comparison_id"], release_artifact_id=after["artifact_id"], policy=policy)["verdict"] == "PASS"
        contaminated = svc.ingest_eval(before["artifact_id"], report, split="held_out", train_sample_digests=["heldout-0"])
        overlap = svc.compare_evals(contaminated["eval_run"]["eval_id"], eval_ids[1])
        assert overlap["contamination_status"] == "CONTAMINATED"
        assert svc.run_gate(overlap["comparison_id"], policy=policy)["verdict"] == "FAIL"
        model.write_bytes(b"GGUFnew-candidate")
        svc.import_artifact(model)
        assert svc.compare_evals(*eval_ids)["status"] == "STALE"
        assert svc.run_gate(comparison["comparison_id"], policy=policy)["verdict"] == "INCONCLUSIVE"
        exported = svc.export_report(comparison["comparison_id"], policy=policy)
        assert exported["report"]["comparison"]["status"] == "STALE"
        assert Path(exported["json_path"]).is_file()


def test_cli_pass_fail_and_inconclusive_still_print_json(tmp_path, capsys):
    def cli(*args):
        code = main(["impact", *map(str, args), "--workspace", str(tmp_path / "ws"), "--json"])
        return code, json.loads(capsys.readouterr().out)

    original, export = tmp_path / "original.gguf", tmp_path / "release.gguf"
    original.write_bytes(b"GGUForiginal")
    export.write_bytes(b"GGUFexport")
    artifact_ids = [cli("import", path)[1]["artifact"]["artifact_id"] for path in (original, export)]
    digests = tmp_path / "training.txt"
    digests.write_text("train\n", encoding="utf-8")
    eval_ids = [cli("eval-ingest", key, _report(tmp_path / "eval.jsonl"), "--split", "held_out",
                    "--train-digests", digests)[1]["eval_run"]["eval_id"] for key in artifact_ids]
    code, calibration = cli("calibrate-aa", eval_ids[0], "--min-samples", 10)
    assert code == 0 and calibration["schema"] == "dataforge.impact.aa_calibration.v1"
    assert calibration["sample_count"] == 24
    assert calibration["suggested_aa_noise_band"] == calibration["ci_half_width"] == 0
    flags = ("--aa-noise-band", "0.03", "--min-coverage-ratio", "0.8")
    code, restricted = cli("compare", *eval_ids, *flags)
    assert code == 0 and restricted["aa_noise_band"] == 0.03
    assert "INSUFFICIENT_COVERAGE" in restricted["status_reasons"]
    for command in ("gate", "report"):
        code, result = cli(command, restricted["comparison_id"], *flags, "--require-stat-sig-improvement")
        assert code == (2 if command == "gate" else 0)
        policy = (result if command == "gate" else result["report"]["gate"])["policy"]
        assert policy["require_stat_sig_improvement"] and policy["min_coverage_ratio"] == 0.8
        assert policy["aa_noise_band"] == 0.03
    code, comparison = cli("compare", *eval_ids)
    assert code == 0 and comparison["n_paired"] == 24
    comparison_id = comparison["comparison_id"]
    for expected_code, verdict, options in (
        (2, "INCONCLUSIVE", ()), (1, "FAIL", ("--release-artifact-id", artifact_ids[0])),
        (0, "PASS", ("--release-artifact-id", artifact_ids[1], "--allow-report-only")),
    ):
        code, gate = cli("gate", comparison_id, *options)
        assert (code, gate["verdict"], gate["exit_code"]) == (expected_code, verdict, expected_code)
    code, listed = cli("list")
    assert code == 0 and len(listed["eval_runs"]) == len(listed["artifacts"]) == 2
    code, exported = cli("report", comparison_id, "--release-artifact-id", artifact_ids[1], "--allow-report-only")
    assert code == 0 and exported["report"]["gate"]["verdict"] == "PASS"


def test_service_gate_reads_xray_inspections_even_when_diff_metrics_are_finite(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    header += b" " * (-len(header) % 8)
    (model / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", float("nan")))
    with ImpactService(tmp_path / "ws") as svc:
        artifact_id = svc.import_artifact(model)["artifact"]["artifact_id"]
        result = svc.ingest_eval(artifact_id, _report(tmp_path / "eval.jsonl"), split="held_out", train_sample_digests=[])
        eval_id = result["eval_run"]["eval_id"]
        comparison = svc.compare_evals(eval_id, eval_id)
        policy = ImpactGatePolicy(allow_report_only=True)
        assert svc.xray_artifact(artifact_id)["nan_tensor_count"] == 1
        assert svc.xray_artifact(model, baseline_id_or_path=artifact_id)["max_relative_delta"] == 0
        gate = svc.run_gate(comparison["comparison_id"], xray_baseline=model, xray_candidate=artifact_id, policy=policy)
        assert gate["verdict"] == "FAIL" and gate["reasons"][0].startswith("xray_nan_inf:")


def test_service_persists_lm_eval_harness_results(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUFeval-model")
    output = tmp_path / "harness"

    def runner(argv):
        assert "--log_samples" in argv and str(output) in argv
        output.mkdir()
        (output / "results.json").write_text('{"results":{"task":{"acc,none":1.0}}}', encoding="utf-8")
        (output / "samples_task.jsonl").write_text('{"doc_id":1,"acc":1.0}\n', encoding="utf-8")
        return 0

    with ImpactService(tmp_path / "ws") as svc:
        artifact = svc.import_artifact(model)["artifact"]
        with pytest.raises(ImpactError, match="must match the registered artifact path"):
            svc.run_lm_eval(artifact["artifact_id"], model="fixture", model_args="", tasks="task",
                            output_path=output, runner=runner)
        decoy = tmp_path / "other.gguf"
        decoy.write_bytes(b"GGUFdecoy")
        with pytest.raises(ImpactError, match="must match the registered artifact path"):
            svc.run_lm_eval(artifact["artifact_id"], model="fixture", model_args=f"pretrained={decoy}",
                            tasks="task", output_path=output, runner=runner)

        result = svc.run_lm_eval(artifact["artifact_id"], model="fixture", model_args=f"pretrained={model}",
                                 tasks="task", output_path=output, runner=runner)
        run = result["eval_run"]
        assert result["sample_count"] == 1
        assert run["verification_tier"] == "VERIFIED_HARNESS"
        assert run["metadata"]["artifact_digest"] == artifact["content_digest"]
        assert svc.list_evals(artifact["artifact_id"]) == {"eval_runs": [run]}


def test_service_enforces_lm_eval_peft_and_base_binding(tmp_path):
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    (base_dir / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    other_base = tmp_path / "other_base"
    other_base.mkdir()
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8, "base_model_name_or_path": str(base_dir)}),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    output = tmp_path / "harness_peft"

    def runner(argv):
        output.mkdir(exist_ok=True)
        (output / "results.json").write_text('{"results":{"task":{"acc,none":1.0}}}', encoding="utf-8")
        (output / "samples_task.jsonl").write_text('{"doc_id":1,"acc":1.0}\n', encoding="utf-8")
        return 0

    with ImpactService(tmp_path / "ws") as svc:
        base_art = svc.import_artifact(base_dir, artifact_kind="hf_checkpoint")["artifact"]
        adapter_art = svc.import_artifact(adapter_dir, artifact_kind="peft_lora_adapter",
                                          base_artifact_id=base_art["artifact_id"])["artifact"]
        with pytest.raises(ImpactError, match="peft"):
            svc.run_lm_eval(adapter_art["artifact_id"], model="hf",
                            model_args={"pretrained": str(base_dir)}, tasks="task", output_path=output, runner=runner)
        with pytest.raises(ImpactError, match="linked base artifact"):
            svc.run_lm_eval(adapter_art["artifact_id"], model="hf",
                            model_args={"pretrained": str(other_base), "peft": str(adapter_dir)},
                            tasks="task", output_path=output, runner=runner)
        res = svc.run_lm_eval(adapter_art["artifact_id"], model="hf",
                              model_args={"pretrained": str(base_dir), "peft": str(adapter_dir)},
                              tasks="task", output_path=output, runner=runner)
        assert res["eval_run"]["artifact_id"] == adapter_art["artifact_id"]


@pytest.mark.parametrize("args", [
    ("list",), ("import", "path"), ("xray", "target"), ("eval-ingest", "artifact", "path"),
    ("eval-run", "artifact", "--model", "hf", "--tasks", "task", "--output", "out"),
    ("compare", "baseline", "candidate"), ("gate", "comparison"), ("report", "comparison"),
    ("sweep", "artifact", "--scales", "0,1"),
])
def test_all_impact_subcommands_require_workspace_and_accept_json(args):
    parser = _build_parser()
    parsed = parser.parse_args(["impact", *args, "--workspace", "ws", "--json"])
    assert parsed.json and parsed.workspace == Path("ws")
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["impact", *args, "--json"])
    assert exc.value.code == 2


@pytest.mark.parametrize("delta", [0.015, 0.02, -0.02, 0])
def test_impact_aa_noise_band_includes_boundary(delta):
    policy = ImpactGatePolicy(
        aa_noise_band=0.02,
        require_stat_sig_improvement=True,
        require_exact_release_artifact=False,
    )
    result = evaluate_impact_gate(_metrics(pass_rate_delta=delta), policy=policy)
    assert (result["verdict"], result["exit_code"]) == ("INCONCLUSIVE", 2)
    assert "WITHIN_AA_NOISE_BAND" in result["reasons"]
    assert evaluate_impact_gate(_metrics(pass_rate_delta=delta), policy=replace(
        policy, require_stat_sig_improvement=False,
    ))["verdict"] == "PASS"
    assert evaluate_impact_gate(_metrics(), policy=policy)["verdict"] == "PASS"


def test_impact_gate_rejects_selected_trial_and_requires_coverage():
    trials = [{"pass_rate_delta": 0.003}, {"pass_rate_delta": -0.093}]
    result = evaluate_impact_gate(_metrics(trial_metrics=trials, aggregation_mode="best_of_n"),
                                  policy=ImpactGatePolicy(require_stat_sig_improvement=True))
    assert result["verdict"] != "PASS"
    assert "BEST_OF_N_DETECTED" in result["reasons"]
    policy = ImpactGatePolicy(min_coverage_ratio=1, require_exact_release_artifact=False)
    for metrics in (_metrics(), _metrics(expected_samples=10, completed_samples=9)):
        result = evaluate_impact_gate(metrics, policy=policy)
        assert result["verdict"] == "INCONCLUSIVE"
        assert "INSUFFICIENT_COVERAGE" in result["reasons"]
    assert evaluate_impact_gate(_metrics(expected_samples=10, completed_samples=10), policy=policy)["verdict"] == "PASS"


def test_impact_saved_trial_evidence_and_export(tmp_path):
    report = tmp_path / "input.json"
    with ImpactService(tmp_path / "workspace") as svc:
        ids = []
        for name, outcomes in (("before", [True, False]), ("after", [False, True])):
            model = tmp_path / f"{name}.gguf"
            model.write_bytes(b"GGUF" + name.encode())
            artifact = svc.import_artifact(model)["artifact"]
            report.write_text(json.dumps({"expected_samples": 3, "samples": [
                {"sample_id": str(i), "sample_digest": f"heldout-{i}", "source_group_id": "same", "runs": [
                    {"score": int(value), "output_tokens": 2, "decode_tok_per_s": 50},
                ]} for i, value in enumerate(outcomes)
            ]}))
            run = svc.ingest_eval(artifact["artifact_id"], report, split="held_out", train_sample_digests=["train"])
            ids.append(run["eval_run"]["eval_id"])
        comparison = svc.compare_evals(*ids, min_samples=1, aa_noise_band=0.02)
        assert comparison["speed_delta"]["decode_tok_per_s"] == 0
        assert comparison["n_clusters"] == 1
        assert comparison["coverage_ratio"] == 2 / 3
        assert comparison["aggregation_mode"] == "all_trials_mean"
        policy = ImpactGatePolicy(min_samples=1, max_regression_rate=1, allow_report_only=True, min_coverage_ratio=1)
        calibrated = svc.run_gate(comparison["comparison_id"], policy=replace(
            policy, min_coverage_ratio=None, require_stat_sig_improvement=True,
        ))
        assert calibrated["verdict"] == "INCONCLUSIVE"
        assert "WITHIN_AA_NOISE_BAND" in calibrated["reasons"]
        exported = svc.export_report(comparison["comparison_id"], policy=policy)
        saved = json.loads(Path(exported["json_path"]).read_text())
        assert saved["aa_noise_band"] == 0.02
        assert "INSUFFICIENT_COVERAGE" in saved["gate"]["reasons"]
        assert saved["gate"]["verdict"] == "INCONCLUSIVE"
        assert "speed_delta" not in saved["comparison"]["metrics"]
        assert saved["pass_to_fail"] == {"count": 1, "sample_ids": ["0"]}
        assert saved["fail_to_pass"] == {"count": 1, "sample_ids": ["1"]}


@pytest.mark.parametrize("metric", ["ppl_delta", "kl_divergence"])
def test_collateral_damage_limits(metric):
    evidence = {"release_artifact": "digest", "candidate_eval": {"artifact_digest": "digest"}}
    key = "max_" + metric
    policy = ImpactGatePolicy(**{key: 0.1})
    assert evaluate_impact_gate(_metrics(), policy=policy, **evidence)["verdict"] == "PASS"
    assert evaluate_impact_gate(_metrics(**{metric: 0.1}), policy=policy, **evidence)["verdict"] == "PASS"
    for changes in ({metric: 0.11}, {"baseline": {metric: 0.11}}, {"metrics": {metric: 0.11}}):
        comparison = _metrics(**changes)
        assert evaluate_impact_gate(comparison, **evidence)["verdict"] == "PASS"
        result = evaluate_impact_gate(comparison, policy=policy, **evidence)
        assert result["verdict"] == "FAIL"
        assert result["reasons"][0].startswith("COLLATERAL_DAMAGE_EXCEEDED: " + metric)
    with pytest.raises(ValueError):
        ImpactGatePolicy(**{key: float("nan")})


def test_gate_inference_provenance_fail_closed():
    from dataforge_workbench.studio.eval_provenance import (
        build_inference_provenance_lock,
    )

    evidence = {"release_artifact": "digest", "candidate_eval": {"artifact_digest": "digest"}}
    base = build_inference_provenance_lock(seed=7)
    changed = build_inference_provenance_lock(seed=8)
    assert "comparable" not in evaluate_impact_gate(_metrics(), **evidence)
    assert evaluate_impact_gate(
        _metrics(), base_provenance=base, candidate_provenance=base, **evidence,
    )["verdict"] == "PASS"
    for candidate in (changed, None):
        result = evaluate_impact_gate(
            _metrics(status_reasons=["INSUFFICIENT_COVERAGE"]),
            base_provenance=base, candidate_provenance=candidate, **evidence,
        )
        assert result["verdict"] == "FAIL" and result["exit_code"] != 0
        assert result["status"] == "NOT_COMPARABLE" and "seed" in result["mismatched_fields"]
        assert "NOT_COMPARABLE" in result["reasons"][0]


@pytest.fixture(scope="module")
def _impact_cli_workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("impact_invalid_bounds")
    ws = root / "ws"
    report = _report(root / "eval.jsonl")
    with ImpactService(ws) as svc:
        eval_ids = []
        for name in ("baseline", "candidate"):
            model = root / f"{name}.gguf"
            model.write_bytes(b"GGUF" + name.encode())
            artifact = svc.import_artifact(model)["artifact"]
            run = svc.ingest_eval(artifact["artifact_id"], report, split="held_out", train_sample_digests=["train"])
            eval_ids.append(run["eval_run"]["eval_id"])
        comparison = svc.compare_evals(*eval_ids)
    return ws, tuple(eval_ids), comparison["comparison_id"]


@pytest.mark.parametrize("command", ["compare", "gate", "report"])
@pytest.mark.parametrize(("flag_args", "field_name"), [
    (("--aa-noise-band", "-0.1"), "aa_noise_band"),
    (("--aa-noise-band", "nan"), "aa_noise_band"),
    (("--aa-noise-band", "inf"), "aa_noise_band"),
    (("--aa-noise-band=-inf",), "aa_noise_band"),
    (("--min-coverage-ratio", "-0.1"), "min_coverage_ratio"),
    (("--min-coverage-ratio", "1.1"), "min_coverage_ratio"),
    (("--min-coverage-ratio", "nan"), "min_coverage_ratio"),
    (("--min-coverage-ratio", "inf"), "min_coverage_ratio"),
    (("--min-coverage-ratio=-inf",), "min_coverage_ratio"),
])
def test_cli_impact_rejects_invalid_noise_band_and_coverage_bounds(
    _impact_cli_workspace, capsys, command, flag_args, field_name,
):
    ws, eval_ids, comparison_id = _impact_cli_workspace
    target = list(eval_ids) if command == "compare" else [comparison_id]
    base_argv = ["impact", command, *target, *flag_args, "--workspace", str(ws)]

    code = main([*base_argv, "--json"])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["code"] == "DF701"
    assert field_name in payload["error"]

    code = main(base_argv)
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert captured.err.startswith("DF701 ")
    assert field_name in captured.err


@pytest.mark.parametrize("command", ["compare", "gate", "report"])
def test_impact_parser_documents_noise_band_and_coverage_help(command):
    parser = _build_parser()
    impact_parser = next(
        action.choices["impact"]
        for action in parser._actions
        if hasattr(action, "choices") and isinstance(action.choices, dict) and "impact" in action.choices
    )
    subparser = next(
        action.choices[command]
        for action in impact_parser._actions
        if hasattr(action, "choices") and isinstance(action.choices, dict) and command in action.choices
    )
    help_text = subparser.format_help()
    assert "--aa-noise-band" in help_text and "A/A noise floor" in help_text
    assert "--min-coverage-ratio" in help_text and "coverage ratio" in help_text
