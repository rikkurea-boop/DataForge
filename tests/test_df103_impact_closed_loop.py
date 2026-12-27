"""DF-103 tests: closed-loop Forge Impact verification, swap guardrails, and Behavior Lab loop."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from dataforge_workbench.behavior.dataset_builder import build_dataset
from dataforge_workbench.behavior.store import BehaviorStore
from dataforge_workbench.impact.eval_contract import score_source_for_tier
from dataforge_workbench.impact.paired_stats import compare_eval_runs
from dataforge_workbench.impact.report_export import export_impact_report
from dataforge_workbench.studio.model_swap import (
    ModelSwapController,
    compare_candidate_artifacts,
    evaluate_and_compare_models,
)
from dataforge_workbench.studio.models import StudioError

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"temperature": 0.0, "max_tokens": 64, "prompt_template": "chatml"}
SHA_BASE = "a" * 64
SHA_CAND = "b" * 64
SHA_OTHER = "c" * 64


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _eval_cases() -> list[dict]:
    return [
        {
            "case_id": "holdout-1",
            "split": "holdout",
            "prompt": "Return JSON with status ok",
            "rubric": {
                "rubric_id": "holdout-1",
                "name": "holdout-1",
                "pass_threshold": 100,
                "rules": [
                    {"rule_id": "0", "kind": "json_valid"},
                    {"rule_id": "1", "kind": "json_keys_present", "target": "status"},
                ],
            },
        },
        {
            "case_id": "reg-1",
            "split": "regression",
            "prompt": "Say hello in Vietnamese",
            "rubric": {
                "rubric_id": "reg-1",
                "name": "reg-1",
                "pass_threshold": 100,
                "rules": [
                    {"rule_id": "0", "kind": "contains", "target": "xin chào"},
                ],
            },
        },
    ]


def _make_run(
    sha256: str,
    outputs: dict[str, str],
    *,
    score_source: str = "live_eval",
    **extra,
) -> dict:
    run = {
        "sha256": sha256,
        "eval_config": dict(CONFIG),
        "score_source": score_source,
        "outputs": outputs,
    }
    run.update(extra)
    return run


def test_evaluate_and_compare_models_verifies_files_and_provenance(tmp_path: Path):
    base_file = tmp_path / "base.safetensors"
    cand_file = tmp_path / "cand.safetensors"
    base_file.write_bytes(b"base-weights-v1")
    cand_file.write_bytes(b"cand-weights-v2")
    base_sha = _sha256_file(base_file)
    cand_sha = _sha256_file(cand_file)

    called_base: list[str] = []
    called_cand: list[str] = []

    def base_runner(prompt: str, cfg: dict) -> str:
        assert cfg == CONFIG
        called_base.append(prompt)
        return "not json" if "JSON" in prompt else "xin chào bạn"

    def cand_runner(prompt: str, cfg: dict) -> str:
        assert cfg == CONFIG
        called_cand.append(prompt)
        return '{"status": "ok"}' if "JSON" in prompt else "xin chào bạn"

    cases = _eval_cases()
    result = evaluate_and_compare_models(
        baseline_sha256=base_sha,
        candidate_sha256=cand_sha,
        baseline_runner=base_runner,
        candidate_runner=cand_runner,
        eval_cases=cases,
        config=CONFIG,
        baseline_path=str(base_file),
        candidate_path=str(cand_file),
    )

    assert called_base == [c["prompt"] for c in cases]
    assert called_cand == [c["prompt"] for c in cases]
    assert result["status"] == "improved"
    assert result["score_source"] == "live_eval"
    assert result["score_provenance"] == {
        "baseline": "live_eval",
        "candidate": "live_eval",
        "effective": "live_eval",
        "verified_live": True,
    }
    assert result["summary"]["fixed"] == 1
    assert result["summary"]["regressed"] == 0
    assert result["summary"]["unchecked"] == 0
    assert result["summary"]["holdout_total"] == 1
    assert result["summary"]["holdout_graded"] == 1
    assert len(result["config_digest"]) == 64
    assert len(result["holdout_digest"]) == 64


def test_swap_blocks_unconfirmed_stale_mismatch_missing_noise_and_imported():
    cases = _eval_cases()
    good_cmp = evaluate_and_compare_models(
        baseline_sha256=SHA_BASE,
        candidate_sha256=SHA_CAND,
        baseline_runner=lambda p, _c: "bad" if "JSON" in p else "xin chào",
        candidate_runner=lambda p, _c: '{"status":"ok"}' if "JSON" in p else "xin chào",
        eval_cases=cases,
        config=CONFIG,
    )
    ctrl = ModelSwapController("serving-alias", SHA_BASE, active_artifact_ref="models/base.gguf")

    # 1. Explicit confirmation required
    with pytest.raises(StudioError, match="Explicit confirmation"):
        ctrl.swap(
            SHA_CAND,
            confirmed=False,
            served_sha256_fn=lambda: SHA_CAND,
            comparison=good_cmp,
            require_live_eval=True,
        )

    # 2. Stale score / changed config or adapter flags
    stale_cmp = compare_candidate_artifacts(
        _make_run(SHA_BASE, {"holdout-1": "bad", "reg-1": "xin chào"}),
        _make_run(
            SHA_CAND,
            {"holdout-1": '{"status":"ok"}', "reg-1": "xin chào"},
            evaluated_lora_scale=0.5,
            lora_scale=1.0,
        ),
        cases,
        CONFIG,
    )
    assert stale_cmp["status"] == "stale"
    with pytest.raises(StudioError, match="Stale"):
        ctrl.swap(SHA_CAND, confirmed=True, served_sha256_fn=lambda: SHA_CAND, comparison=stale_cmp)

    # Also catch config digest & adapter_enabled changes after eval
    stale_cfg = compare_candidate_artifacts(
        _make_run(SHA_BASE, {"holdout-1": "bad", "reg-1": "xin chào"}),
        _make_run(
            SHA_CAND,
            {"holdout-1": '{"status":"ok"}', "reg-1": "xin chào"},
            evaluated_config_digest="0" * 64,
        ),
        cases,
        CONFIG,
    )
    assert stale_cfg["status"] == "stale"
    stale_enabled = compare_candidate_artifacts(
        _make_run(SHA_BASE, {"holdout-1": "bad", "reg-1": "xin chào"}),
        _make_run(
            SHA_CAND,
            {"holdout-1": '{"status":"ok"}', "reg-1": "xin chào"},
            evaluated_adapter_enabled=False,
            adapter_enabled=True,
        ),
        cases,
        CONFIG,
    )
    assert stale_enabled["status"] == "stale"

    # 3. Mismatched artifact SHA-256 (e.g. adapter score vs different GGUF)
    with pytest.raises(StudioError, match="SHA-256 mismatch"):
        compare_candidate_artifacts(
            _make_run(SHA_BASE, {"holdout-1": "bad", "reg-1": "xin chào"}),
            _make_run(
                SHA_CAND,
                {"holdout-1": '{"status":"ok"}', "reg-1": "xin chào"},
                evaluated_sha256=SHA_OTHER,
            ),
            cases,
            CONFIG,
        )
    with pytest.raises(StudioError, match="Release artifact SHA-256 mismatch"):
        ctrl.swap(
            SHA_CAND,
            confirmed=True,
            served_sha256_fn=lambda: SHA_CAND,
            comparison=good_cmp,
            release_artifact_sha256=SHA_OTHER,
        )

    # 4. Missing holdout samples / outputs
    missing_cmp = compare_candidate_artifacts(
        _make_run(SHA_BASE, {"reg-1": "xin chào"}),
        _make_run(SHA_CAND, {"reg-1": "xin chào"}),
        cases,
        CONFIG,
    )
    assert missing_cmp["status"] == "insufficient_evidence"
    assert missing_cmp["summary"]["unchecked"] == 1
    with pytest.raises(StudioError, match="Missing holdout"):
        ctrl.swap(SHA_CAND, confirmed=True, served_sha256_fn=lambda: SHA_CAND, comparison=missing_cmp)

    # 5. Gain within repeat-run A/A noise band
    noisy_cmp = evaluate_and_compare_models(
        baseline_sha256=SHA_BASE,
        candidate_sha256=SHA_CAND,
        baseline_runner=lambda p, _c: "bad" if "JSON" in p else "xin chào",
        candidate_runner=lambda p, _c: '{"status":"ok"}' if "JSON" in p else "xin chào",
        eval_cases=cases,
        config=CONFIG,
        aa_noise_band=0.5,
    )
    assert noisy_cmp["status"] == "inconclusive"
    assert "WITHIN_AA_NOISE_BAND" in noisy_cmp["reasons"]
    with pytest.raises(StudioError, match="noise band"):
        ctrl.swap(SHA_CAND, confirmed=True, served_sha256_fn=lambda: SHA_CAND, comparison=noisy_cmp)

    # 6. User-imported score rejected when require_live_eval=True
    imported_cmp = compare_candidate_artifacts(
        _make_run(SHA_BASE, {"holdout-1": "bad", "reg-1": "xin chào"}, score_source="user_imported"),
        _make_run(
            SHA_CAND,
            {"holdout-1": '{"status":"ok"}', "reg-1": "xin chào"},
            score_source="user_imported",
        ),
        cases,
        CONFIG,
    )
    assert imported_cmp["score_provenance"]["verified_live"] is False
    with pytest.raises(StudioError, match="Live model evaluation provenance required"):
        ctrl.swap(
            SHA_CAND,
            confirmed=True,
            served_sha256_fn=lambda: SHA_CAND,
            comparison=imported_cmp,
            require_live_eval=True,
        )


def test_swap_and_rollback_preserve_previous_artifact_ref():
    cases = _eval_cases()
    good_cmp = evaluate_and_compare_models(
        baseline_sha256=SHA_BASE,
        candidate_sha256=SHA_CAND,
        baseline_runner=lambda p, _c: "bad" if "JSON" in p else "xin chào",
        candidate_runner=lambda p, _c: '{"status":"ok"}' if "JSON" in p else "xin chào",
        eval_cases=cases,
        config=CONFIG,
    )
    ctrl = ModelSwapController("serving-alias", SHA_BASE, active_artifact_ref="models/v1.gguf")
    receipt = ctrl.swap(
        SHA_CAND,
        confirmed=True,
        served_sha256_fn=lambda: SHA_CAND,
        candidate_artifact_ref="models/v2.gguf",
        comparison=good_cmp,
        require_live_eval=True,
        release_artifact_sha256=SHA_CAND,
    )
    assert receipt["active_sha256"] == SHA_CAND
    assert receipt["previous_sha256"] == SHA_BASE
    assert receipt["active_artifact_ref"] == "models/v2.gguf"
    assert receipt["previous_artifact_ref"] == "models/v1.gguf"
    assert receipt["score_source"] == "live_eval"
    assert receipt["config_digest"] == good_cmp["config_digest"]
    assert receipt["holdout_digest"] == good_cmp["holdout_digest"]

    rb = ctrl.rollback(confirmed=True, served_sha256_fn=lambda: SHA_BASE)
    assert rb["active_sha256"] == SHA_BASE
    assert rb["previous_sha256"] == SHA_CAND
    assert rb["active_artifact_ref"] == "models/v1.gguf"
    assert rb["previous_artifact_ref"] == "models/v2.gguf"


def test_four_public_impact_case_studies():
    case_specs = [
        ("examples/case_studies/01_unsloth_regression_check/run_case_study.py", 1),
        ("examples/case_studies/02_vietnamese_adapter_retention/run_case_study.py", 0),
        ("examples/case_studies/03_gguf_release_artifact_gate/run_case_study.py", 0),
        ("examples/case_studies/04_v110_tool_call_and_aa_gate/run_case_study.py", 0),
    ]
    outputs = {}
    for rel_path, expected_exit in case_specs:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / rel_path)],
            capture_output=True,
            text=True,
            check=False,
            env={"PYTHONPATH": str(REPO_ROOT / "src")},
        )
        assert proc.returncode == expected_exit, f"{rel_path}: {proc.stderr or proc.stdout}"
        outputs[rel_path] = json.loads(proc.stdout)

    c1 = outputs[case_specs[0][0]]
    assert c1["gate"]["verdict"] == "FAIL"
    assert c1["comparison"]["summary_counts"]["regressed"] == 2
    assert c1["gate"]["score_source"] == "user_imported"

    c2 = outputs[case_specs[1][0]]
    assert c2["gate"]["verdict"] == "PASS"

    c3 = outputs[case_specs[2][0]]
    assert c3["gate"]["verdict"] == "PASS"

    c4 = outputs[case_specs[3][0]]
    assert c4["gate"]["verdict"] == "INCONCLUSIVE"
    assert "WITHIN_AA_NOISE_BAND" in c4["gate"]["reasons"]


def test_report_export_includes_score_source_and_unchecked(tmp_path: Path):
    base_run = {
        "eval_id": "base-eval",
        "verification_tier": "VERIFIED_LOCAL",
        "metrics": {},
    }
    cand_run = {
        "eval_id": "cand-eval",
        "verification_tier": "REPORT_ONLY_UNVERIFIED",
        "metrics": {},
    }
    base_samples = [
        {"sample_id": "s1", "prompt": "Q1", "passed": True, "score": 1.0, "source_id": "src1"},
        {"sample_id": "s2", "prompt": "Q2", "passed": False, "score": 0.0, "source_id": "src2"},
        {"sample_id": "s3", "prompt": "Q3", "passed": True, "score": 1.0, "source_id": "src3"},
    ]
    cand_samples = [
        {"sample_id": "s1", "prompt": "Q1", "passed": False, "score": 0.0, "source_id": "src1"},
        {"sample_id": "s2", "prompt": "Q2", "passed": True, "score": 1.0, "source_id": "src2"},
    ]
    cmp = compare_eval_runs(base_run, base_samples, cand_run, cand_samples)
    assert score_source_for_tier("VERIFIED_LOCAL") == "live_eval"
    assert score_source_for_tier("VERIFIED_HARNESS") == "machine_run"
    assert score_source_for_tier("REPORT_ONLY_UNVERIFIED") == "user_imported"
    assert cmp["score_source"] == "user_imported"
    assert cmp["summary_counts"] == {"fixed": 1, "regressed": 1, "unchecked": 1}
    assert cmp["unchecked_sample_ids"] == ["s3"]

    exported = export_impact_report(
        comparison=cmp,
        gate_result={"verdict": "FAIL", "reasons": ["regression"], "score_source": "user_imported"},
        output_dir=tmp_path / "reports",
        stem="df103",
    )
    report_json = json.loads(Path(exported["json_path"]).read_text(encoding="utf-8"))
    report_html = Path(exported["html_path"]).read_text(encoding="utf-8")
    assert report_json["score_source"] == "user_imported"
    assert report_json["unchecked"] == {"count": 1, "sample_ids": ["s3"]}
    assert "user_imported" in report_html
    assert "unchecked" in report_html.lower()


def test_closed_loop_after_df099_and_df102(tmp_path: Path):
    ws = tmp_path / "ws"
    with BehaviorStore(ws) as store:
        t1 = store.capture("Explain LoRA", "bad answer", split="train")
        store.review(t1.case_id, status="approved", corrected_output="LoRA trains low-rank adapters.")
        h1 = store.capture("Return JSON status ok", "not json", split="holdout")
        store.review(h1.case_id, status="approved", corrected_output='{"status": "ok"}')
        exported = build_dataset(store, tmp_path / "exports", format="sft")

    train_rows = [
        json.loads(line)
        for line in Path(exported["path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(train_rows) == 1
    assert "JSON status ok" not in json.dumps(train_rows)

    cases = _eval_cases()
    # First candidate regresses reg-1 -> send regression back to Behavior Lab
    regressed_cmp = evaluate_and_compare_models(
        baseline_sha256=SHA_BASE,
        candidate_sha256=SHA_OTHER,
        baseline_runner=lambda p, _c: "bad" if "JSON" in p else "xin chào",
        candidate_runner=lambda p, _c: '{"status":"ok"}' if "JSON" in p else "wrong language",
        eval_cases=cases,
        config=CONFIG,
    )
    assert regressed_cmp["status"] == "regressed"
    assert regressed_cmp["buckets"]["regressed"] == ["reg-1"]

    ctrl = ModelSwapController("serving-alias", SHA_BASE, active_artifact_ref="models/base.gguf")
    with pytest.raises(StudioError, match="Regressions detected"):
        ctrl.swap(
            SHA_OTHER,
            confirmed=True,
            served_sha256_fn=lambda: SHA_OTHER,
            comparison=regressed_cmp,
            require_live_eval=True,
        )

    reg_case = next(row for row in regressed_cmp["cases"] if row["case_id"] == "reg-1")
    with BehaviorStore(ws) as store:
        sent_back = store.capture(
            reg_case["prompt"],
            reg_case["candidate_output"],
            source="manual",
            split="train",
            task="reg-1",
            model_sha256=SHA_OTHER,
        )
        assert sent_back.task == "reg-1"
        assert sent_back.bad_output == "wrong language"

    # Second candidate fixes both -> confirmed swap + rollback succeed
    fixed_cmp = evaluate_and_compare_models(
        baseline_sha256=SHA_BASE,
        candidate_sha256=SHA_CAND,
        baseline_runner=lambda p, _c: "bad" if "JSON" in p else "xin chào",
        candidate_runner=lambda p, _c: '{"status":"ok"}' if "JSON" in p else "xin chào",
        eval_cases=cases,
        config=CONFIG,
    )
    assert fixed_cmp["status"] == "improved"
    ctrl.swap(
        SHA_CAND,
        confirmed=True,
        served_sha256_fn=lambda: SHA_CAND,
        candidate_artifact_ref="models/fixed.gguf",
        comparison=fixed_cmp,
        require_live_eval=True,
    )
    assert ctrl.active_sha256 == SHA_CAND
    ctrl.rollback(confirmed=True, served_sha256_fn=lambda: SHA_BASE)
    assert ctrl.active_sha256 == SHA_BASE
