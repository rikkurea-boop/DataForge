"""Paper2Exec Gate 0 baseline and fail-closed regression checks."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from dataforge_workbench.agent_sandbox import AgentTokenScope, SandboxedToolRunner, ToolCapabilityRule
from dataforge_workbench.agent_sandbox.runner import parse_strict_json_stdout
from dataforge_workbench.impact.eval_contract import check_split_contamination
from dataforge_workbench.impact.paired_stats import compare_eval_runs, paired_bootstrap_ci
from dataforge_workbench.studio.eval_lab import (
    MAX_SAMPLES, EvalRubricRule, EvalRubricSpec, EvalSuiteRequest, EvalSuiteResult, grade_rubric_suite,
)
from dataforge_workbench.studio.eval_provenance import build_inference_provenance_lock, compare_inference_provenance


def test_contract_baseline_and_isolated_research_profile():
    root = Path(__file__).resolve().parents[1]
    rust = root / "apps/desktop/src-tauri/src"
    live = json.loads((root / "contracts/live/methods.json").read_text(encoding="utf-8"))
    methods = {row["method"] for row in live["methods"]}
    assert len(methods) == 109 and "shutdown" in methods
    assert "mod mcp_research;" in (rust / "lib.rs").read_text(encoding="utf-8")
    profile = (rust / "mcp_research.rs").read_text(encoding="utf-8")
    assert 'RESEARCH_PROFILE: &str = "paper2exec"' in profile
    assert 'RESEARCH_TOOL_NAME: &str = "dataforge_research"' in profile
    assert "dataforge_research" not in (rust / "mcp.rs").read_text(encoding="utf-8")
    tools = json.loads((root / "contracts/mcp/tools.json").read_text(encoding="utf-8"))
    assert len(tools["tools"]) == 17
    assert "dataforge_research" not in [tool["name"] for tool in tools["tools"]]


@pytest.mark.parametrize("empty", [None, {}, build_inference_provenance_lock()])
def test_empty_inference_lock(empty):
    configured = build_inference_provenance_lock(temperature=0)
    for left, right in ((empty, empty), (empty, configured), (configured, empty)):
        result = compare_inference_provenance(left, right)
        assert result["comparable"] is False
        assert result["status"] == "NOT_COMPARABLE"
        assert "incomplete_inference_lock" in result["mismatched_fields"]
    assert compare_inference_provenance(configured, configured)["comparable"]


@pytest.mark.parametrize("train", [None, [], set()])
@pytest.mark.parametrize("dev", [None, [], set()])
def test_empty_split_evidence(train, dev):
    assert check_split_contamination(
        [{"sample_id": "row", "sample_digest": "digest"}], train_sample_digests=train, dev_sample_ids=dev,
    ) == ("CONTAMINATION_UNKNOWN", ["No training digests or dev IDs supplied"])


@pytest.mark.parametrize("values", [[], [0.25]])
def test_insufficient_bootstrap(values):
    result = paired_bootstrap_ci(values)
    assert result["ci_low"] is result["ci_high"] is None
    assert result["status"] == "insufficient_samples"
    assert result["mean_delta"] == (values[0] if values else None)


@pytest.mark.parametrize("values", [[1, 1], [-1, 1, 0]])
def test_sufficient_bootstrap(values):
    result = paired_bootstrap_ci(values)
    assert result["status"] == "ok"
    assert result["ci_low"] <= result["mean_delta"] <= result["ci_high"]


def test_source_and_sample_weighting_reverse_direction():
    run = {"suite_digest": "suite", "split": "held_out", "contamination_status": "CLEAN"}
    before, after = [], []
    for i in range(119):
        row = {"sample_id": str(i), "source_group_id": "large" if i < 100 else str(i)}
        before.append(dict(row, passed=i < 100, score=0.5 if i < 100 else 0))
        after.append(dict(row, passed=i >= 100, score=0 if i < 100 else 0.5))
    args = (run, before, run, after)
    macro = compare_eval_runs(*args, weighting_mode="macro_source", n_resamples=50)
    assert macro == compare_eval_runs(*args, n_resamples=50)
    micro = compare_eval_runs(*args, weighting_mode="micro_sample", n_resamples=50)
    assert macro["weighting_mode"] == "macro_source"
    assert micro["weighting_mode"] == "micro_sample"
    for result, old, new in ((macro, 1 / 20, 19 / 20), (micro, 100 / 119, 19 / 119)):
        assert result["n_clusters"] == 20 and result["n_paired"] == 119
        assert result["baseline_pass_rate"] == result["regression_rate"] == old
        assert result["candidate_pass_rate"] == result["improvement_rate"] == new
        assert result["pass_rate_delta"] == pytest.approx(new - old)
        assert result["bootstrap_pass_rate"]["mean_delta"] == pytest.approx(new - old)
        assert result["bootstrap_score"]["mean_delta"] == pytest.approx((new - old) / 2)
    with pytest.raises(ValueError, match="weighting_mode"):
        compare_eval_runs(*args, weighting_mode="unknown")


def test_suite_cap_round_trip():
    rubric = EvalRubricSpec("id", "Rubric", (EvalRubricRule("json", "json_valid"),))
    rows = tuple({"output": "{}"} for _ in range(MAX_SAMPLES + 1))
    request = EvalSuiteRequest("Suite", rubric, samples=rows[:MAX_SAMPLES])
    full = grade_rubric_suite(request)
    legacy = full.to_dict()
    assert not {"partial_sample_capped", "total_available_samples"} & legacy.keys()
    assert EvalSuiteResult.from_dict(legacy).to_dict() == legacy
    partial = grade_rubric_suite(request, total_available_samples=len(rows))
    payload = partial.to_dict()
    assert payload["sample_count"] == 500
    assert payload["partial_sample_capped"] is True
    assert payload["total_available_samples"] == 501
    assert EvalSuiteResult.from_dict(payload) == partial


def test_sandbox_hashes_captured_bytes(tmp_path):
    stdout, stderr = b"out\xff\xfe", b"\xff\xfeerr"
    code = f"import os; os.write(1, bytes({list(stdout)})); os.write(2, bytes({list(stderr)}))"
    command = (sys.executable, "-I", "-c", code)
    root = tmp_path.resolve()
    rule = ToolCapabilityRule("demo", (command,), (root,), (root,))
    token = AgentTokenScope("tool_enabled", "fixture", allowed_tools=("demo",))
    result = SandboxedToolRunner(root, (rule,)).run("demo", token, command[1:])
    assert result["exit_code"] == 0
    for stream, raw in (("stdout", stdout), ("stderr", stderr)):
        assert result[stream] == raw.decode(errors="ignore")
        assert result[f"{stream}_byte_len"] == len(raw)
        assert result[f"{stream}_sha256"] == hashlib.sha256(raw).hexdigest()
        assert result[f"{stream}_sha256"] != hashlib.sha256(result[stream].encode()).hexdigest()


@pytest.mark.parametrize("raw", [
    b'"\xff\xfe"', b'{"nested":{"a":1,"a":2}}', b"NaN", b"[Infinity]", b"-Infinity",
    b"{} garbage", b"{} []", b"",
])
def test_strict_stdout_rejects_invalid_input(raw):
    with pytest.raises(ValueError):
        parse_strict_json_stdout(raw)


def test_strict_stdout_accepts_one_value():
    assert parse_strict_json_stdout(b' \t{"ok":[true,null]}\r\n') == {"ok": [True, None]}
