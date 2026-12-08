import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "examples" / "case_studies"


def _check_report(paths, verdict, status):
    report = json.loads(Path(paths["json_path"]).read_text(encoding="utf-8"))
    html = Path(paths["html_path"]).read_text(encoding="utf-8")
    assert report["schema"] == "dataforge.impact.report.v1"
    assert report["gate"]["verdict"] == verdict
    assert report["comparison"]["status"] == status
    assert "Content-Security-Policy" in html and "Paired 2×2 Matrix" in html
    return report


@pytest.mark.parametrize(("case", "exit_code", "verdict"), [
    ("01_unsloth_regression_check", 1, "FAIL"),
    ("02_vietnamese_adapter_retention", 0, "PASS"),
    ("03_gguf_release_artifact_gate", 0, "PASS"),
])
def test_case_study_cli_output_and_reports(tmp_path, case, exit_code, verdict):
    result = subprocess.run(
        [sys.executable, str(CASES / case / "run_case_study.py"), "--output-dir", str(tmp_path)],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True, check=False,
    )
    assert result.returncode == exit_code, (result.stdout, result.stderr)
    summary = json.loads(result.stdout)
    assert (summary["gate"]["verdict"], summary["gate"]["exit_code"]) == (verdict, exit_code)
    report = _check_report(summary, verdict, "COMPARABLE")
    assert (tmp_path / "workspace" / "studio" / "impact.sqlite").is_file()
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
    if case.startswith("01_"):
        cmp = summary["comparison"]
        assert cmp["candidate_pass_rate"] > cmp["baseline_pass_rate"]
        assert cmp["matrix"]["pass_to_fail"] == 2
    elif case.startswith("02_"):
        assert summary["stale_gate"]["exit_code"] == 2
        _check_report(summary["stale_report"], "INCONCLUSIVE", "STALE")
        assert report["candidate_artifact"]["lora_scale"] == 0.75
        assert "tiếng Việt" in (tmp_path / "adapter-vi-075.jsonl").read_text(encoding="utf-8")
    else:
        blocked = _check_report(summary["blocked_report"], "FAIL", "NOT_COMPARABLE")
        assert blocked["gate"]["reasons"][0].startswith("release_artifact_mismatch:")
        assert summary["gate"]["release_artifact_verified"] is True
        assert report["candidate_artifact"]["content_digest"] == hashlib.sha256((tmp_path / "release.gguf").read_bytes()).hexdigest()
