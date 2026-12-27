"""Recheck a Vietnamese evaluation after changing the LoRA scale."""

import json
import runpy
from pathlib import Path

_HELPERS = Path(__file__).resolve().parents[1] / "01_unsloth_regression_check" / "run_case_study.py"
CaseStudy = runpy.run_path(str(_HELPERS))["CaseStudy"]


def main():
    study = CaseStudy(__doc__)
    baseline, adapter = study.models("peft")
    prompt = "Trả lời bằng tiếng Việt cho ví dụ số"
    before = study.ingest("base-vi", baseline, range(18), prompt)
    after = study.ingest("adapter-vi", adapter, range(22), prompt)
    comparison = study.cli("compare", before, after)
    policy = ("--release-artifact-id", adapter, "--allow-report-only")
    study.cli("gate", comparison["comparison_id"], *policy)

    sweep = study.cli("sweep", adapter, "--scales", "0.0,0.5,0.75")
    stale_gate = study.cli("gate", comparison["comparison_id"], *policy, expected=2)
    stale = study.cli("compare", before, after)
    assert stale["status"] == "STALE" and stale_gate["verdict"] == "INCONCLUSIVE"
    stale_report = study.report(stale["comparison_id"], "vietnamese-retention-stale", *policy)

    rerun = study.ingest("adapter-vi-075", adapter, range(23), prompt)
    refreshed = study.cli("compare", before, rerun)
    gate = study.cli("gate", refreshed["comparison_id"], *policy)
    assert gate["verdict"] == "PASS" and refreshed["matrix"]["pass_to_fail"] == 0
    report = study.report(refreshed["comparison_id"], "vietnamese-retention", *policy)
    print(json.dumps({"gate": gate, "stale_gate": stale_gate, "comparison": refreshed,
                      "stale_comparison": stale, "stale_report": stale_report, "sweep": sweep, **report},
                     ensure_ascii=True))  # Keep stdout ASCII-safe for Windows cp1252 pipes.
    return gate["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
