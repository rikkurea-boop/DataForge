"""Grade synthetic offline responses and calibrate a clustered comparison."""

import json
from pathlib import Path

from dataforge_workbench.impact import (
    ImpactGatePolicy,
    compare_eval_runs,
    evaluate_impact_gate,
)
from dataforge_workbench.studio.eval_lab import (
    EvalRubricRule,
    EvalRubricSpec,
    EvalSuiteRequest,
    grade_rubric_suite,
)
from dataforge_workbench.studio.models import stable_digest

HERE = Path(__file__).resolve().parent


def run():
    spec = json.loads((HERE / "rubric.json").read_text(encoding="utf-8"))
    rules = tuple(EvalRubricRule(**rule) for rule in spec.pop("rules"))
    rubric = EvalRubricSpec(**spec, rules=rules)
    rows = [json.loads(line) for line in (HERE / "baseline.jsonl").read_text(encoding="utf-8").splitlines()]
    outputs = json.loads((HERE / "outputs.json").read_text(encoding="utf-8"))
    groups = {row["sample_id"]: row["source_group_id"] for row in rows}
    inputs = [{k: v for k, v in row.items() if k not in ("output", "output_status")} for row in rows]
    metadata = {
        "suite_digest": stable_digest("suite", [rubric.to_dict(), inputs]),
        "split": "held_out",
        "contamination_status": "CONTAMINATION_UNKNOWN",
        "verification_tier": "REPORT_ONLY_UNVERIFIED",
    }

    def grade(overrides):
        samples = tuple({**row, "output": overrides.get(row["sample_id"], row["output"])} for row in rows)
        return grade_rubric_suite(EvalSuiteRequest("Weather", rubric, samples=samples))

    def paired(result):
        return [{"sample_id": s.sample_id, "passed": s.passed, "score": s.score,
                 "source_group_id": groups[s.sample_id]} for s in result.samples]

    baseline = grade({})
    policy = ImpactGatePolicy(min_samples=6, require_stat_sig_improvement=True,
                              allow_report_only=True, allow_contamination_unknown=True,
                              require_exact_release_artifact=False)

    def compare(label, band=None):
        return compare_eval_runs(
            dict(metadata, eval_id="baseline"), paired(baseline),
            dict(metadata, eval_id=label), paired(grade(outputs[label])),
            min_samples=policy.min_samples, aa_noise_band=band,
        )

    repeat = compare("repeat")
    comparison = compare("candidate", abs(repeat["pass_rate_delta"]))
    gate = evaluate_impact_gate(comparison, policy=policy)
    report = baseline.to_dict()
    report.pop("created_at", None)  # Keep repeated JSON output identical.
    return {"baseline": report, "repeat": repeat, "comparison": comparison, "gate": gate}


if __name__ == "__main__":
    # Keep stdout ASCII-safe for Windows cp1252 pipes.
    print(json.dumps(run(), ensure_ascii=True, indent=2))
