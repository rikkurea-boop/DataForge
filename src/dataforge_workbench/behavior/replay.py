"""Replay in capture order against saved outputs or an explicit inference callable."""

from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from dataforge_workbench.studio.eval_lab import (
    EvalRubricSpec,
    EvalSuiteRequest,
    grade_rubric_suite,
)

from .models import BehaviorCase
from .store import BehaviorStore

REPLAY_MODES = ("saved_answer_diff", "model_rerun")
DEFAULT_MIN_HOLDOUT_CASES = 3


def _rubric(raw: Any) -> EvalRubricSpec:
    if isinstance(raw, EvalRubricSpec):
        return raw
    if not isinstance(raw, dict):
        raise TypeError("Replay requires a rubric or a stored expected rule for every case")
    spec = raw if "rules" in raw else {"rules": [raw]}
    if not isinstance(spec["rules"], list) or not all(isinstance(r, dict) for r in spec["rules"]):
        raise ValueError("Invalid rubric rules")
    rules = [{"rule_id": f"rule-{i}", **rule} for i, rule in enumerate(spec["rules"])]
    return EvalRubricSpec.from_dict({"rubric_id": "behavior", "name": "Behavior", **spec, "rules": rules})


def _is_trivial_fallback_rubric(spec: EvalRubricSpec) -> bool:
    return bool(spec.rules) and all(
        rule.kind == "min_length" and (rule.threshold is None or rule.threshold <= 1)
        for rule in spec.rules
    )


def _normalize_model_id(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("model_id must be a string or None")
    cleaned = value.strip()
    return cleaned or None


def _grade(case: BehaviorCase, output: str, rubric: EvalRubricSpec):
    sample = {"sample_id": case.case_id, "prompt": case.prompt, "output": output}
    if case.corrected_output and case.status == "approved":
        sample["reference"] = case.corrected_output
    return grade_rubric_suite(EvalSuiteRequest("Behavior", rubric, samples=(sample,))).samples[0]


def _summarize(
    rows: list[dict[str, Any]],
    *,
    replay_mode: str,
    same_model_verified: bool,
) -> dict[str, Any]:
    counts = Counter(row["outcome"] for row in rows)
    total = len(rows)
    not_scored = counts["not_scored"]
    scored_total = total - not_scored
    verified_ai_fixed_count = (
        counts["fixed"] if replay_mode == "model_rerun" and same_model_verified else 0
    )
    saved_answer_fixed_count = counts["fixed"] if replay_mode == "saved_answer_diff" else 0
    summary: dict[str, Any] = {
        k: counts[k] for k in ("fixed", "still_failing", "regressed", "still_passing", "not_scored")
    }
    summary.update(
        total=total,
        scored_total=scored_total,
        replay_mode=replay_mode,
        verified_ai_fixed_count=verified_ai_fixed_count,
        saved_answer_fixed_count=saved_answer_fixed_count,
        baseline_pass_rate=(
            (counts["still_passing"] + counts["regressed"]) / scored_total if scored_total else None
        ),
        candidate_pass_rate=(
            (counts["still_passing"] + counts["fixed"]) / scored_total if scored_total else None
        ),
    )
    return summary


def _values_equal(before: Any, after: Any) -> bool:
    if (before is None and after == "") or (after is None and before == ""):
        return True
    return before == after


def _diagnose(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    def compare(before: Any, after: Any) -> dict[str, Any]:
        return {"baseline": before, "candidate": after, "changed": not _values_equal(before, after)}

    dimensions = {
        "prompt": "system_prompt",
        "chat_template": "chat_template",
        "missing_context": "context",
        "tool_config": "tools",
    }
    all_keys = sorted(set(baseline) | set(candidate))
    return {
        "checked_dimensions": {
            dim: compare(baseline.get(key, baseline.get(dim)), candidate.get(key, candidate.get(dim)))
            for dim, key in dimensions.items()
        },
        "config_diff": {
            key: {"baseline": baseline.get(key), "candidate": candidate.get(key)}
            for key in all_keys
            if not _values_equal(baseline.get(key), candidate.get(key))
        },
    }


def _recommend(
    summary: dict[str, Any] | None,
    *,
    replay_mode: str,
    config_diff: dict[str, Any],
    same_model_verified: bool,
    dev_summary: dict[str, Any] | None,
    holdout_summary: dict[str, Any] | None,
    min_holdout_cases: int,
) -> dict[str, Any]:
    if replay_mode == "saved_answer_diff":
        return {
            "action": "saved_diff_only",
            "suggest_training": False,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": 0,
            "reason": (
                "Saved answer comparison only; no model re-run was executed, "
                "so AI improvement is not confirmed and no config change is recommended."
            ),
        }

    verified_ai_fixed = summary["verified_ai_fixed_count"] if summary else 0
    if not summary:
        return {
            "action": "insufficient_evidence",
            "suggest_training": False,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": 0,
            "reason": "No replay summary available. Review cases before deciding.",
        }

    if summary["still_failing"] > 0 or summary["regressed"] > 0:
        return {
            "action": "consider_training",
            "suggest_training": True,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": verified_ai_fixed,
            "reason": "Failures or regressions remain after model re-run; review before training.",
        }

    if not config_diff:
        return {
            "action": "insufficient_evidence",
            "suggest_training": False,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": verified_ai_fixed,
            "reason": "Configuration is unchanged (config_diff is empty); cannot recommend keeping a config fix.",
        }

    if not same_model_verified:
        return {
            "action": "insufficient_evidence",
            "suggest_training": False,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": 0,
            "reason": "Baseline and candidate must share the same verified model_id before recommending a config fix.",
        }

    if dev_summary is None or dev_summary["not_scored"] > 0 or (
        holdout_summary is not None and holdout_summary["not_scored"] > 0
    ):
        return {
            "action": "insufficient_evidence",
            "suggest_training": False,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": verified_ai_fixed,
            "reason": "Some cases lack scoring rules (not_scored); add per-case rules before recommending a config fix.",
        }

    if dev_summary["fixed"] == 0:
        return {
            "action": "consider_training",
            "suggest_training": True,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": 0,
            "reason": "No failing dev cases were fixed by the config change. Review coverage before deciding.",
        }

    if holdout_summary is None or holdout_summary["scored_total"] < min_holdout_cases:
        return {
            "action": "insufficient_evidence",
            "suggest_training": False,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": verified_ai_fixed,
            "reason": (
                f"At least {min_holdout_cases} scored holdout cases are required "
                "before recommending keeping a config change."
            ),
        }

    if holdout_summary["still_failing"] > 0 or holdout_summary["regressed"] > 0:
        return {
            "action": "consider_training",
            "suggest_training": True,
            "recommend_keep_config": False,
            "verified_ai_fixed_count": verified_ai_fixed,
            "reason": "Holdout cases still fail or regressed after the config change; review before training.",
        }

    return {
        "action": "config_fix_sufficient",
        "suggest_training": False,
        "recommend_keep_config": True,
        "verified_ai_fixed_count": verified_ai_fixed,
        "reason": (
            "Verified model re-run on the same model_id with a non-empty config_diff "
            "resolved dev failures with sufficient holdout coverage and no regressions."
        ),
    }


def replay_cases(
    store: BehaviorStore,
    candidate_outputs: Mapping[str, str] | None = None,
    *,
    adapter: Callable[[str, dict[str, Any]], str] | None = None,
    baseline_config: dict | None = None,
    candidate_config: dict | None = None,
    rubric: EvalRubricSpec | dict | None = None,
    split: str = "dev",
    include_holdout: bool = False,
    replay_mode: str | None = None,
    model_id: str | None = None,
    baseline_model_id: str | None = None,
    candidate_model_id: str | None = None,
    min_holdout_cases: int = DEFAULT_MIN_HOLDOUT_CASES,
) -> dict:
    if split not in ("dev", "train", "holdout", "all"):
        raise ValueError("Invalid replay split")
    if split == "all" and not include_holdout:
        raise ValueError("Explicit include_holdout=True is required to replay all splits")
    if not isinstance(min_holdout_cases, int) or isinstance(min_holdout_cases, bool) or min_holdout_cases < 1:
        raise ValueError("min_holdout_cases must be a positive integer")
    if split == "holdout":
        cases = store.list_cases(split="holdout")
    elif include_holdout:
        cases = store.list_cases()
    else:
        cases = store.list_cases(split="train")
    if not cases:
        raise ValueError("No cases to replay")
    if (adapter is None) == (candidate_outputs is None):
        raise ValueError("Supply either an adapter or candidate outputs")

    resolved_mode = replay_mode if replay_mode is not None else (
        "model_rerun" if adapter is not None else "saved_answer_diff"
    )
    if resolved_mode not in REPLAY_MODES:
        raise ValueError("Invalid replay_mode")
    if resolved_mode == "model_rerun" and adapter is None:
        raise ValueError("replay_mode='model_rerun' requires an inference adapter")

    if candidate_outputs is not None and (
        not isinstance(candidate_outputs, Mapping)
        or set(candidate_outputs) != {c.case_id for c in cases}
        or not all(isinstance(output, str) for output in candidate_outputs.values())
    ):
        raise ValueError("Expected one text output per case ID")
    if any(c is not None and not isinstance(c, dict) for c in (baseline_config, candidate_config)):
        raise ValueError("Replay configs must be JSON objects")

    shared_model_id = _normalize_model_id(model_id)
    base_model = _normalize_model_id(baseline_model_id) if baseline_model_id is not None else shared_model_id
    cand_model = _normalize_model_id(candidate_model_id) if candidate_model_id is not None else shared_model_id
    same_model_verified = bool(
        resolved_mode == "model_rerun" and base_model is not None and base_model == cand_model
    )

    baseline = {"temperature": 0, "top_p": 1, **(baseline_config or {})}
    candidate = {**baseline, **(candidate_config or {})}

    suite_rubric = _rubric(rubric) if rubric is not None else None
    any_case_has_own_rule = any(c.expected_rule is not None for c in cases)
    trivial_fallback = suite_rubric is not None and _is_trivial_fallback_rubric(suite_rubric)
    warnings: list[str] = []
    if suite_rubric is not None and any_case_has_own_rule:
        warnings.append("ignored_group_rubric_override")
    if trivial_fallback:
        warnings.append("ignored_trivial_fallback_rubric")
    elif suite_rubric is not None and any_case_has_own_rule and any(c.expected_rule is None for c in cases):
        warnings.append("ignored_group_rubric_in_mixed_batch")

    rows: list[dict[str, Any]] = []
    for case in cases:
        if adapter is not None:
            before = adapter(case.prompt, baseline.copy())
            after = adapter(case.prompt, candidate.copy())
        else:
            before, after = case.bad_output, candidate_outputs[case.case_id]

        spec: EvalRubricSpec | None = None
        rubric_source = "missing"
        if case.expected_rule is not None:
            spec = _rubric(case.expected_rule)
            rubric_source = "case"
        elif suite_rubric is not None and not trivial_fallback and not any_case_has_own_rule:
            spec = suite_rubric
            rubric_source = "explicit_suite"

        if spec is None:
            row: dict[str, Any] = {
                "case_id": case.case_id,
                "split": case.split,
                "outcome": "not_scored",
                "rubric_source": "missing",
                "ai_improvement_verified": False,
                "baseline": {"output": before, "passed": None, "status": "not_scored"},
                "candidate": {"output": after, "passed": None, "status": "not_scored"},
            }
        else:
            old, new = _grade(case, before, spec), _grade(case, after, spec)
            if old.passed:
                outcome = "still_passing" if new.passed else "regressed"
            else:
                outcome = "fixed" if new.passed else "still_failing"
            row = {
                "case_id": case.case_id,
                "split": case.split,
                "outcome": outcome,
                "rubric_source": rubric_source,
                "ai_improvement_verified": bool(outcome == "fixed" and same_model_verified),
                "baseline": {**old.to_dict(), "status": "passed" if old.passed else "failed"},
                "candidate": {**new.to_dict(), "status": "passed" if new.passed else "failed"},
            }
        if resolved_mode == "saved_answer_diff" and case.corrected_output is not None:
            row["matches_saved_correction"] = after.strip() == case.corrected_output.strip()
        rows.append(row)

    dev_rows = [row for row in rows if row["split"] != "holdout"]
    holdout_rows = [row for row in rows if row["split"] == "holdout"]
    dev_summary = (
        _summarize(dev_rows, replay_mode=resolved_mode, same_model_verified=same_model_verified)
        if dev_rows
        else None
    )
    holdout_summary = (
        _summarize(holdout_rows, replay_mode=resolved_mode, same_model_verified=same_model_verified)
        if holdout_rows
        else None
    )
    if split == "holdout":
        summary = holdout_summary
    elif dev_summary is not None:
        summary = dev_summary
    else:
        summary = holdout_summary

    diagnosis = _diagnose(baseline, candidate)
    recommendation = _recommend(
        summary,
        replay_mode=resolved_mode,
        config_diff=diagnosis["config_diff"],
        same_model_verified=same_model_verified,
        dev_summary=dev_summary,
        holdout_summary=holdout_summary,
        min_holdout_cases=min_holdout_cases,
    )
    return {
        "replay_mode": resolved_mode,
        "verified_ai_fixed_count": summary["verified_ai_fixed_count"] if summary else 0,
        "model_verification": {
            "baseline_model_id": base_model,
            "candidate_model_id": cand_model,
            "same_model_verified": same_model_verified,
        },
        "warnings": warnings,
        "config_diagnosis": diagnosis,
        "recommendation": recommendation,
        "cases": rows,
        "summary": summary,
        "dev_summary": dev_summary,
        "holdout_summary": holdout_summary,
        "splits": {
            "dev": dev_summary,
            "holdout": holdout_summary,
        },
    }
