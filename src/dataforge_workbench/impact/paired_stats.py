"""Paired evaluation statistics and release comparison status."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping
from statistics import mean
from sys import float_info

from dataforge_workbench.impact.eval_contract import (
    SCORE_SOURCES,
    _digest,
    _finite_score,
    redact_provenance,
    score_source_for_tier,
)

_MAX_REPORTED_SAMPLE_IDS = 100
_MAX_PREVIEW_CHARS = 500


def _resolve_run_score_source(run) -> str:
    tier = _field(run, "verification_tier")
    if tier == "REPORT_ONLY_UNVERIFIED":
        return "user_imported"
    explicit = _field(run, "score_source")
    if explicit is None:
        explicit = _field(_field(run, "metadata"), "score_source")
    if isinstance(explicit, str) and explicit in SCORE_SOURCES:
        return explicit
    return score_source_for_tier(tier if isinstance(tier, str) else None)


def _preview_text(sample, key: str) -> str:
    value = _field(sample, key)
    if value is None:
        value = _field(_field(sample, "metadata"), key)
    if not isinstance(value, str) or not value:
        return ""
    cleaned = redact_provenance(value)
    return cleaned if len(cleaned) <= _MAX_PREVIEW_CHARS else cleaned[:_MAX_PREVIEW_CHARS] + "…"


def mcnemar_exact_test(n01: int, n10: int) -> dict:
    """Compute the two-sided exact binomial test on discordant pairs."""
    if any(type(value) is not int or value < 0 for value in (n01, n10)):
        raise ValueError("Discordant counts must be non-negative integers")
    n = n01 + n10
    tail = min(n01, n10)
    if n == 0:
        p_value = 1.0
    elif n <= 1000:
        p_value = 2 * sum(math.comb(n, k) for k in range(tail + 1)) / (1 << n)
    else:
        total = math.lgamma(n + 1)
        largest = total - math.lgamma(tail + 1) - math.lgamma(n - tail + 1)
        scaled_tail = math.fsum(
            math.exp(total - math.lgamma(k + 1) - math.lgamma(n - k + 1) - largest)
            for k in range(tail + 1)
        )
        p_value = math.exp(largest + math.log(2 * scaled_tail) - n * math.log(2))
        if abs(n01 - n10) <= 1:
            p_value = 1.0
    return {
        "n01": n01,
        "n10": n10,
        "p_value": min(1.0, max(0.0, p_value)),
        "chi2_corrected": (abs(n01 - n10) - 1) ** 2 / n if n else 0.0,
    }


def _quantile(sorted_values: list[float], quantile: float) -> float:
    index = (len(sorted_values) - 1) * quantile
    lower = int(index)
    fraction = index - lower
    upper = min(lower + 1, len(sorted_values) - 1)
    return (1 - fraction) * sorted_values[lower] + fraction * sorted_values[upper]


def paired_bootstrap_ci(deltas, *, n_resamples=2000, alpha=0.05, seed=0) -> dict:
    """Return a percentile interval by resampling whole paired deltas."""
    alpha = _finite_score(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    values = [_finite_score(value, "delta") for value in deltas]
    avg = mean(values) if values else None
    sufficient = len(values) >= 2
    low = high = avg if sufficient else None
    if sufficient and min(values) != max(values):
        rng = random.Random(seed)
        size = len(values)
        if max(map(abs, values)) <= float_info.max / size:
            means = sorted(math.fsum(rng.choices(values, k=size)) / size for _ in range(n_resamples))
        else:
            means = sorted(mean(rng.choices(values, k=size)) for _ in range(n_resamples))
        low = _quantile(means, alpha / 2)
        high = _quantile(means, 1 - alpha / 2)
    return {
        "mean_delta": avg, "ci_low": low, "ci_high": high, "alpha": alpha, "n_resamples": n_resamples,
        "status": "ok" if sufficient else "insufficient_samples",
    }


def _field(obj, key: str, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _metric(row, key, default=None):
    for obj in (row, _field(row, "metrics"), _field(row, "metadata"), _field(row, "summary")):
        value = _field(obj, key)
        if value is not None:
            return value
    return default


def _best_of_n(row):
    return bool(_metric(row, "best_of_n")) or _metric(row, "aggregation_mode") == "best_of_n" or bool(
        _metric(row, "best_of_n_detected")
    )


def _trials(row):
    trials = _metric(row, "trial_metrics", _metric(row, "runs"))
    if trials is None:
        return None
    if not isinstance(trials, (list, tuple)):
        raise TypeError("Expected a list of trials")
    return [t for t in trials if isinstance(t, Mapping) and t.get("valid") is not False
            and str(t.get("status", "")).lower() not in ("failed", "error", "cancelled", "invalid")]


def _trial_score(row, metric_name=None):
    trials = _trials(row)
    if trials is None:
        return None
    scores = []
    for trial in trials:
        score = _metric(trial, "score")
        if score is None and metric_name:
            score = _metric(trial, metric_name)
        if score is None and type(_metric(trial, "passed")) is bool:
            score = int(_metric(trial, "passed"))
        if score is not None:
            scores.append(_finite_score(score))
    return mean(scores) if scores else None


_SPEED = ("ttft_ms", "prefill_tok_per_s", "decode_tok_per_s")


def _measurements(rows):
    """Apply token eligibility before averaging, never using a selected parent speed."""
    values = defaultdict(list)
    zero = 0
    has_speed = False
    result = {}
    for row in rows:
        trials = _trials(row)
        if trials is not None:
            result["aggregation_mode"] = "all_trials_mean"
            if not trials:
                result["no_valid_trials"] = True
        if _best_of_n(row):
            result["best_of_n_detected"] = True
        for trial in [row] if trials is None else trials:
            tokens = _metric(trial, "output_tokens")
            if tokens is None:
                tokens = _metric(trial, "generated_tokens", _metric(trial, "token_count"))
            if tokens is not None and (type(tokens) is not int or tokens < 0):
                raise ValueError("Output token count must be a non-negative integer")
            zero += tokens == 0
            for key in _SPEED:
                value = _metric(trial, key)
                if value is None:
                    continue
                has_speed = True
                if key == "ttft_ms" and tokens == 0:
                    continue
                if key == "decode_tok_per_s" and tokens is not None and tokens <= 1:
                    continue
                values[key].append(_finite_score(value, key))
    if has_speed or zero:
        result["zero_token_count"] = zero
        result.update({key: mean(values[key]) if values[key] else None for key in _SPEED})
    return result


def _coverage_ratio(row):
    expected = _metric(row, "expected_samples")
    completed = _metric(row, "completed_samples")
    if expected is None and completed is None:
        return _metric(row, "coverage_ratio")
    if type(expected) is int and type(completed) is int and 0 <= completed <= expected and expected > 0:
        return completed / expected
    return None


def _index_samples(samples) -> dict:
    indexed = {}
    for sample in samples:
        sample_id = _field(sample, "sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in indexed:
            raise ValueError("Paired evaluation requires unique, non-empty sample IDs")
        passed = _field(sample, "passed")
        score = _trial_score(sample, _metric(sample, "trial_metric_name"))
        if score is not None:
            passed = score >= _finite_score(_metric(sample, "trial_pass_threshold", 0.5))
        if type(passed) is not bool:
            raise ValueError("sample passed must be a boolean")
        if score is None:
            score = _finite_score(_metric(sample, "score", int(passed)))
        group = _metric(sample, "source_group_id")
        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ValueError("Invalid source_group_id")
        indexed[sample_id] = passed, score, group
    return indexed


def _run_metrics(run, rows, *, ingest=False):
    result = _measurements(rows)
    trials = _trials(run)
    if trials is not None:
        result.update(_measurements([run]))
        for key in ("score", "pass_rate", "overall_score"):
            values = [_finite_score(value, key) for t in trials if (value := _metric(t, key)) is not None]
            if values:
                result[key] = mean(values)
    elif not ingest and _metric(run, "aggregation_mode") == "all_trials_mean" and not result.get("aggregation_mode"):
        # Stored run-level trials were reduced during ingest.
        for key in (*_SPEED, "zero_token_count", "score", "pass_rate", "overall_score", "aggregation_mode"):
            if (value := _metric(run, key)) is not None:
                result[key] = value
    if _metric(run, "no_valid_trials"):
        result["no_valid_trials"] = True
    if _best_of_n(run):
        result["best_of_n_detected"] = True
    expected = _metric(run, "expected_samples")
    completed = _metric(run, "completed_samples", len(rows))
    if expected is not None:
        result.update(expected_samples=expected, completed_samples=completed)
        result["coverage_ratio"] = _coverage_ratio(result)
    return result


def _comparison_status(
    baseline, candidate, *, n_paired, unmatched, current_candidate_digest, current_lora_scale,
    release_artifact, min_samples,
) -> tuple[str, list[str]]:
    reasons = []
    suite_digest = _field(baseline, "suite_digest")
    if not suite_digest or suite_digest != _field(candidate, "suite_digest"):
        reasons.append("Suite digests are missing or differ")
    if not n_paired:
        reasons.append("No paired samples")
    if unmatched:
        reasons.append("Unmatched samples are present")
    split = _field(baseline, "split", "unknown")
    candidate_split = _field(candidate, "split", "unknown")
    if split != candidate_split:
        reasons.append("Evaluation splits differ")
    if "dev" in (split, candidate_split):
        reasons.append("Dev samples are ineligible for release comparison")
    candidate_digest = _field(candidate, "artifact_digest")
    if release_artifact is not None:
        release_digest = release_artifact if isinstance(release_artifact, str) else _field(
            release_artifact, "digest", _field(release_artifact, "artifact_digest"),
        )
        if not release_digest or release_digest != candidate_digest:
            reasons.append("Release artifact digest differs from the evaluated candidate")
    if reasons:
        return "NOT_COMPARABLE", reasons

    if _field(candidate, "stale") or _field(candidate, "is_stale") or _field(candidate, "status") == "STALE":
        reasons.append("Candidate evaluation is marked stale")
    if current_candidate_digest is not None and current_candidate_digest != candidate_digest:
        reasons.append("Candidate artifact digest changed after evaluation")
    if current_lora_scale is not None and current_lora_scale != _field(candidate, "lora_scale"):
        reasons.append("Candidate LoRA scale changed after evaluation")
    if reasons:
        return "STALE", reasons

    for role, run in (("Baseline", baseline), ("Candidate", candidate)):
        if _field(run, "contamination_status") != "CLEAN":
            reasons.append(f"{role} evaluation has no clean contamination result")
        verified = _field(run, "verified_clean_provenance") is True or _field(
            _field(run, "provenance"), "verified_clean_provenance",
        ) is True
        if _field(run, "verification_tier") == "REPORT_ONLY_UNVERIFIED" and not verified:
            reasons.append(f"{role} report has no verified clean provenance")
    if reasons:
        return "CONTAMINATION_UNKNOWN", reasons
    if n_paired < min_samples:
        return "INCONCLUSIVE", [f"Only {n_paired} paired samples, need at least {min_samples}"]
    return "COMPARABLE", []


def compare_eval_runs(
    baseline_run, baseline_samples, candidate_run, candidate_samples, *, current_candidate_digest=None,
    current_lora_scale=None, release_artifact=None, min_samples=20, min_discordant=5, alpha=0.05, n_resamples=2000,
    aa_noise_band: float | None = None, min_coverage_ratio: float | None = None,
    weighting_mode: str = "macro_source",
) -> dict:
    """Weight sources or samples equally while retaining the independent source count."""
    if weighting_mode not in ("macro_source", "micro_sample"):
        raise ValueError("weighting_mode must be macro_source or micro_sample")
    if any(type(value) is not int or value < 0 for value in (min_samples, min_discordant)):
        raise ValueError("Comparison thresholds must be non-negative integers")
    if aa_noise_band is not None and _finite_score(aa_noise_band, "aa_noise_band") < 0:
        raise ValueError("aa_noise_band must be non-negative")
    if min_coverage_ratio is not None and not 0 <= _finite_score(min_coverage_ratio, "min_coverage_ratio") <= 1:
        raise ValueError("min_coverage_ratio must be between zero and one")
    baseline_samples, candidate_samples = list(baseline_samples), list(candidate_samples)
    baseline = _index_samples(baseline_samples)
    candidate = _index_samples(candidate_samples)
    baseline_raw = {_field(sample, "sample_id"): sample for sample in baseline_samples}
    candidate_raw = {_field(sample, "sample_id"): sample for sample in candidate_samples}
    paired = sorted(baseline.keys() & candidate.keys())
    unmatched_baseline = sorted(baseline.keys() - candidate.keys())
    unmatched_candidate = sorted(candidate.keys() - baseline.keys())
    unchecked_ids = sorted({*unmatched_baseline, *unmatched_candidate})[:_MAX_REPORTED_SAMPLE_IDS]
    count = len(paired)
    unmatched_baseline_count = len(unmatched_baseline)
    unmatched_candidate_count = len(unmatched_candidate)
    pass_to_pass = fail_to_pass = pass_to_fail = fail_to_fail = 0
    groups = defaultdict(list)
    regressions, improvements = [], []
    for sample_id in paired:
        baseline_pass, baseline_score, left = baseline[sample_id]
        candidate_pass, candidate_score, right = candidate[sample_id]
        if left and right and left != right:
            raise ValueError("Conflicting source_group_id for paired sample")
        key = ("group", left or right) if left or right else ("sample", sample_id)
        groups[key].append((baseline_pass, candidate_pass, candidate_score - baseline_score))
        if baseline_pass and candidate_pass:
            pass_to_pass += 1
        elif baseline_pass:
            pass_to_fail += 1
            if len(regressions) < _MAX_REPORTED_SAMPLE_IDS:
                regressions.append(sample_id)
        elif candidate_pass:
            fail_to_pass += 1
            if len(improvements) < _MAX_REPORTED_SAMPLE_IDS:
                improvements.append(sample_id)
        else:
            fail_to_fail += 1

    # Keep the source-level minimum and McNemar votes even for sample-weighted means.
    pass_deltas, score_deltas = [], []
    baseline_rates, candidate_rates, regression_rates, improvement_rates = [], [], [], []
    for group in groups.values():
        size = len(group)
        old = sum(b for b, _, _ in group)
        new = sum(c for _, c, _ in group)
        baseline_rates.append(old / size)
        candidate_rates.append(new / size)
        regression_rates.append(sum(b and not c for b, c, _ in group) / size)
        improvement_rates.append(sum(c and not b for b, c, _ in group) / size)
        pass_deltas.append((new - old) / size)
        score_deltas.append(mean(delta for _, _, delta in group))
    wins = sum(delta > 0 for delta in pass_deltas)
    losses = sum(delta < 0 for delta in pass_deltas)
    if weighting_mode == "micro_sample":
        baseline_rates = [int(baseline[key][0]) for key in paired]
        candidate_rates = [int(candidate[key][0]) for key in paired]
        pass_deltas = [new - old for old, new in zip(baseline_rates, candidate_rates)]
        score_deltas = [candidate[key][1] - baseline[key][1] for key in paired]
        regression_rates = [int(delta < 0) for delta in pass_deltas]
        improvement_rates = [int(delta > 0) for delta in pass_deltas]
    status, reasons = _comparison_status(
        baseline_run, candidate_run, n_paired=len(groups), unmatched=unmatched_baseline_count + unmatched_candidate_count,
        current_candidate_digest=current_candidate_digest, current_lora_scale=current_lora_scale,
        release_artifact=release_artifact, min_samples=min_samples,
    )

    before = _run_metrics(baseline_run, baseline_samples)
    after = _run_metrics(candidate_run, candidate_samples)
    evidence = {"n_clusters": len(groups)}
    if aa_noise_band is not None:
        evidence["aa_noise_band"] = aa_noise_band
    if before or after:
        evidence.update(baseline_metrics=before, candidate_metrics=after)
    if any("aggregation_mode" in side for side in (before, after)):
        evidence["aggregation_mode"] = "all_trials_mean"
    for flag, reason in (("best_of_n_detected", "BEST_OF_N_DETECTED"), ("no_valid_trials", "NO_VALID_TRIALS")):
        if before.get(flag) or after.get(flag):
            evidence[flag] = True
            reasons.append(reason)
    ratios = [side.get("coverage_ratio") for side in (before, after)]
    if all(ratio is not None for ratio in ratios):
        evidence["coverage_ratio"] = min(ratios)
    if min_coverage_ratio is not None and evidence.get("coverage_ratio", -1) < min_coverage_ratio:
        reasons.append("INSUFFICIENT_COVERAGE")
    if reasons and status == "COMPARABLE":
        status = "INCONCLUSIVE"
    if status == "COMPARABLE":
        speeds = {key: after[key] - before[key] for key in _SPEED
                  if before.get(key) is not None and after.get(key) is not None}
        if speeds:
            evidence["speed_delta"] = speeds

    baseline_source = _resolve_run_score_source(baseline_run)
    candidate_source = _resolve_run_score_source(candidate_run)
    if "user_imported" in (baseline_source, candidate_source):
        effective_source = "user_imported"
    elif "machine_run" in (baseline_source, candidate_source):
        effective_source = "machine_run"
    else:
        effective_source = "live_eval"
    score_provenance = {
        "baseline": baseline_source,
        "candidate": candidate_source,
        "effective": effective_source,
        "verified_live": effective_source in ("live_eval", "machine_run"),
    }

    sample_details = {}
    for bucket_name, ids in (
        ("regressed", regressions),
        ("fixed", improvements),
        ("unchecked", unchecked_ids),
    ):
        for sample_id in ids:
            base_row = baseline_raw.get(sample_id)
            cand_row = candidate_raw.get(sample_id)
            prompt = _preview_text(cand_row, "prompt") or _preview_text(base_row, "prompt")
            detail = {
                "sample_id": sample_id,
                "bucket": bucket_name,
                "prompt": prompt,
                "baseline_output": _preview_text(base_row, "output") if base_row is not None else "",
                "candidate_output": _preview_text(cand_row, "output") if cand_row is not None else "",
                "baseline_passed": baseline[sample_id][0] if sample_id in baseline else None,
                "candidate_passed": candidate[sample_id][0] if sample_id in candidate else None,
            }
            if bucket_name == "unchecked":
                detail["missing_side"] = "candidate" if sample_id in baseline else "baseline"
            sample_details[sample_id] = detail

    baseline_eval_id = _field(baseline_run, "eval_id")
    candidate_eval_id = _field(candidate_run, "eval_id")
    seed = int(_digest([baseline_eval_id, candidate_eval_id]), 16)
    n_discordant = wins + losses
    return {
        **evidence,
        "weighting_mode": weighting_mode,
        "status": status,
        "status_reasons": reasons,
        "score_source": effective_source,
        "score_provenance": score_provenance,
        "baseline_eval_id": baseline_eval_id,
        "candidate_eval_id": candidate_eval_id,
        "n_paired": count,
        "unmatched_baseline_count": unmatched_baseline_count,
        "unmatched_candidate_count": unmatched_candidate_count,
        "matrix": {
            "pass_to_pass": pass_to_pass, "fail_to_pass": fail_to_pass,
            "pass_to_fail": pass_to_fail, "fail_to_fail": fail_to_fail,
        },
        "summary_counts": {
            "fixed": fail_to_pass,
            "regressed": pass_to_fail,
            "unchecked": unmatched_baseline_count + unmatched_candidate_count,
        },
        "baseline_pass_rate": mean(baseline_rates) if count else None,
        "candidate_pass_rate": mean(candidate_rates) if count else None,
        "pass_rate_delta": mean(pass_deltas) if count else None,
        "regression_rate": mean(regression_rates) if count else None,
        "improvement_rate": mean(improvement_rates) if count else None,
        "n_discordant": n_discordant,
        "insufficient_discordant": n_discordant < min_discordant,
        "mcnemar": mcnemar_exact_test(wins, losses),
        "bootstrap_pass_rate": paired_bootstrap_ci(pass_deltas, seed=seed, n_resamples=n_resamples, alpha=alpha),
        "bootstrap_score": paired_bootstrap_ci(score_deltas, seed=seed, n_resamples=n_resamples, alpha=alpha),
        "regression_sample_ids": regressions,
        "improvement_sample_ids": improvements,
        "unchecked_sample_ids": unchecked_ids,
        "sample_details": sample_details,
    }
