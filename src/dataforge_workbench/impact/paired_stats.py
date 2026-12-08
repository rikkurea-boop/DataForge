"""Paired evaluation statistics and release comparison status."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from statistics import mean
from sys import float_info

from dataforge_workbench.impact.eval_contract import _digest, _finite_score

_MAX_REPORTED_SAMPLE_IDS = 100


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
    low = high = avg
    if values and min(values) != max(values):
        rng = random.Random(seed)
        size = len(values)
        if max(map(abs, values)) <= float_info.max / size:
            means = sorted(math.fsum(rng.choices(values, k=size)) / size for _ in range(n_resamples))
        else:
            means = sorted(mean(rng.choices(values, k=size)) for _ in range(n_resamples))
        low = _quantile(means, alpha / 2)
        high = _quantile(means, 1 - alpha / 2)
    return {"mean_delta": avg, "ci_low": low, "ci_high": high, "alpha": alpha, "n_resamples": n_resamples}


def _field(obj, key: str, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _index_samples(samples) -> dict:
    indexed = {}
    for sample in samples:
        sample_id = _field(sample, "sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in indexed:
            raise ValueError("Paired evaluation requires unique, non-empty sample IDs")
        passed = _field(sample, "passed")
        if type(passed) is not bool:
            raise ValueError("sample passed must be a boolean")
        indexed[sample_id] = passed, _finite_score(_field(sample, "score", int(passed)))
    return indexed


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
) -> dict:
    """Compare matched sample IDs and apply release gates in precedence order."""
    if any(type(value) is not int or value < 0 for value in (min_samples, min_discordant)):
        raise ValueError("Comparison thresholds must be non-negative integers")
    baseline = _index_samples(baseline_samples)
    candidate = _index_samples(candidate_samples)
    paired = sorted(baseline.keys() & candidate.keys())
    count = len(paired)
    unmatched_baseline_count = len(baseline) - count
    unmatched_candidate_count = len(candidate) - count
    status, reasons = _comparison_status(
        baseline_run, candidate_run, n_paired=count, unmatched=unmatched_baseline_count + unmatched_candidate_count,
        current_candidate_digest=current_candidate_digest, current_lora_scale=current_lora_scale,
        release_artifact=release_artifact, min_samples=min_samples,
    )

    pass_to_pass = fail_to_pass = pass_to_fail = fail_to_fail = 0
    pass_deltas, score_deltas = [], []
    regressions, improvements = [], []
    for sample_id in paired:
        baseline_pass, baseline_score = baseline[sample_id]
        candidate_pass, candidate_score = candidate[sample_id]
        pass_deltas.append(int(candidate_pass) - int(baseline_pass))
        score_deltas.append(candidate_score - baseline_score)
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

    baseline_eval_id = _field(baseline_run, "eval_id")
    candidate_eval_id = _field(candidate_run, "eval_id")
    seed = int(_digest([baseline_eval_id, candidate_eval_id]), 16)
    n_discordant = pass_to_fail + fail_to_pass
    return {
        "status": status,
        "status_reasons": reasons,
        "baseline_eval_id": baseline_eval_id,
        "candidate_eval_id": candidate_eval_id,
        "n_paired": count,
        "unmatched_baseline_count": unmatched_baseline_count,
        "unmatched_candidate_count": unmatched_candidate_count,
        "matrix": {
            "pass_to_pass": pass_to_pass, "fail_to_pass": fail_to_pass,
            "pass_to_fail": pass_to_fail, "fail_to_fail": fail_to_fail,
        },
        "baseline_pass_rate": (pass_to_pass + pass_to_fail) / count if count else None,
        "candidate_pass_rate": (pass_to_pass + fail_to_pass) / count if count else None,
        "pass_rate_delta": (fail_to_pass - pass_to_fail) / count if count else None,
        "regression_rate": pass_to_fail / count if count else None,
        "improvement_rate": fail_to_pass / count if count else None,
        "n_discordant": n_discordant,
        "insufficient_discordant": n_discordant < min_discordant,
        "mcnemar": mcnemar_exact_test(fail_to_pass, pass_to_fail),
        "bootstrap_pass_rate": paired_bootstrap_ci(pass_deltas, seed=seed, n_resamples=n_resamples, alpha=alpha),
        "bootstrap_score": paired_bootstrap_ci(score_deltas, seed=seed, n_resamples=n_resamples, alpha=alpha),
        "regression_sample_ids": regressions,
        "improvement_sample_ids": improvements,
    }
