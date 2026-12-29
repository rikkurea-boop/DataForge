"""Apply release policy to paired evaluation and optional X-Ray evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any

from .paired_stats import _best_of_n, _coverage_ratio, _field, _metric, _trials
from .verification_scope import (
    VerificationScopeError,
    attach_verification_scope,
    load_verification_conclusion,
)

IMPACT_GATE_SCHEMA = "dataforge.impact.gate.v1"
_EXIT_CODES = {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and -math.inf < value < math.inf


@dataclass(frozen=True)
class ImpactGatePolicy:
    max_regression_rate: float = 0.02
    max_pass_to_fail: int | None = None
    min_pass_rate: float = 0.0
    min_samples: int = 20
    require_stat_sig_improvement: bool = False
    alpha: float = 0.05
    require_exact_release_artifact: bool = True
    allow_contamination_unknown: bool = False
    allow_report_only: bool = False
    reject_xray_nan_inf: bool = True
    max_relative_weight_delta: float | None = None
    aa_noise_band: float | None = None
    min_coverage_ratio: float | None = None
    max_ppl_delta: float | None = None
    max_kl_divergence: float | None = None

    def __post_init__(self) -> None:
        optional = ("max_relative_weight_delta", "aa_noise_band", "min_coverage_ratio",
                    "max_ppl_delta", "max_kl_divergence")
        for field in ("max_regression_rate", "min_pass_rate", *optional):
            value = getattr(self, field)
            if field in optional and value is None:
                continue
            if not _is_finite_number(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
        if self.min_coverage_ratio is not None and self.min_coverage_ratio > 1:
            raise ValueError("min_coverage_ratio must be at most one")
        for field in ("min_samples", "max_pass_to_fail"):
            value = getattr(self, field)
            if field == "max_pass_to_fail" and value is None:
                continue
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative integer")
        if not _is_finite_number(self.alpha) or not 0 < self.alpha < 1:
            raise ValueError("alpha must be between zero and one")


def _flatten_comparison(comparison: dict[str, Any]) -> dict[str, Any]:
    metrics = comparison.get("metrics")
    return {**metrics, **comparison} if isinstance(metrics, dict) else comparison


def _eval_field(eval_run: Any, key: str) -> Any:
    return _field(eval_run, key, _field(_field(eval_run, "metadata"), key))


def _artifact_digest(artifact: Any) -> str | None:
    if isinstance(artifact, str):
        return artifact or None
    for key in ("content_digest", "artifact_digest", "digest"):
        if isinstance(value := _eval_field(artifact, key), str) and value:
            return value
    return None


def _nonfinite_metric(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(map(_nonfinite_metric, value.values()))
    if isinstance(value, (list, tuple)):
        return any(map(_nonfinite_metric, value))
    return isinstance(value, float) and not math.isfinite(value)


def _xray_failures(xray: dict[str, Any], policy: ImpactGatePolicy) -> list[str]:
    def has_nonfinite_tensors(section: Any) -> bool:
        return any(
            isinstance(count := _field(section, key), (int, float)) and count > 0
            for key in ("nan_tensor_count", "inf_tensor_count")
        )

    failures = []
    if policy.reject_xray_nan_inf and (
        any(map(has_nonfinite_tensors, (xray, xray.get("baseline"), xray.get("candidate"))))
        or _nonfinite_metric(xray.get("tensor_diffs"))
    ):
        failures.append("xray_nan_inf: X-Ray detected non-finite tensor values or metrics")
    relative_delta = xray.get("max_relative_delta")
    if (policy.max_relative_weight_delta is not None and isinstance(relative_delta, (int, float))
            and relative_delta > policy.max_relative_weight_delta):
        failures.append("max_relative_weight_delta_exceeded: X-Ray weight change exceeds policy")
    return failures


def evaluate_impact_gate(
    comparison: dict[str, Any], *, policy: ImpactGatePolicy | None = None,
    xray: dict[str, Any] | None = None, release_artifact: Any = None, candidate_eval: Any = None,
    base_provenance: Mapping[str, Any] | None = None,
    candidate_provenance: Mapping[str, Any] | None = None,
    verification_scope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the verdict and all applicable policy reasons for a comparison."""
    policy = policy or ImpactGatePolicy()
    metrics = _flatten_comparison(comparison)
    failures, inconclusive = [], []

    provenance = {}
    if base_provenance is not None or candidate_provenance is not None:
        from ..studio.eval_provenance import compare_inference_provenance

        provenance = compare_inference_provenance(base_provenance, candidate_provenance)
        if not provenance["comparable"]:
            failures.append("NOT_COMPARABLE: inference provenance mismatch in "
                            + ", ".join(provenance["mismatched_fields"]))

    release_digest = _artifact_digest(release_artifact)
    candidate_digest = _artifact_digest(candidate_eval)
    verified = release_digest is not None and release_digest == candidate_digest
    if release_digest is None:
        if policy.require_exact_release_artifact:
            inconclusive.append("MISSING_RELEASE_ARTIFACT")
    elif not verified and (candidate_digest or policy.require_exact_release_artifact):
        failures.append("release_artifact_mismatch: cannot infer release quality from a different artifact digest")
    if xray is not None:
        failures.extend(_xray_failures(xray, policy))

    status = metrics.get("status")
    contamination = (
        metrics.get("contamination_status"), _field(comparison.get("metrics"), "contamination_status"),
        _eval_field(candidate_eval, "contamination_status"),
    )
    if status == "NOT_COMPARABLE":
        failures.append("not_comparable: evaluations cannot be paired for release")
    if status == "CONTAMINATED" or "CONTAMINATED" in contamination:
        failures.append("contaminated: evaluation overlaps with training or development data")

    if _best_of_n(metrics):
        inconclusive.append("BEST_OF_N_DETECTED")
    if metrics.get("no_valid_trials"):
        inconclusive.append("NO_VALID_TRIALS")
    if "INSUFFICIENT_COVERAGE" in (metrics.get("status_reasons") or []):
        inconclusive.append("INSUFFICIENT_COVERAGE")
    elif policy.min_coverage_ratio is not None:
        ratio = _coverage_ratio(metrics)
        if not _is_finite_number(ratio) or not policy.min_coverage_ratio <= ratio <= 1:
            inconclusive.append("INSUFFICIENT_COVERAGE")

    trials = _trials(metrics)
    if trials is not None:
        # Aggregate comparison-level evidence too. A selected run's CI cannot certify the mean.
        metrics = dict(metrics)
        for key in ("pass_rate_delta", "candidate_pass_rate", "regression_rate"):
            values = [_metric(t, key) for t in trials]
            if values and all(map(_is_finite_number, values)):
                metrics[key] = mean(values)
            else:
                inconclusive.append(f"missing_metric: trial {key}")
        if policy.require_stat_sig_improvement:
            inconclusive.append("missing_metric: paired all-trials significance")

    collateral_failure = False
    policy_output = asdict(policy)
    for name in ("ppl_delta", "kl_divergence"):
        key = f"max_{name}"
        limit = policy_output[key]
        if limit is None:
            del policy_output[key]  # Preserve the original v1 report when disabled.
            continue
        baseline = metrics.get("baseline")
        for source in (metrics, baseline, *(trials or ())):
            value = _metric(source, name) if source is not None else None
            if value is None:
                continue
            if not _is_finite_number(value):
                inconclusive.append(f"invalid_metric: {name}")
            elif value > limit:
                failures.append(f"COLLATERAL_DAMAGE_EXCEEDED: {name} {value} exceeds {limit}")
                collateral_failure = True
                break

    matrix = metrics.get("matrix")
    checks = [
        ("regression_rate", metrics.get("regression_rate"), policy.max_regression_rate, False),
        ("candidate_pass_rate", metrics.get("candidate_pass_rate"), policy.min_pass_rate, True),
    ]
    if policy.max_pass_to_fail is not None:
        checks.append(("pass_to_fail", _field(matrix, "pass_to_fail", metrics.get("pass_to_fail")),
                       policy.max_pass_to_fail, False))
    for name, value, threshold, minimum in checks:
        if not _is_finite_number(value):
            inconclusive.append(f"missing_metric: {name}")
        elif (value < threshold if minimum else value > threshold):
            failures.append(f"{name}_outside_policy: {value} violates the threshold {threshold}")

    if policy.require_stat_sig_improvement:
        delta = metrics.get("pass_rate_delta")
        p_value = _field(metrics.get("mcnemar"), "p_value")
        ci_low = _field(metrics.get("bootstrap_pass_rate"), "ci_low")
        band = policy.aa_noise_band
        if band is None:
            band = metrics.get("aa_noise_band")
        if band is not None and (not _is_finite_number(band) or band < 0):
            inconclusive.append("INVALID_AA_NOISE_BAND")
        elif band is not None and _is_finite_number(delta) and abs(delta) <= band:
            inconclusive.append("WITHIN_AA_NOISE_BAND")
        elif "INSUFFICIENT_COVERAGE" not in inconclusive:
            if any(_is_finite_number(value) and value <= 0 for value in (delta, ci_low)) or (
                _is_finite_number(p_value) and p_value >= policy.alpha
            ):
                failures.append("no_statistically_significant_improvement: paired results do not meet policy")
            elif not all(map(_is_finite_number, (delta, p_value, ci_low))):
                inconclusive.append("missing_metric: statistical improvement evidence is incomplete")

    stale = status == "STALE" or bool(_eval_field(candidate_eval, "stale"))
    if metrics.get("artifact_issues"):
        inconclusive.append("artifact_unverified: re-import and compare the current model files")
    if stale:
        inconclusive.append("stale_evaluation")
    elif status == "INCONCLUSIVE":
        inconclusive.append("comparison_inconclusive")
    elif status not in {"COMPARABLE", "CONTAMINATION_UNKNOWN", "NOT_COMPARABLE", "CONTAMINATED"}:
        inconclusive.append("unknown_comparison_status")
    n_paired = metrics.get("n_clusters", metrics.get("n_paired"))
    if type(n_paired) is not int or n_paired < policy.min_samples:
        inconclusive.append("insufficient_samples: too few paired samples for policy")
    if not policy.allow_contamination_unknown and (status == "CONTAMINATION_UNKNOWN"
                                                   or "CONTAMINATION_UNKNOWN" in contamination):
        inconclusive.append("contamination_unknown: clean evaluation provenance is required")
    tier = _eval_field(candidate_eval, "verification_tier") or metrics.get("candidate_verification_tier")
    if not policy.allow_report_only and tier == "REPORT_ONLY_UNVERIFIED":
        inconclusive.append("report_only_unverified: candidate evaluation was ingested from an external report")
    score_source = (
        "user_imported"
        if tier == "REPORT_ONLY_UNVERIFIED"
        else metrics.get("score_source")
        or ("live_eval" if tier == "VERIFIED_LOCAL" else "machine_run" if tier == "VERIFIED_HARNESS" else "user_imported")
    )

    # An uncalibrated claim or incomplete benchmark cannot establish an A/B verdict.
    if collateral_failure or provenance.get("comparable") is False:
        verdict = "FAIL"
    elif "WITHIN_AA_NOISE_BAND" in inconclusive or "INSUFFICIENT_COVERAGE" in inconclusive:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL" if failures else "INCONCLUSIVE" if inconclusive else "PASS"
    result: dict[str, Any] = {
        **provenance,
        "schema": IMPACT_GATE_SCHEMA, "verdict": verdict, "exit_code": _EXIT_CODES[verdict],
        "reasons": failures + inconclusive, "policy": policy_output,
        "score_source": score_source,
        "release_artifact_verified": verified and not stale and not metrics.get("artifact_issues"),
    }
    if verification_scope is not None:
        try:
            loaded_scope = load_verification_conclusion(verification_scope)
        except VerificationScopeError as exc:
            inconclusive.append(f"verification_scope_{exc.code}: {exc}")
            if verdict == "PASS":
                verdict = "INCONCLUSIVE"
            result["verdict"] = verdict
            result["exit_code"] = _EXIT_CODES[verdict]
            result["reasons"] = failures + inconclusive
        else:
            if loaded_scope.get("legacy_format") or not loaded_scope.get("scope_complete"):
                inconclusive.append("verification_scope_incomplete: legacy or incomplete verification scope")
                if verdict == "PASS":
                    verdict = "INCONCLUSIVE"
                result["verdict"] = verdict
                result["exit_code"] = _EXIT_CODES[verdict]
                result["reasons"] = failures + inconclusive
                result["verification_scope"] = loaded_scope
            else:
                result = attach_verification_scope(result, loaded_scope)
    return result
