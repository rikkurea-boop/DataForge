"""Apply release policy to paired evaluation and optional X-Ray evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .paired_stats import _field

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

    def __post_init__(self) -> None:
        for field in ("max_regression_rate", "min_pass_rate", "max_relative_weight_delta"):
            value = getattr(self, field)
            if field == "max_relative_weight_delta" and value is None:
                continue
            if not _is_finite_number(value) or value < 0:
                raise ValueError(f"{field} must be finite and non-negative")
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
) -> dict[str, Any]:
    """Return the verdict and all applicable policy reasons for a comparison."""
    policy = policy or ImpactGatePolicy()
    metrics = _flatten_comparison(comparison)
    failures, inconclusive = [], []

    release_digest = _artifact_digest(release_artifact)
    candidate_digest = _artifact_digest(candidate_eval)
    verified = release_digest is not None and release_digest == candidate_digest
    if release_artifact is not None and not verified and (candidate_digest or policy.require_exact_release_artifact):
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
        if any(_is_finite_number(value) and value <= 0 for value in (delta, ci_low)) or (
            _is_finite_number(p_value) and p_value >= policy.alpha
        ):
            failures.append("no_statistically_significant_improvement: paired results do not meet policy")
        elif not all(map(_is_finite_number, (delta, p_value, ci_low))):
            inconclusive.append("missing_metric: statistical improvement evidence is incomplete")

    if status == "STALE" or _eval_field(candidate_eval, "stale"):
        inconclusive.append("stale_evaluation")
    elif status == "INCONCLUSIVE":
        inconclusive.append("comparison_inconclusive")
    elif status not in {"COMPARABLE", "CONTAMINATION_UNKNOWN", "NOT_COMPARABLE", "CONTAMINATED"}:
        inconclusive.append("unknown_comparison_status")
    n_paired = metrics.get("n_paired")
    if type(n_paired) is not int or n_paired < policy.min_samples:
        inconclusive.append("insufficient_samples: too few paired samples for policy")
    if not policy.allow_contamination_unknown and (status == "CONTAMINATION_UNKNOWN"
                                                   or "CONTAMINATION_UNKNOWN" in contamination):
        inconclusive.append("contamination_unknown: clean evaluation provenance is required")
    tier = _eval_field(candidate_eval, "verification_tier") or metrics.get("candidate_verification_tier")
    if not policy.allow_report_only and tier == "REPORT_ONLY_UNVERIFIED":
        inconclusive.append("report_only_unverified: candidate evaluation was ingested from an external report")

    verdict = "FAIL" if failures else "INCONCLUSIVE" if inconclusive else "PASS"
    return {
        "schema": IMPACT_GATE_SCHEMA, "verdict": verdict, "exit_code": _EXIT_CODES[verdict],
        "reasons": failures + inconclusive, "policy": asdict(policy), "release_artifact_verified": verified,
    }
