"""Pure-stdlib Tier 2/3 conversion verification, drift, and MoE collapse oracle.

Requires no third-party packages at import or runtime for standard Python
sequences; optionally accepts array/tensor-like objects exposing ``.tolist()``
(such as NumPy arrays or PyTorch tensors) when provided by the caller.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

_TIE_ATOL = 1e-12
_SUM_ATOL = 1e-9
_DEFAULT_MAX_KL = 0.15
_DEFAULT_MIN_AGREEMENT = 0.85
_WARN_KL_RATIO = 0.70
_WARN_AGREEMENT_MARGIN = 0.05
_MOE_MAX_SINGLE_EXPERT_SHARE = 0.50
_MOE_MAX_TWO_EXPERT_SHARE = 0.75
_MOE_MIN_NORMALIZED_ENTROPY = 0.35


@dataclass(slots=True)
class DriftReport:
    """Logit drift evaluation result comparing candidate against reference."""

    status: str  # "PASS" | "WARN" | "FAIL"
    kl_divergence: float
    top1_agreement: float
    max_kl: float = _DEFAULT_MAX_KL
    min_agreement: float = _DEFAULT_MIN_AGREEMENT
    num_tokens: int = 0
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class BenchmarkSummary:
    """Summary of conversion throughput, memory footprint, size ratio, and drift."""

    tokens_per_sec: float
    peak_memory_bytes: int
    size_ratio: float
    drift: DriftReport | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens_per_sec": self.tokens_per_sec,
            "peak_memory_bytes": self.peak_memory_bytes,
            "size_ratio": self.size_ratio,
            "drift": self.drift.to_dict() if self.drift is not None else None,
            "notes": list(self.notes),
        }


def _unwrap_array_like(data: Any) -> Any:
    """Convert optional tensor/ndarray objects via duck-typing without importing torch/numpy."""
    if hasattr(data, "detach") and callable(data.detach):
        data = data.detach()
    if hasattr(data, "cpu") and callable(data.cpu):
        data = data.cpu()
    if hasattr(data, "tolist") and callable(data.tolist):
        return data.tolist()
    return data


def _to_finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must contain numeric values, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} contains non-finite value: {value!r}.")
    return result


def _extract_rows_and_shape(data: Any, *, name: str) -> tuple[list[list[float]], tuple[int, ...]]:
    """Validate non-empty rectangular numeric data and flatten leading dims into 2D rows."""
    raw = _unwrap_array_like(data)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(f"{name} must be a sequence of numbers or nested sequences.")
    if len(raw) == 0:
        raise ValueError(f"{name} must not be empty.")

    first = raw[0]
    if isinstance(first, (str, bytes)):
        raise TypeError(f"{name} must not contain string/bytes elements.")

    if not isinstance(first, Sequence):
        row = [_to_finite_float(item, name=name) for item in raw]
        return [row], (len(row),)

    # Multi-dimensional sequence: validate uniform rectangular shape recursively.
    flat_rows: list[list[float]] = []
    expected_tail: tuple[int, ...] | None = None
    for item in raw:
        sub_rows, sub_shape = _extract_rows_and_shape(item, name=name)
        if expected_tail is None:
            expected_tail = sub_shape
        elif sub_shape != expected_tail:
            raise ValueError(
                f"{name} has ragged shape: expected inner shape {expected_tail}, got {sub_shape}."
            )
        flat_rows.extend(sub_rows)

    assert expected_tail is not None
    return flat_rows, (len(raw), *expected_tail)


def _validate_logit_pair(
    ref_logits: Any,
    cand_logits: Any,
) -> tuple[list[list[float]], list[list[float]]]:
    ref_rows, ref_shape = _extract_rows_and_shape(ref_logits, name="ref_logits")
    cand_rows, cand_shape = _extract_rows_and_shape(cand_logits, name="cand_logits")
    if ref_shape != cand_shape:
        raise ValueError(
            f"Shape mismatch: ref_logits has shape {ref_shape}, cand_logits has shape {cand_shape}."
        )
    return ref_rows, cand_rows


def _log_softmax(logits: list[float]) -> list[float]:
    max_val = max(logits)
    shifted = [x - max_val for x in logits]
    log_sum_exp_shifted = math.log(math.fsum(math.exp(s) for s in shifted))
    return [s - log_sum_exp_shifted for s in shifted]


def _argmax(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def compute_kl_divergence(ref_logits: Any, cand_logits: Any) -> float:
    """Compute mean token-level KL(softmax(ref) || softmax(cand)) using stable log-softmax."""
    ref_rows, cand_rows = _validate_logit_pair(ref_logits, cand_logits)
    total_kl = 0.0
    for ref_row, cand_row in zip(ref_rows, cand_rows):
        log_p = _log_softmax(ref_row)
        log_q = _log_softmax(cand_row)
        terms: list[float] = []
        row_inf = False
        for lp, lq in zip(log_p, log_q):
            p = math.exp(lp)
            if p == 0.0:
                continue
            if not math.isfinite(lq):
                row_inf = True
                break
            terms.append(p * (lp - lq))
        if row_inf:
            return math.inf
        row_kl = math.fsum(terms)
        if not math.isfinite(row_kl):
            return math.inf
        total_kl += max(0.0, row_kl)
    return total_kl / len(ref_rows)


def compute_top1_agreement(ref_logits: Any, cand_logits: Any) -> float:
    """Compute fraction of positions where argmax(ref_logits) == argmax(cand_logits)."""
    ref_rows, cand_rows = _validate_logit_pair(ref_logits, cand_logits)
    matches = sum(
        1 for ref_row, cand_row in zip(ref_rows, cand_rows) if _argmax(ref_row) == _argmax(cand_row)
    )
    return matches / len(ref_rows)


def compute_moe_router_entropy(router_probs: Any) -> dict[str, Any]:
    """Analyze MoE router probability distributions for entropy and expert collapse."""
    rows, _ = _extract_rows_and_shape(router_probs, name="router_probs")
    num_tokens = len(rows)
    num_experts = len(rows[0])

    entropies: list[float] = []
    routed_counts = [0.0] * num_experts

    for row in rows:
        if any(p < 0.0 for p in row):
            raise ValueError("router_probs must contain non-negative probabilities.")
        row_sum = math.fsum(row)
        if row_sum <= 0.0:
            raise ValueError("Each row in router_probs must have a positive sum.")
        probs = [p / row_sum for p in row] if abs(row_sum - 1.0) > _SUM_ATOL else row

        token_entropy = -math.fsum(p * math.log(p) for p in probs if p > 0.0)
        entropies.append(max(0.0, token_entropy))

        max_prob = max(probs)
        winners = [idx for idx, p in enumerate(probs) if abs(p - max_prob) <= _TIE_ATOL]
        share = 1.0 / len(winners)
        for idx in winners:
            routed_counts[idx] += share

    mean_entropy = math.fsum(entropies) / num_tokens
    max_entropy = math.log(num_experts) if num_experts > 1 else 0.0
    normalized_entropy = (
        min(1.0, max(0.0, mean_entropy / max_entropy)) if max_entropy > 0.0 else 0.0
    )

    expert_utilization = [count / num_tokens for count in routed_counts]
    collapse_floor = min(0.05, 0.25 / num_experts) if num_experts > 1 else 0.05
    collapsed_experts = [idx for idx, util in enumerate(expert_utilization) if util < collapse_floor]
    max_share = _MOE_MAX_TWO_EXPERT_SHARE if num_experts == 2 else _MOE_MAX_SINGLE_EXPERT_SHARE
    collapse_detected = (
        len(collapsed_experts) > 0
        or any(util > max_share for util in expert_utilization)
        or normalized_entropy < _MOE_MIN_NORMALIZED_ENTROPY
    )

    return {
        "mean_entropy": mean_entropy,
        "normalized_entropy": normalized_entropy,
        "expert_utilization": expert_utilization,
        "collapsed_experts": collapsed_experts,
        "collapse_detected": collapse_detected,
    }


def evaluate_conversion_drift(
    ref_logits: Any,
    cand_logits: Any,
    max_kl: float = _DEFAULT_MAX_KL,
    min_agreement: float = _DEFAULT_MIN_AGREEMENT,
) -> DriftReport:
    """Evaluate logit drift against KL divergence and top-1 agreement thresholds."""
    if max_kl <= 0.0 or not math.isfinite(max_kl):
        raise ValueError("max_kl must be a positive finite float.")
    if not (0.0 <= min_agreement <= 1.0) or not math.isfinite(min_agreement):
        raise ValueError("min_agreement must be between 0.0 and 1.0.")

    ref_rows, cand_rows = _validate_logit_pair(ref_logits, cand_logits)
    kl_div = compute_kl_divergence(ref_rows, cand_rows)
    agreement = compute_top1_agreement(ref_rows, cand_rows)

    warn_kl = _WARN_KL_RATIO * max_kl
    warn_agreement = min(1.0, min_agreement + _WARN_AGREEMENT_MARGIN)

    if kl_div > max_kl or agreement < min_agreement:
        status = "FAIL"
        message = (
            f"Conversion drift exceeded gate: KL={kl_div:.4f} (max={max_kl:.4f}), "
            f"top1_agreement={agreement:.4f} (min={min_agreement:.4f})."
        )
    elif kl_div > warn_kl or agreement < warn_agreement:
        status = "WARN"
        message = (
            f"Conversion drift near gate limits: KL={kl_div:.4f} (max={max_kl:.4f}), "
            f"top1_agreement={agreement:.4f} (min={min_agreement:.4f})."
        )
    else:
        status = "PASS"
        message = (
            f"Conversion drift within limits: KL={kl_div:.4f}, "
            f"top1_agreement={agreement:.4f}."
        )

    return DriftReport(
        status=status,
        kl_divergence=kl_div,
        top1_agreement=agreement,
        max_kl=max_kl,
        min_agreement=min_agreement,
        num_tokens=len(ref_rows),
        message=message,
    )
