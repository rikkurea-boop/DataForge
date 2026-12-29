"""Embedding retrieval evaluation gate and MoE active-expert routing balance math.

Pure standard-library helpers scoped to offline evaluation and calibration math.
Commercial code signing and live SGLang GPU MoE calibration runs are explicitly
out of scope here; reports always surface ``external_sglang_status="not_run"``
and never fabricate external MTEB benchmark scores.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Self

from dataforge_workbench.impact.models import canonical_sha256_json
from dataforge_workbench.impact.paired_stats import (
    mcnemar_exact_test,
    paired_bootstrap_ci,
)

RETRIEVAL_GATE_SCHEMA = "dataforge.impact.retrieval_gate.v1"
MOE_ROUTING_SCHEMA = "dataforge.impact.moe_routing.v1"
DEFAULT_K_VALUES: tuple[int, ...] = (1, 5, 10)
VALID_SPLITS = frozenset({"dev", "holdout"})
VALID_DCG_GAINS = frozenset({"linear", "exponential"})
EXTERNAL_SGLANG_STATUS_NOT_RUN = "not_run"
MTEB_BENCHMARK_STATUS_LOCAL_ONLY = "local_only_not_run"


class RetrievalGateVerdict(str, Enum):
    """Fail-closed verdict for paired retrieval evaluation gating."""

    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    LEAK_DETECTED = "LEAK_DETECTED"


def _require_non_empty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _require_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite (got {value!r})")
    return out


def _require_non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _require_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _normalize_k_values(k_values: Sequence[int]) -> tuple[int, ...]:
    if not k_values:
        raise ValueError("k_values must be non-empty")
    normalized = sorted({_require_positive_int(k, "k") for k in k_values})
    return tuple(normalized)


def _normalize_relevant_docs(value: Mapping[str, float | int] | Sequence[str] | set[str] | frozenset[str]) -> dict[str, float]:
    if isinstance(value, Mapping):
        result: dict[str, float] = {}
        for doc_id, weight in value.items():
            clean_id = _require_non_empty_str(doc_id, "relevant_doc_id")
            clean_weight = _require_finite_float(weight, f"relevance[{clean_id}]")
            if clean_weight < 0.0:
                raise ValueError(f"relevance[{clean_id}] must be non-negative")
            result[clean_id] = clean_weight
        return result
    if isinstance(value, (set, frozenset, list, tuple)):
        result = {}
        for doc_id in value:
            clean_id = _require_non_empty_str(doc_id, "relevant_doc_id")
            result[clean_id] = 1.0
        return result
    raise TypeError("relevant_doc_ids must be a mapping or collection of doc IDs")


@dataclass(frozen=True)
class RetrievalQueryCase:
    """Single retrieval evaluation query with split/group leakage metadata."""

    query_id: str
    group_id: str
    relevant_doc_ids: dict[str, float]
    split: str = "holdout"

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_id", _require_non_empty_str(self.query_id, "query_id"))
        object.__setattr__(self, "group_id", _require_non_empty_str(self.group_id, "group_id"))
        split = _require_non_empty_str(self.split, "split").lower()
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}")
        object.__setattr__(self, "split", split)
        object.__setattr__(self, "relevant_doc_ids", _normalize_relevant_docs(self.relevant_doc_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "group_id": self.group_id,
            "relevant_doc_ids": dict(self.relevant_doc_ids),
            "split": self.split,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        return cls(
            query_id=value["query_id"],
            group_id=value["group_id"],
            relevant_doc_ids=value["relevant_doc_ids"],
            split=value.get("split", "holdout"),
        )


@dataclass(frozen=True)
class RetrievalRunResult:
    """Ranked retrieval outputs and optional leakage provenance for a single model run."""

    run_id: str
    model_id: str
    rankings: dict[str, tuple[str, ...]]
    scores: dict[str, tuple[float, ...]] = field(default_factory=dict)
    train_doc_ids: frozenset[str] = frozenset()
    dev_group_ids: frozenset[str] = frozenset()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _require_non_empty_str(self.run_id, "run_id"))
        object.__setattr__(self, "model_id", _require_non_empty_str(self.model_id, "model_id"))
        if not isinstance(self.rankings, Mapping):
            raise TypeError("rankings must be a mapping of query_id -> ranked doc IDs")
        norm_rankings: dict[str, tuple[str, ...]] = {}
        for qid, docs in self.rankings.items():
            clean_qid = _require_non_empty_str(qid, "rankings key")
            if isinstance(docs, (str, bytes)) or not isinstance(docs, Sequence):
                raise TypeError(f"rankings[{clean_qid}] must be a sequence of doc IDs")
            norm_rankings[clean_qid] = tuple(_require_non_empty_str(doc_id, f"rankings[{clean_qid}] doc_id") for doc_id in docs)
        object.__setattr__(self, "rankings", norm_rankings)

        if not isinstance(self.scores, Mapping):
            raise TypeError("scores must be a mapping of query_id -> score sequence")
        norm_scores: dict[str, tuple[float, ...]] = {}
        for qid, raw_scores in self.scores.items():
            clean_qid = _require_non_empty_str(qid, "scores key")
            if clean_qid not in norm_rankings:
                raise ValueError(f"scores contains query_id {clean_qid!r} missing from rankings")
            if isinstance(raw_scores, (str, bytes)) or not isinstance(raw_scores, Sequence):
                raise TypeError(f"scores[{clean_qid}] must be a sequence of numbers")
            if len(raw_scores) != len(norm_rankings[clean_qid]):
                raise ValueError(
                    f"scores[{clean_qid}] length ({len(raw_scores)}) must match rankings length ({len(norm_rankings[clean_qid])})"
                )
            norm_scores[clean_qid] = tuple(
                _require_finite_float(s, f"scores[{clean_qid}][{idx}]") for idx, s in enumerate(raw_scores)
            )
        object.__setattr__(self, "scores", norm_scores)

        train_ids = frozenset(_require_non_empty_str(d, "train_doc_id") for d in self.train_doc_ids)
        dev_groups = frozenset(_require_non_empty_str(g, "dev_group_id") for g in self.dev_group_ids)
        object.__setattr__(self, "train_doc_ids", train_ids)
        object.__setattr__(self, "dev_group_ids", dev_groups)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "rankings": {qid: list(docs) for qid, docs in sorted(self.rankings.items())},
            "scores": {qid: list(vals) for qid, vals in sorted(self.scores.items())},
            "train_doc_ids": sorted(self.train_doc_ids),
            "dev_group_ids": sorted(self.dev_group_ids),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        return cls(
            run_id=value["run_id"],
            model_id=value["model_id"],
            rankings={k: tuple(v) for k, v in value["rankings"].items()},
            scores={k: tuple(v) for k, v in value.get("scores", {}).items()},
            train_doc_ids=frozenset(value.get("train_doc_ids", ())),
            dev_group_ids=frozenset(value.get("dev_group_ids", ())),
            metadata=dict(value.get("metadata", {})),
        )


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregate retrieval metrics over an evaluation split."""

    k_values: tuple[int, ...]
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    mrr: float
    ndcg_at_k: dict[int, float]
    query_count: int
    scored_query_count: int
    empty_relevant_count: int
    duplicate_rank_count: int

    def metric_value(self, metric_name: str) -> float:
        """Return a named metric such as ``ndcg@10``, ``recall@5``, ``precision@1``, or ``mrr``."""
        kind, k = _parse_primary_metric(metric_name, self.k_values)
        if kind == "mrr":
            return self.mrr
        if kind == "recall":
            return self.recall_at_k[k]
        if kind == "precision":
            return self.precision_at_k[k]
        return self.ndcg_at_k[k]

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_values": list(self.k_values),
            "recall_at_k": {str(k): v for k, v in sorted(self.recall_at_k.items())},
            "precision_at_k": {str(k): v for k, v in sorted(self.precision_at_k.items())},
            "mrr": self.mrr,
            "ndcg_at_k": {str(k): v for k, v in sorted(self.ndcg_at_k.items())},
            "query_count": self.query_count,
            "scored_query_count": self.scored_query_count,
            "empty_relevant_count": self.empty_relevant_count,
            "duplicate_rank_count": self.duplicate_rank_count,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        return cls(
            k_values=tuple(int(k) for k in value["k_values"]),
            recall_at_k={int(k): float(v) for k, v in value["recall_at_k"].items()},
            precision_at_k={int(k): float(v) for k, v in value["precision_at_k"].items()},
            mrr=float(value["mrr"]),
            ndcg_at_k={int(k): float(v) for k, v in value["ndcg_at_k"].items()},
            query_count=int(value["query_count"]),
            scored_query_count=int(value["scored_query_count"]),
            empty_relevant_count=int(value["empty_relevant_count"]),
            duplicate_rank_count=int(value["duplicate_rank_count"]),
        )


@dataclass(frozen=True)
class PairedRetrievalComparison:
    """Paired query-level delta summary comparing candidate against baseline."""

    primary_metric: str
    query_deltas: dict[str, float]
    mean_delta: float
    wins: int
    ties: int
    losses: int
    sign_test_p_value: float
    bootstrap_ci_low: float | None
    bootstrap_ci_high: float | None
    bootstrap_alpha: float
    bootstrap_seed: int
    bootstrap_resamples: int
    paired_query_count: int
    min_query_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": self.primary_metric,
            "query_deltas": {k: v for k, v in sorted(self.query_deltas.items())},
            "mean_delta": self.mean_delta,
            "wins": self.wins,
            "ties": self.ties,
            "losses": self.losses,
            "sign_test_p_value": self.sign_test_p_value,
            "bootstrap_ci_low": self.bootstrap_ci_low,
            "bootstrap_ci_high": self.bootstrap_ci_high,
            "bootstrap_alpha": self.bootstrap_alpha,
            "bootstrap_seed": self.bootstrap_seed,
            "bootstrap_resamples": self.bootstrap_resamples,
            "paired_query_count": self.paired_query_count,
            "min_query_count": self.min_query_count,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        return cls(
            primary_metric=str(value["primary_metric"]),
            query_deltas={str(k): float(v) for k, v in value["query_deltas"].items()},
            mean_delta=float(value["mean_delta"]),
            wins=int(value["wins"]),
            ties=int(value["ties"]),
            losses=int(value["losses"]),
            sign_test_p_value=float(value["sign_test_p_value"]),
            bootstrap_ci_low=float(value["bootstrap_ci_low"]) if value["bootstrap_ci_low"] is not None else None,
            bootstrap_ci_high=float(value["bootstrap_ci_high"]) if value["bootstrap_ci_high"] is not None else None,
            bootstrap_alpha=float(value["bootstrap_alpha"]),
            bootstrap_seed=int(value["bootstrap_seed"]),
            bootstrap_resamples=int(value["bootstrap_resamples"]),
            paired_query_count=int(value["paired_query_count"]),
            min_query_count=int(value["min_query_count"]),
        )


@dataclass(frozen=True)
class RetrievalGateReport:
    """JSON-serializable report emitted by the retrieval evaluation gate."""

    verdict: RetrievalGateVerdict
    baseline_run_id: str
    candidate_run_id: str
    baseline_model_id: str
    candidate_model_id: str
    primary_metric: str
    k_values: tuple[int, ...]
    baseline_metrics: RetrievalMetrics | None
    candidate_metrics: RetrievalMetrics | None
    comparison: PairedRetrievalComparison | None
    leak_findings: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    external_sglang_status: str = EXTERNAL_SGLANG_STATUS_NOT_RUN
    mteb_benchmark_status: str = MTEB_BENCHMARK_STATUS_LOCAL_ONLY
    report_digest: str = ""
    schema: str = RETRIEVAL_GATE_SCHEMA

    def _payload_without_digest(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "verdict": self.verdict.value,
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "baseline_model_id": self.baseline_model_id,
            "candidate_model_id": self.candidate_model_id,
            "primary_metric": self.primary_metric,
            "k_values": list(self.k_values),
            "baseline_metrics": self.baseline_metrics.to_dict() if self.baseline_metrics is not None else None,
            "candidate_metrics": self.candidate_metrics.to_dict() if self.candidate_metrics is not None else None,
            "comparison": self.comparison.to_dict() if self.comparison is not None else None,
            "leak_findings": list(self.leak_findings),
            "reasons": list(self.reasons),
            "external_sglang_status": self.external_sglang_status,
            "mteb_benchmark_status": self.mteb_benchmark_status,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_without_digest()
        payload["report_digest"] = self.report_digest or canonical_sha256_json(payload)
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, indent=indent)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        if value.get("schema") != RETRIEVAL_GATE_SCHEMA:
            raise ValueError(f"unsupported retrieval gate schema: {value.get('schema')!r}")
        return cls(
            verdict=RetrievalGateVerdict(value["verdict"]),
            baseline_run_id=str(value["baseline_run_id"]),
            candidate_run_id=str(value["candidate_run_id"]),
            baseline_model_id=str(value["baseline_model_id"]),
            candidate_model_id=str(value["candidate_model_id"]),
            primary_metric=str(value["primary_metric"]),
            k_values=tuple(int(k) for k in value["k_values"]),
            baseline_metrics=(
                RetrievalMetrics.from_dict(value["baseline_metrics"])
                if value.get("baseline_metrics") is not None
                else None
            ),
            candidate_metrics=(
                RetrievalMetrics.from_dict(value["candidate_metrics"])
                if value.get("candidate_metrics") is not None
                else None
            ),
            comparison=(
                PairedRetrievalComparison.from_dict(value["comparison"])
                if value.get("comparison") is not None
                else None
            ),
            leak_findings=tuple(str(item) for item in value.get("leak_findings", ())),
            reasons=tuple(str(item) for item in value.get("reasons", ())),
            external_sglang_status=str(value.get("external_sglang_status", EXTERNAL_SGLANG_STATUS_NOT_RUN)),
            mteb_benchmark_status=str(value.get("mteb_benchmark_status", MTEB_BENCHMARK_STATUS_LOCAL_ONLY)),
            report_digest=str(value.get("report_digest", "")),
            schema=str(value["schema"]),
        )

    @classmethod
    def from_json(cls, raw: str) -> Self:
        data = json.loads(raw)
        if not isinstance(data, Mapping):
            raise TypeError("retrieval gate JSON must decode to an object")
        return cls.from_dict(data)


def _parse_primary_metric(metric_name: str, k_values: tuple[int, ...]) -> tuple[str, int | None]:
    normalized = _require_non_empty_str(metric_name, "primary_metric").lower()
    if normalized == "mrr":
        return ("mrr", None)
    if "@" not in normalized:
        raise ValueError(f"primary_metric must be 'mrr' or '<recall|precision|ndcg>@<k>' (got {metric_name!r})")
    kind, raw_k = normalized.split("@", 1)
    if kind not in {"recall", "precision", "ndcg"}:
        raise ValueError(f"unsupported metric kind {kind!r} in {metric_name!r}")
    if not raw_k.isdigit():
        raise ValueError(f"metric cutoff must be a positive integer in {metric_name!r}")
    k = int(raw_k)
    if k not in k_values:
        raise ValueError(f"metric {metric_name!r} cutoff k={k} is not in k_values={k_values}")
    return (kind, k)


def dedup_ranked_docs(
    ranked_doc_ids: Sequence[str],
    scores: Sequence[float] | None = None,
) -> tuple[tuple[str, ...], int]:
    """Deduplicate ranked doc IDs keeping first occurrence; reject non-finite scores."""
    if isinstance(ranked_doc_ids, (str, bytes)) or not isinstance(ranked_doc_ids, Sequence):
        raise TypeError("ranked_doc_ids must be a sequence of doc IDs")
    if scores is not None:
        if isinstance(scores, (str, bytes)) or not isinstance(scores, Sequence):
            raise TypeError("scores must be a sequence of numbers")
        if len(scores) != len(ranked_doc_ids):
            raise ValueError("scores length must match ranked_doc_ids length")
        for idx, score in enumerate(scores):
            _require_finite_float(score, f"scores[{idx}]")

    seen: set[str] = set()
    deduped: list[str] = []
    dropped = 0
    for doc_id in ranked_doc_ids:
        clean_id = _require_non_empty_str(doc_id, "ranked_doc_id")
        if clean_id in seen:
            dropped += 1
            continue
        seen.add(clean_id)
        deduped.append(clean_id)
    return (tuple(deduped), dropped)


def _dcg_gain(relevance: float, mode: str) -> float:
    if mode == "linear":
        return relevance
    if mode == "exponential":
        gain = math.pow(2.0, relevance) - 1.0
        if not math.isfinite(gain):
            raise ValueError(f"exponential DCG gain overflow for relevance={relevance!r}")
        return gain
    raise ValueError(f"dcg_gain must be one of {sorted(VALID_DCG_GAINS)}")


def _compute_query_metrics(
    ranked_doc_ids: Sequence[str],
    relevant_doc_ids: Mapping[str, float],
    *,
    k_values: tuple[int, ...],
    scores: Sequence[float] | None = None,
    dcg_gain: str = "linear",
) -> tuple[dict[str, float] | None, int]:
    """Compute exact per-query retrieval metrics.

    Returns ``(None, dropped_duplicates)`` when the query has no positive
    relevant documents so macro averaging excludes undefined queries safely.
    """
    if dcg_gain not in VALID_DCG_GAINS:
        raise ValueError(f"dcg_gain must be one of {sorted(VALID_DCG_GAINS)}")
    deduped, dropped = dedup_ranked_docs(ranked_doc_ids, scores=scores)
    positive_rel = {doc_id: float(w) for doc_id, w in relevant_doc_ids.items() if float(w) > 0.0}
    if not positive_rel:
        return (None, dropped)

    total_relevant = len(positive_rel)
    per_query: dict[str, float] = {}

    mrr = 0.0
    for rank, doc_id in enumerate(deduped, start=1):
        if doc_id in positive_rel:
            mrr = 1.0 / rank
            break
    per_query["mrr"] = mrr

    sorted_rels = sorted(positive_rel.values(), reverse=True)
    for k in k_values:
        top_k = deduped[:k]
        hits = sum(1 for doc_id in top_k if doc_id in positive_rel)
        per_query[f"recall@{k}"] = hits / total_relevant
        per_query[f"precision@{k}"] = hits / k

        dcg = math.fsum(
            _dcg_gain(positive_rel[doc_id], dcg_gain) / math.log2(rank + 1)
            for rank, doc_id in enumerate(top_k, start=1)
            if doc_id in positive_rel
        )
        idcg = math.fsum(
            _dcg_gain(rel, dcg_gain) / math.log2(rank + 1)
            for rank, rel in enumerate(sorted_rels[:k], start=1)
        )
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0
        per_query[f"ndcg@{k}"] = min(1.0, max(0.0, ndcg))

    return (per_query, dropped)


def detect_retrieval_leakage(
    cases: Sequence[RetrievalQueryCase],
    runs: Sequence[RetrievalRunResult],
) -> tuple[str, ...]:
    """Return sorted fail-closed leakage findings across dev/holdout splits and training docs."""
    findings: set[str] = set()
    dev_groups: set[str] = set()
    holdout_groups: set[str] = set()
    holdout_relevant_docs: set[str] = set()

    for case in cases:
        if case.split == "dev":
            dev_groups.add(case.group_id)
        else:
            holdout_groups.add(case.group_id)
            for doc_id, weight in case.relevant_doc_ids.items():
                if weight > 0.0:
                    holdout_relevant_docs.add(doc_id)

    split_overlap = sorted(dev_groups & holdout_groups)
    if split_overlap:
        preview = ",".join(split_overlap[:5])
        findings.add(f"dev_holdout_group_overlap(count={len(split_overlap)},sample={preview})")

    for run in runs:
        run_dev_overlap = sorted(run.dev_group_ids & holdout_groups)
        if run_dev_overlap:
            preview = ",".join(run_dev_overlap[:5])
            findings.add(
                f"run_dev_group_overlap(run_id={run.run_id},count={len(run_dev_overlap)},sample={preview})"
            )
        train_doc_overlap = sorted(run.train_doc_ids & holdout_relevant_docs)
        if train_doc_overlap:
            preview = ",".join(train_doc_overlap[:5])
            findings.add(
                f"train_doc_holdout_overlap(run_id={run.run_id},count={len(train_doc_overlap)},sample={preview})"
            )

    return tuple(sorted(findings))


def _validate_unique_cases(cases: Sequence[RetrievalQueryCase]) -> dict[str, RetrievalQueryCase]:
    if not cases:
        raise ValueError("cases must be non-empty")
    by_id: dict[str, RetrievalQueryCase] = {}
    for case in cases:
        if not isinstance(case, RetrievalQueryCase):
            raise TypeError("cases items must be RetrievalQueryCase instances")
        if case.query_id in by_id:
            raise ValueError(f"duplicate query_id in cases: {case.query_id!r}")
        by_id[case.query_id] = case
    return by_id


def _aggregate_run_metrics(
    eval_cases: Sequence[RetrievalQueryCase],
    run: RetrievalRunResult,
    *,
    k_values: tuple[int, ...],
    dcg_gain: str,
) -> tuple[RetrievalMetrics, dict[str, dict[str, float]]]:
    per_query_map: dict[str, dict[str, float]] = {}
    empty_count = 0
    dup_count = 0

    for case in eval_cases:
        if case.query_id not in run.rankings:
            raise ValueError(f"run {run.run_id!r} missing query_id {case.query_id!r}")
        scores = run.scores.get(case.query_id)
        metrics, dropped = _compute_query_metrics(
            run.rankings[case.query_id],
            case.relevant_doc_ids,
            k_values=k_values,
            scores=scores,
            dcg_gain=dcg_gain,
        )
        dup_count += dropped
        if metrics is None:
            empty_count += 1
        else:
            per_query_map[case.query_id] = metrics

    scored_count = len(per_query_map)
    if scored_count == 0:
        recall_at_k = {k: 0.0 for k in k_values}
        precision_at_k = {k: 0.0 for k in k_values}
        ndcg_at_k = {k: 0.0 for k in k_values}
        mrr = 0.0
    else:
        recall_at_k = {k: math.fsum(m[f"recall@{k}"] for m in per_query_map.values()) / scored_count for k in k_values}
        precision_at_k = {
            k: math.fsum(m[f"precision@{k}"] for m in per_query_map.values()) / scored_count for k in k_values
        }
        ndcg_at_k = {k: math.fsum(m[f"ndcg@{k}"] for m in per_query_map.values()) / scored_count for k in k_values}
        mrr = math.fsum(m["mrr"] for m in per_query_map.values()) / scored_count

    aggregate = RetrievalMetrics(
        k_values=k_values,
        recall_at_k=recall_at_k,
        precision_at_k=precision_at_k,
        mrr=mrr,
        ndcg_at_k=ndcg_at_k,
        query_count=len(eval_cases),
        scored_query_count=scored_count,
        empty_relevant_count=empty_count,
        duplicate_rank_count=dup_count,
    )
    return (aggregate, per_query_map)


def compute_retrieval_metrics(
    cases: Sequence[RetrievalQueryCase],
    run: RetrievalRunResult,
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    eval_split: str | None = None,
    dcg_gain: str = "linear",
) -> RetrievalMetrics:
    """Compute Recall@k, Precision@k, MRR, and graded NDCG@k for a retrieval run."""
    all_cases = _validate_unique_cases(cases)
    norm_k = _normalize_k_values(k_values)
    if eval_split is not None:
        split = _require_non_empty_str(eval_split, "eval_split").lower()
        if split not in VALID_SPLITS:
            raise ValueError(f"eval_split must be one of {sorted(VALID_SPLITS)}")
        selected = [c for c in all_cases.values() if c.split == split]
        if not selected:
            raise ValueError(f"no query cases found for split {split!r}")
    else:
        selected = list(all_cases.values())
    metrics, _ = _aggregate_run_metrics(selected, run, k_values=norm_k, dcg_gain=dcg_gain)
    return metrics


def _build_report(
    *,
    verdict: RetrievalGateVerdict,
    baseline: RetrievalRunResult,
    candidate: RetrievalRunResult,
    primary_metric: str,
    k_values: tuple[int, ...],
    baseline_metrics: RetrievalMetrics | None,
    candidate_metrics: RetrievalMetrics | None,
    comparison: PairedRetrievalComparison | None,
    leak_findings: tuple[str, ...] = (),
    reasons: tuple[str, ...] = (),
) -> RetrievalGateReport:
    draft = RetrievalGateReport(
        verdict=verdict,
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_model_id=baseline.model_id,
        candidate_model_id=candidate.model_id,
        primary_metric=primary_metric,
        k_values=k_values,
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        comparison=comparison,
        leak_findings=leak_findings,
        reasons=reasons,
        external_sglang_status=EXTERNAL_SGLANG_STATUS_NOT_RUN,
        mteb_benchmark_status=MTEB_BENCHMARK_STATUS_LOCAL_ONLY,
    )
    digest = canonical_sha256_json(draft._payload_without_digest())
    return RetrievalGateReport(**{**draft.__dict__, "report_digest": digest})


def evaluate_retrieval_gate(
    cases: Sequence[RetrievalQueryCase],
    baseline: RetrievalRunResult,
    candidate: RetrievalRunResult,
    *,
    primary_metric: str = "ndcg@10",
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    eval_split: str = "holdout",
    min_query_count: int = 20,
    min_delta: float = 0.0,
    alpha: float = 0.05,
    tie_epsilon: float = 1e-12,
    n_resamples: int = 2000,
    seed: int = 0,
    dcg_gain: str = "linear",
) -> RetrievalGateReport:
    """Run paired retrieval evaluation gate with fail-closed leakage and coverage guards."""
    all_cases = _validate_unique_cases(cases)
    norm_k = _normalize_k_values(k_values)
    normalized_metric = _require_non_empty_str(primary_metric, "primary_metric").lower()
    _parse_primary_metric(normalized_metric, norm_k)

    split = _require_non_empty_str(eval_split, "eval_split").lower()
    if split not in VALID_SPLITS:
        raise ValueError(f"eval_split must be one of {sorted(VALID_SPLITS)}")
    min_q = _require_positive_int(min_query_count, "min_query_count")
    min_d = _require_finite_float(min_delta, "min_delta")
    if min_d < 0.0:
        raise ValueError("min_delta must be non-negative")
    alpha_val = _require_finite_float(alpha, "alpha")
    if not 0.0 < alpha_val < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    eps = _require_finite_float(tie_epsilon, "tie_epsilon")
    if eps < 0.0:
        raise ValueError("tie_epsilon must be non-negative")
    resamples = _require_positive_int(n_resamples, "n_resamples")
    seed_val = _require_non_negative_int(seed, "seed")
    if dcg_gain not in VALID_DCG_GAINS:
        raise ValueError(f"dcg_gain must be one of {sorted(VALID_DCG_GAINS)}")

    # 1. Fail-closed leakage guard runs BEFORE computing holdout metrics.
    leak_findings = detect_retrieval_leakage(list(all_cases.values()), (baseline, candidate))
    if leak_findings:
        return _build_report(
            verdict=RetrievalGateVerdict.LEAK_DETECTED,
            baseline=baseline,
            candidate=candidate,
            primary_metric=normalized_metric,
            k_values=norm_k,
            baseline_metrics=None,
            candidate_metrics=None,
            comparison=None,
            leak_findings=leak_findings,
            reasons=("leakage_detected_fail_closed",),
        )

    # 2. Enforce exact paired query ID alignment.
    eval_cases = [c for c in all_cases.values() if c.split == split]
    if not eval_cases:
        raise ValueError(f"no query cases found for split {split!r}")
    eval_ids = {c.query_id for c in eval_cases}
    base_ids = set(baseline.rankings.keys())
    cand_ids = set(candidate.rankings.keys())
    if base_ids != cand_ids:
        only_base = sorted(base_ids - cand_ids)[:5]
        only_cand = sorted(cand_ids - base_ids)[:5]
        raise ValueError(
            f"mismatched query IDs between baseline and candidate (only_baseline={only_base}, only_candidate={only_cand})"
        )
    missing_eval = sorted(eval_ids - base_ids)
    if missing_eval:
        raise ValueError(f"runs missing required {split} query IDs: {missing_eval[:5]}")
    unknown_ids = sorted(base_ids - set(all_cases.keys()))
    if unknown_ids:
        raise ValueError(f"runs contain unknown query IDs not in cases: {unknown_ids[:5]}")

    # 3. Compute exact aggregate and per-query metrics.
    baseline_metrics, base_per_query = _aggregate_run_metrics(
        eval_cases, baseline, k_values=norm_k, dcg_gain=dcg_gain
    )
    candidate_metrics, cand_per_query = _aggregate_run_metrics(
        eval_cases, candidate, k_values=norm_k, dcg_gain=dcg_gain
    )

    paired_ids = sorted(base_per_query.keys() & cand_per_query.keys())
    query_deltas = {qid: cand_per_query[qid][normalized_metric] - base_per_query[qid][normalized_metric] for qid in paired_ids}
    delta_values = [query_deltas[qid] for qid in paired_ids]

    wins = sum(1 for d in delta_values if d > eps)
    losses = sum(1 for d in delta_values if d < -eps)
    ties = len(delta_values) - wins - losses

    sign_p = float(mcnemar_exact_test(wins, losses)["p_value"])
    boot = paired_bootstrap_ci(delta_values, n_resamples=resamples, alpha=alpha_val, seed=seed_val)
    mean_delta = float(boot["mean_delta"]) if boot["mean_delta"] is not None else 0.0
    ci_low = float(boot["ci_low"]) if boot["ci_low"] is not None else None
    ci_high = float(boot["ci_high"]) if boot["ci_high"] is not None else None

    comparison = PairedRetrievalComparison(
        primary_metric=normalized_metric,
        query_deltas=query_deltas,
        mean_delta=mean_delta,
        wins=wins,
        ties=ties,
        losses=losses,
        sign_test_p_value=sign_p,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        bootstrap_alpha=alpha_val,
        bootstrap_seed=seed_val,
        bootstrap_resamples=resamples,
        paired_query_count=len(paired_ids),
        min_query_count=min_q,
    )

    reasons: list[str] = []
    if len(paired_ids) < min_q:
        reasons.append(f"insufficient_query_coverage({len(paired_ids)}<{min_q})")
        verdict = RetrievalGateVerdict.INCONCLUSIVE
    elif mean_delta > eps and mean_delta >= min_d and wins > losses and sign_p <= alpha_val and ci_low is not None and ci_low > 0.0:
        reasons.append("paired_improvement_statistically_significant")
        verdict = RetrievalGateVerdict.PASS
    elif mean_delta < -eps and ((ci_high is not None and ci_high < 0.0) or (sign_p <= alpha_val and losses > wins)):
        reasons.append("paired_regression_statistically_significant")
        verdict = RetrievalGateVerdict.FAIL
    else:
        if abs(mean_delta) <= eps:
            reasons.append("no_meaningful_delta")
        elif mean_delta > eps and mean_delta < min_d:
            reasons.append(f"delta_below_min_threshold({mean_delta:.6f}<{min_d:.6f})")
        else:
            reasons.append("statistically_inconclusive")
        verdict = RetrievalGateVerdict.INCONCLUSIVE

    return _build_report(
        verdict=verdict,
        baseline=baseline,
        candidate=candidate,
        primary_metric=normalized_metric,
        k_values=norm_k,
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        comparison=comparison,
        leak_findings=(),
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class ExpertRoutingProfile:
    """Per-layer MoE routing token counts ready for future SGLang telemetry import."""

    layer_index: int
    total_experts: int
    top_k: int
    token_counts: tuple[int, ...]
    label: str = ""
    data_origin: str = "offline_calibration"

    def __post_init__(self) -> None:
        layer_idx = _require_non_negative_int(self.layer_index, "layer_index")
        total = _require_positive_int(self.total_experts, "total_experts")
        top_k = _require_positive_int(self.top_k, "top_k")
        if top_k > total:
            raise ValueError(f"top_k ({top_k}) cannot exceed total_experts ({total})")
        if isinstance(self.token_counts, (str, bytes)) or not isinstance(self.token_counts, Sequence):
            raise TypeError("token_counts must be a sequence of non-negative integers")
        if not self.token_counts:
            raise ValueError("token_counts must be non-empty")
        if len(self.token_counts) != total:
            raise ValueError(f"token_counts length ({len(self.token_counts)}) must equal total_experts ({total})")
        counts = tuple(_require_non_negative_int(c, f"token_counts[{i}]") for i, c in enumerate(self.token_counts))
        if sum(counts) <= 0:
            raise ValueError("total routed token count must be positive")
        object.__setattr__(self, "layer_index", layer_idx)
        object.__setattr__(self, "total_experts", total)
        object.__setattr__(self, "top_k", top_k)
        object.__setattr__(self, "token_counts", counts)
        object.__setattr__(self, "label", str(self.label).strip())
        object.__setattr__(self, "data_origin", _require_non_empty_str(self.data_origin, "data_origin"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": MOE_ROUTING_SCHEMA,
            "layer_index": self.layer_index,
            "total_experts": self.total_experts,
            "top_k": self.top_k,
            "token_counts": list(self.token_counts),
            "label": self.label,
            "data_origin": self.data_origin,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        return cls(
            layer_index=value["layer_index"],
            total_experts=value["total_experts"],
            top_k=value["top_k"],
            token_counts=tuple(value["token_counts"]),
            label=value.get("label", ""),
            data_origin=value.get("data_origin", "offline_calibration"),
        )


@dataclass(frozen=True)
class ExpertBalanceMetrics:
    """Routing entropy, load-balance CV, dead/over-concentrated experts, and 90% mass coverage."""

    layer_index: int
    total_experts: int
    top_k: int
    total_tokens: int
    normalized_entropy: float
    load_balance_cv: float
    dead_expert_ids: tuple[int, ...]
    over_concentrated_expert_ids: tuple[int, ...]
    over_concentration_multiplier: float
    max_expert_share: float
    active_experts_at_90_pct: int
    active_coverage_ratio_at_90_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "total_experts": self.total_experts,
            "top_k": self.top_k,
            "total_tokens": self.total_tokens,
            "normalized_entropy": self.normalized_entropy,
            "load_balance_cv": self.load_balance_cv,
            "dead_expert_ids": list(self.dead_expert_ids),
            "over_concentrated_expert_ids": list(self.over_concentrated_expert_ids),
            "over_concentration_multiplier": self.over_concentration_multiplier,
            "max_expert_share": self.max_expert_share,
            "active_experts_at_90_pct": self.active_experts_at_90_pct,
            "active_coverage_ratio_at_90_pct": self.active_coverage_ratio_at_90_pct,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        return cls(
            layer_index=int(value["layer_index"]),
            total_experts=int(value["total_experts"]),
            top_k=int(value["top_k"]),
            total_tokens=int(value["total_tokens"]),
            normalized_entropy=float(value["normalized_entropy"]),
            load_balance_cv=float(value["load_balance_cv"]),
            dead_expert_ids=tuple(int(i) for i in value["dead_expert_ids"]),
            over_concentrated_expert_ids=tuple(int(i) for i in value["over_concentrated_expert_ids"]),
            over_concentration_multiplier=float(value["over_concentration_multiplier"]),
            max_expert_share=float(value["max_expert_share"]),
            active_experts_at_90_pct=int(value["active_experts_at_90_pct"]),
            active_coverage_ratio_at_90_pct=float(value["active_coverage_ratio_at_90_pct"]),
        )


@dataclass(frozen=True)
class MoeRoutingComparison:
    """Comparison between baseline and candidate MoE expert routing distributions."""

    layer_index: int
    baseline: ExpertBalanceMetrics
    candidate: ExpertBalanceMetrics
    delta_normalized_entropy: float
    delta_dead_experts: int
    delta_load_balance_cv: float
    delta_active_experts_at_90_pct: int
    min_entropy_threshold: float
    max_entropy_drop: float
    warnings: tuple[str, ...]
    fail_closed: bool
    external_sglang_status: str = EXTERNAL_SGLANG_STATUS_NOT_RUN

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "delta_normalized_entropy": self.delta_normalized_entropy,
            "delta_dead_experts": self.delta_dead_experts,
            "delta_load_balance_cv": self.delta_load_balance_cv,
            "delta_active_experts_at_90_pct": self.delta_active_experts_at_90_pct,
            "min_entropy_threshold": self.min_entropy_threshold,
            "max_entropy_drop": self.max_entropy_drop,
            "warnings": list(self.warnings),
            "fail_closed": self.fail_closed,
            "external_sglang_status": self.external_sglang_status,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Self:
        return cls(
            layer_index=int(value["layer_index"]),
            baseline=ExpertBalanceMetrics.from_dict(value["baseline"]),
            candidate=ExpertBalanceMetrics.from_dict(value["candidate"]),
            delta_normalized_entropy=float(value["delta_normalized_entropy"]),
            delta_dead_experts=int(value["delta_dead_experts"]),
            delta_load_balance_cv=float(value["delta_load_balance_cv"]),
            delta_active_experts_at_90_pct=int(value["delta_active_experts_at_90_pct"]),
            min_entropy_threshold=float(value["min_entropy_threshold"]),
            max_entropy_drop=float(value["max_entropy_drop"]),
            warnings=tuple(str(w) for w in value["warnings"]),
            fail_closed=bool(value["fail_closed"]),
            external_sglang_status=str(value.get("external_sglang_status", EXTERNAL_SGLANG_STATUS_NOT_RUN)),
        )


def compute_expert_balance_metrics(
    profile: ExpertRoutingProfile,
    *,
    over_concentration_multiplier: float = 2.0,
) -> ExpertBalanceMetrics:
    """Compute normalized entropy, load-balance CV, dead/over-concentrated experts, and 90% coverage."""
    if not isinstance(profile, ExpertRoutingProfile):
        raise TypeError("profile must be an ExpertRoutingProfile instance")
    mult = _require_finite_float(over_concentration_multiplier, "over_concentration_multiplier")
    if mult <= 1.0:
        raise ValueError("over_concentration_multiplier must be > 1.0")

    counts = profile.token_counts
    total_experts = profile.total_experts
    total_tokens = sum(counts)
    probs = [c / total_tokens for c in counts]

    if total_experts == 1:
        norm_entropy = 1.0
    else:
        raw_entropy = -math.fsum(p * math.log(p) for p in probs if p > 0.0)
        norm_entropy = min(1.0, max(0.0, raw_entropy / math.log(total_experts)))

    mean_count = total_tokens / total_experts
    variance = math.fsum((c - mean_count) ** 2 for c in counts) / total_experts
    load_balance_cv = math.sqrt(variance) / mean_count

    dead_ids = tuple(idx for idx, c in enumerate(counts) if c == 0)
    uniform_share = 1.0 / total_experts
    share_cap = mult * uniform_share
    over_ids = tuple(idx for idx, p in enumerate(probs) if p > share_cap + 1e-12)

    sorted_probs = sorted(probs, reverse=True)
    cum = 0.0
    active_90 = 0
    for p in sorted_probs:
        cum += p
        active_90 += 1
        if cum >= 0.90 - 1e-12:
            break

    return ExpertBalanceMetrics(
        layer_index=profile.layer_index,
        total_experts=total_experts,
        top_k=profile.top_k,
        total_tokens=total_tokens,
        normalized_entropy=norm_entropy,
        load_balance_cv=load_balance_cv,
        dead_expert_ids=dead_ids,
        over_concentrated_expert_ids=over_ids,
        over_concentration_multiplier=mult,
        max_expert_share=max(probs),
        active_experts_at_90_pct=active_90,
        active_coverage_ratio_at_90_pct=active_90 / total_experts,
    )


def compare_moe_routing(
    baseline: ExpertRoutingProfile,
    candidate: ExpertRoutingProfile,
    *,
    over_concentration_multiplier: float = 2.0,
    min_entropy_threshold: float = 0.5,
    max_entropy_drop: float = 0.1,
) -> MoeRoutingComparison:
    """Compare baseline and candidate MoE routing balance with fail-closed collapse warnings."""
    if not isinstance(baseline, ExpertRoutingProfile) or not isinstance(candidate, ExpertRoutingProfile):
        raise TypeError("baseline and candidate must be ExpertRoutingProfile instances")
    if baseline.layer_index != candidate.layer_index:
        raise ValueError(
            f"layer_index mismatch: baseline={baseline.layer_index}, candidate={candidate.layer_index}"
        )
    if baseline.total_experts != candidate.total_experts:
        raise ValueError(
            f"total_experts mismatch: baseline={baseline.total_experts}, candidate={candidate.total_experts}"
        )

    min_ent = _require_finite_float(min_entropy_threshold, "min_entropy_threshold")
    if not 0.0 <= min_ent <= 1.0:
        raise ValueError("min_entropy_threshold must be within [0, 1]")
    max_drop = _require_finite_float(max_entropy_drop, "max_entropy_drop")
    if not 0.0 <= max_drop <= 1.0:
        raise ValueError("max_entropy_drop must be within [0, 1]")

    base_metrics = compute_expert_balance_metrics(
        baseline, over_concentration_multiplier=over_concentration_multiplier
    )
    cand_metrics = compute_expert_balance_metrics(
        candidate, over_concentration_multiplier=over_concentration_multiplier
    )

    delta_entropy = cand_metrics.normalized_entropy - base_metrics.normalized_entropy
    delta_dead = len(cand_metrics.dead_expert_ids) - len(base_metrics.dead_expert_ids)
    delta_cv = cand_metrics.load_balance_cv - base_metrics.load_balance_cv
    delta_active_90 = cand_metrics.active_experts_at_90_pct - base_metrics.active_experts_at_90_pct

    warnings: list[str] = []
    if delta_dead > 0:
        warnings.append(f"dead_experts_increased({len(base_metrics.dead_expert_ids)}->{len(cand_metrics.dead_expert_ids)})")
    if cand_metrics.normalized_entropy < min_ent:
        warnings.append(f"entropy_below_threshold({cand_metrics.normalized_entropy:.4f}<{min_ent:.4f})")
    if delta_entropy < -max_drop:
        warnings.append(f"entropy_collapsed_delta({delta_entropy:.4f}<-{max_drop:.4f})")

    return MoeRoutingComparison(
        layer_index=baseline.layer_index,
        baseline=base_metrics,
        candidate=cand_metrics,
        delta_normalized_entropy=delta_entropy,
        delta_dead_experts=delta_dead,
        delta_load_balance_cv=delta_cv,
        delta_active_experts_at_90_pct=delta_active_90,
        min_entropy_threshold=min_ent,
        max_entropy_drop=max_drop,
        warnings=tuple(warnings),
        fail_closed=bool(warnings),
        external_sglang_status=EXTERNAL_SGLANG_STATUS_NOT_RUN,
    )


__all__ = [
    "DEFAULT_K_VALUES",
    "EXTERNAL_SGLANG_STATUS_NOT_RUN",
    "MOE_ROUTING_SCHEMA",
    "MTEB_BENCHMARK_STATUS_LOCAL_ONLY",
    "RETRIEVAL_GATE_SCHEMA",
    "ExpertBalanceMetrics",
    "ExpertRoutingProfile",
    "MoeRoutingComparison",
    "PairedRetrievalComparison",
    "RetrievalGateReport",
    "RetrievalGateVerdict",
    "RetrievalMetrics",
    "RetrievalQueryCase",
    "RetrievalRunResult",
    "compare_moe_routing",
    "compute_expert_balance_metrics",
    "compute_retrieval_metrics",
    "dedup_ranked_docs",
    "detect_retrieval_leakage",
    "evaluate_retrieval_gate",
]
