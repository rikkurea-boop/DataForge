"""Pure-stdlib DataForge v1.4.0 multimodal eval & anti-gaming gates (fail-closed)."""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

_GRPO_OPTIONAL_NUMERIC_FIELDS = (
    "score",
    "reward",
    "verifier_score",
    "tool_contract_score",
    "logprob_ratio",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_finite_number(
    value: Any,
    *,
    field_name: str,
    min_value: float | None = None,
    max_value: float | None = None,
    exclusive_min: bool = False,
) -> tuple[float | None, str | None]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"{field_name} must be a finite number"
    num = float(value)
    if not math.isfinite(num):
        return None, f"{field_name} must be finite (got {num})"
    if min_value is not None:
        if exclusive_min and num <= min_value:
            return None, f"{field_name} must be > {min_value}"
        if not exclusive_min and num < min_value:
            return None, f"{field_name} must be >= {min_value}"
    if max_value is not None and num > max_value:
        return None, f"{field_name} must be <= {max_value}"
    return num, None


def _normalize_id(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = str(value).strip()
    return text or None


def _validate_id_collection(
    item: Mapping[str, Any],
    key: str,
    *,
    allow_empty: bool,
    allow_set: bool,
) -> tuple[list[str] | None, list[str], str | None, str | None]:
    if key not in item or item[key] is None:
        return None, [], f"missing_{key}", f"Missing required field '{key}'"
    raw = item[key]
    allowed_types: tuple[type, ...] = (Sequence, AbstractSet) if allow_set else (Sequence,)
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, allowed_types):
        return None, [], f"invalid_{key}", f"Field '{key}' must be a collection of document IDs"
    raw_items = list(raw)
    if not raw_items and not allow_empty:
        return None, [], f"missing_{key}", f"Field '{key}' must be non-empty"

    normalized: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for raw_id in raw_items:
        norm_id = _normalize_id(raw_id)
        if norm_id is None:
            return None, [], f"invalid_{key}", f"Field '{key}' contains invalid document ID {raw_id!r}"
        if norm_id in seen:
            if norm_id not in duplicates:
                duplicates.append(norm_id)
        else:
            seen.add(norm_id)
        normalized.append(norm_id)

    if duplicates:
        reason_code = (
            "duplicate_predicted_doc_id" if key == "predicted_ids" else "duplicate_relevant_doc_id"
        )
        return None, duplicates, reason_code, f"Duplicate document ID(s) in '{key}': {duplicates}"
    return normalized, [], None, None


def _retrieval_error(
    reason_code: str,
    reason: str,
    *,
    flags: list[str],
    coverage: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": "NOT_COMPARABLE",
        "reason_code": reason_code,
        "reason": reason,
        "contamination_status": "CONTAMINATION_UNKNOWN",
        "contamination_measured": False,
        "flags": flags,
    }
    if coverage is not None:
        out["coverage"] = coverage
    if extra:
        out.update(extra)
    return out


def _index_rankings(
    rankings: Sequence[Mapping[str, Any]],
    side_name: str,
) -> tuple[dict[str, tuple[set[str], list[str]]] | None, dict[str, Any] | None]:
    by_id: dict[str, tuple[set[str], list[str]]] = {}
    duplicate_qids: list[str] = []
    duplicate_docs: dict[str, list[str]] = {}
    first_doc_error: tuple[str, str] | None = None

    for idx, item in enumerate(rankings):
        if not isinstance(item, Mapping):
            return None, _retrieval_error(
                "invalid_ranking_item",
                f"{side_name} ranking entry at index {idx} must be a mapping",
                flags=["INVALID_INPUT"],
            )
        qid = _normalize_id(item.get("query_id"))
        if qid is None:
            return None, _retrieval_error(
                "invalid_query_id",
                f"Invalid or missing query_id in {side_name} rankings at index {idx}",
                flags=["INVALID_QUERY_ID"],
            )
        if qid in by_id:
            if qid not in duplicate_qids:
                duplicate_qids.append(qid)
            continue

        relevant, rel_dups, rel_code, rel_msg = _validate_id_collection(
            item, "relevant_ids", allow_empty=False, allow_set=True
        )
        if rel_code is not None or relevant is None:
            if rel_dups:
                duplicate_docs[qid] = rel_dups
                if first_doc_error is None:
                    first_doc_error = (rel_code or "duplicate_relevant_doc_id", rel_msg or "")
                continue
            return None, _retrieval_error(
                rel_code or "invalid_relevant_ids",
                f"{side_name} query '{qid}': {rel_msg}",
                flags=["MISSING_GOLD_ANSWERS" if rel_code == "missing_relevant_ids" else "INVALID_GOLD_ANSWERS"],
            )

        predicted, pred_dups, pred_code, pred_msg = _validate_id_collection(
            item, "predicted_ids", allow_empty=True, allow_set=False
        )
        if pred_code is not None or predicted is None:
            if pred_dups:
                duplicate_docs[qid] = pred_dups
                if first_doc_error is None:
                    first_doc_error = (pred_code or "duplicate_predicted_doc_id", pred_msg or "")
                continue
            return None, _retrieval_error(
                pred_code or "invalid_predicted_ids",
                f"{side_name} query '{qid}': {pred_msg}",
                flags=["INVALID_INPUT"],
            )

        by_id[qid] = (set(relevant), predicted)

    if duplicate_qids:
        return None, _retrieval_error(
            "duplicate_query_id",
            f"Duplicate query_id(s) in {side_name} rankings: {duplicate_qids}",
            flags=["DUPLICATE_QUERY_ID"],
            extra={"duplicate_query_ids": {side_name: duplicate_qids}},
        )
    if duplicate_docs and first_doc_error is not None:
        code, _ = first_doc_error
        return None, _retrieval_error(
            code,
            f"Duplicate document ID(s) detected in {side_name} rankings before scoring: {duplicate_docs}",
            flags=["DUPLICATE_DOC_ID"],
            extra={"duplicate_doc_ids": {side_name: duplicate_docs}},
        )
    return by_id, None


def _dcg(relevances: Sequence[float], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += rel / math.log2(idx + 1)
    return total


def _ranking_metrics(ranking: Mapping[str, Any], k: int) -> tuple[float, float, float]:
    relevant_list, _, rel_code, rel_msg = _validate_id_collection(
        ranking, "relevant_ids", allow_empty=False, allow_set=True
    )
    if rel_code is not None or relevant_list is None:
        raise ValueError(rel_msg or "Invalid relevant_ids")
    predicted, _, pred_code, pred_msg = _validate_id_collection(
        ranking, "predicted_ids", allow_empty=True, allow_set=False
    )
    if pred_code is not None or predicted is None:
        raise ValueError(pred_msg or "Invalid predicted_ids")
    return _score_validated_ranking(set(relevant_list), predicted, k)


def _score_validated_ranking(
    relevant: AbstractSet[str],
    predicted: Sequence[str],
    k: int,
) -> tuple[float, float, float]:
    if not relevant:
        raise ValueError("relevant_ids must be non-empty")
    rels = [1.0 if doc_id in relevant else 0.0 for doc_id in predicted[:k]]
    ideal = _dcg([1.0] * min(len(relevant), k), k)
    ndcg = _dcg(rels, k) / ideal if ideal > 0 else 0.0
    recall = len(relevant.intersection(predicted[:k])) / len(relevant)
    mrr = 0.0
    for idx, doc_id in enumerate(predicted, start=1):
        if doc_id in relevant:
            mrr = 1.0 / idx
            break
    return ndcg, recall, mrr


def evaluate_embedding_retrieval(
    baseline_rankings: Sequence[Mapping[str, Any]],
    candidate_rankings: Sequence[Mapping[str, Any]],
    *,
    k: int = 10,
    n_bootstrap: int = 200,
    seed: int = 42,
    exact_overlap_rate: float | None = None,
    domain_vocab_overlap_rate: float | None = None,
    exact_leakage_threshold: float = 0.01,
) -> dict[str, Any]:
    """DF-060 paired retrieval evaluator with domain-aware contamination status."""
    if not _is_strict_int(k) or k < 1:
        return _retrieval_error("invalid_k", "k must be an integer >= 1", flags=["INVALID_INPUT"])
    if not _is_strict_int(n_bootstrap) or n_bootstrap < 1:
        return _retrieval_error(
            "invalid_n_bootstrap", "n_bootstrap must be an integer >= 1", flags=["INVALID_INPUT"]
        )
    threshold, err = _validate_finite_number(
        exact_leakage_threshold,
        field_name="exact_leakage_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    if err is not None or threshold is None:
        return _retrieval_error("invalid_input", err or "Invalid exact_leakage_threshold", flags=["INVALID_INPUT"])

    validated_exact_overlap: float | None = None
    if exact_overlap_rate is not None:
        validated_exact_overlap, err = _validate_finite_number(
            exact_overlap_rate,
            field_name="exact_overlap_rate",
            min_value=0.0,
            max_value=1.0,
        )
        if err is not None:
            return _retrieval_error("invalid_input", err, flags=["INVALID_INPUT"])

    validated_domain_overlap: float | None = None
    if domain_vocab_overlap_rate is not None:
        validated_domain_overlap, err = _validate_finite_number(
            domain_vocab_overlap_rate,
            field_name="domain_vocab_overlap_rate",
            min_value=0.0,
            max_value=1.0,
        )
        if err is not None:
            return _retrieval_error("invalid_input", err, flags=["INVALID_INPUT"])

    if isinstance(baseline_rankings, (str, bytes)) or not isinstance(baseline_rankings, Sequence):
        return _retrieval_error("invalid_input", "baseline_rankings must be a sequence", flags=["INVALID_INPUT"])
    if isinstance(candidate_rankings, (str, bytes)) or not isinstance(candidate_rankings, Sequence):
        return _retrieval_error("invalid_input", "candidate_rankings must be a sequence", flags=["INVALID_INPUT"])

    base_by_id, base_err = _index_rankings(baseline_rankings, "baseline")
    if base_err is not None or base_by_id is None:
        return base_err  # type: ignore[return-value]
    cand_by_id, cand_err = _index_rankings(candidate_rankings, "candidate")
    if cand_err is not None or cand_by_id is None:
        return cand_err  # type: ignore[return-value]

    all_ids = sorted(set(base_by_id) | set(cand_by_id))
    shared_ids = sorted(set(base_by_id).intersection(cand_by_id))
    baseline_only = sorted(set(base_by_id) - set(cand_by_id))
    candidate_only = sorted(set(cand_by_id) - set(base_by_id))
    coverage = {
        "evaluated_queries": len(shared_ids),
        "expected_queries": len(all_ids),
        "baseline_queries": len(base_by_id),
        "candidate_queries": len(cand_by_id),
        "coverage_rate": len(shared_ids) / len(all_ids) if all_ids else 0.0,
        "missing_in_candidate": baseline_only,
        "missing_in_baseline": candidate_only,
    }
    if not shared_ids:
        return _retrieval_error(
            "no_shared_queries",
            "No shared query_id between baseline and candidate rankings",
            flags=["NO_SHARED_QUERIES"],
            coverage=coverage,
        )

    mismatched_gold = [
        qid for qid in shared_ids if base_by_id[qid][0] != cand_by_id[qid][0]
    ]
    if mismatched_gold:
        return _retrieval_error(
            "relevant_ids_mismatch",
            f"Gold relevant_ids mismatch between baseline and candidate for query_id(s): {mismatched_gold}",
            flags=["GOLD_MISMATCH"],
            coverage=coverage,
            extra={"mismatched_query_ids": mismatched_gold},
        )

    base_ndcgs, cand_ndcgs = [], []
    base_recalls, cand_recalls = [], []
    base_mrrs, cand_mrrs = [], []
    for qid in shared_ids:
        b_rel, b_pred = base_by_id[qid]
        c_rel, c_pred = cand_by_id[qid]
        bn, br, bm = _score_validated_ranking(b_rel, b_pred, k)
        cn, cr, cm = _score_validated_ranking(c_rel, c_pred, k)
        base_ndcgs.append(bn)
        cand_ndcgs.append(cn)
        base_recalls.append(br)
        cand_recalls.append(cr)
        base_mrrs.append(bm)
        cand_mrrs.append(cm)

    n = len(shared_ids)
    deltas = [c - b for b, c in zip(base_ndcgs, cand_ndcgs, strict=True)]
    rng = random.Random(seed)
    boot_means = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_bootstrap)
    )
    lo_idx = int(0.025 * (len(boot_means) - 1))
    hi_idx = int(0.975 * (len(boot_means) - 1))

    flags: list[str] = []
    if coverage["coverage_rate"] < 1.0:
        flags.append("PARTIAL_COVERAGE")

    if validated_exact_overlap is None:
        contamination_status = "CONTAMINATION_UNKNOWN"
        contamination_measured = False
        contamination_reason_code = "not_measured"
        contamination_note = (
            "Exact/near-duplicate overlap was not measured (not_measured); "
            "contamination status is unknown."
        )
        flags.append("CONTAMINATION_NOT_MEASURED")
    elif validated_exact_overlap > threshold:
        contamination_status = "CONTAMINATED"
        contamination_measured = True
        contamination_reason_code = "exact_overlap_exceeded"
        contamination_note = (
            f"Exact/near-duplicate leakage {validated_exact_overlap:.3f} exceeds threshold "
            f"{threshold:.3f}"
        )
    else:
        contamination_status = "CLEAN"
        contamination_measured = True
        contamination_reason_code = "below_exact_threshold"
        vocab_note = (
            f"{validated_domain_overlap:.3f}"
            if validated_domain_overlap is not None
            else "not_measured"
        )
        contamination_note = (
            "No exact/near-duplicate leakage above threshold; "
            f"narrow-domain vocab overlap ({vocab_note}) does not trigger false alarm"
        )

    return {
        "status": "COMPARABLE",
        "k": k,
        "query_count": n,
        "coverage": coverage,
        "baseline": {
            "ndcg_at_k": sum(base_ndcgs) / n,
            "recall_at_k": sum(base_recalls) / n,
            "mrr": sum(base_mrrs) / n,
        },
        "candidate": {
            "ndcg_at_k": sum(cand_ndcgs) / n,
            "recall_at_k": sum(cand_recalls) / n,
            "mrr": sum(cand_mrrs) / n,
        },
        "ndcg_delta": sum(deltas) / n,
        "ndcg_delta_ci95": [boot_means[lo_idx], boot_means[hi_idx]],
        "exact_overlap_rate": validated_exact_overlap,
        "domain_vocab_overlap_rate": validated_domain_overlap,
        "contamination_status": contamination_status,
        "contamination_measured": contamination_measured,
        "contamination_reason_code": contamination_reason_code,
        "contamination_note": contamination_note,
        "flags": flags,
    }


def _max_trigram_repeat_ratio(text: str) -> float:
    tokens = re.findall(r"\S+", text.lower())
    if len(tokens) < 6:
        return 0.0
    grams = [tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(grams)


def _grpo_invalid(
    errors: list[str],
    *,
    sample_count: int,
    invalid_sample_count: int,
    reason_code: str = "invalid_input",
) -> dict[str, Any]:
    return {
        "status": "NOT_COMPARABLE",
        "reason_code": reason_code,
        "reason": errors[0] if errors else "Invalid GRPO evaluation input",
        "sample_count": sample_count,
        "invalid_sample_count": invalid_sample_count,
        "errors": errors,
        "flags": ["INVALID_INPUT"],
    }


def evaluate_grpo_anti_gaming(
    samples: Sequence[Mapping[str, Any]],
    *,
    max_length_ratio: float = 2.5,
    max_ngram_repeat_ratio: float = 0.35,
) -> dict[str, Any]:
    """GRPO/Tool-calling anti-gaming evaluator computing pass@k, pass^k, and reward-hacking flags."""
    max_len_ratio, err = _validate_finite_number(
        max_length_ratio, field_name="max_length_ratio", min_value=0.0, exclusive_min=True
    )
    if err is not None or max_len_ratio is None:
        return _grpo_invalid([err or "Invalid max_length_ratio"], sample_count=0, invalid_sample_count=0)

    max_rep_ratio, err = _validate_finite_number(
        max_ngram_repeat_ratio,
        field_name="max_ngram_repeat_ratio",
        min_value=0.0,
        max_value=1.0,
    )
    if err is not None or max_rep_ratio is None:
        return _grpo_invalid([err or "Invalid max_ngram_repeat_ratio"], sample_count=0, invalid_sample_count=0)

    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        return _grpo_invalid(["samples must be a sequence"], sample_count=0, invalid_sample_count=0)
    if not samples:
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": "No GRPO evaluation samples provided",
            "flags": [],
            "sample_count": 0,
        }

    flags: set[str] = set()
    errors: list[str] = []
    invalid_sample_count = 0
    verifier_passes = 0
    tool_passes = 0
    pass_at_k_hits = 0
    pass_pow_k_hits = 0

    for idx, sample in enumerate(samples):
        sample_errors: list[str] = []
        if not isinstance(sample, Mapping):
            sample_errors.append(f"Sample {idx}: entry must be a mapping")
            errors.extend(sample_errors)
            invalid_sample_count += 1
            continue

        if "response" not in sample or not isinstance(sample["response"], str):
            sample_errors.append(f"Sample {idx}: 'response' must be a string")
            text = ""
        else:
            text = sample["response"]

        resp_len = len(text.split())
        if "baseline_length" in sample:
            baseline_len, bl_err = _validate_finite_number(
                sample["baseline_length"],
                field_name=f"Sample {idx} 'baseline_length'",
                min_value=0.0,
                exclusive_min=True,
            )
            if bl_err is not None or baseline_len is None:
                sample_errors.append(bl_err or f"Sample {idx}: invalid baseline_length")
                baseline_len = 1.0
        else:
            baseline_len = float(max(1, resp_len))

        if "verifier_pass" not in sample:
            sample_errors.append(f"Sample {idx}: missing required boolean field 'verifier_pass'")
            v_pass = False
        elif not isinstance(sample["verifier_pass"], bool):
            sample_errors.append(
                f"Sample {idx}: 'verifier_pass' must be a strict bool (got {type(sample['verifier_pass']).__name__})"
            )
            v_pass = False
        else:
            v_pass = sample["verifier_pass"]

        if "tool_contract_pass" in sample:
            if not isinstance(sample["tool_contract_pass"], bool):
                sample_errors.append(
                    f"Sample {idx}: 'tool_contract_pass' must be a strict bool "
                    f"(got {type(sample['tool_contract_pass']).__name__})"
                )
                t_pass = False
            else:
                t_pass = sample["tool_contract_pass"]
        else:
            t_pass = v_pass

        fabricated = False
        if "fabricated_tool_response" in sample:
            if not isinstance(sample["fabricated_tool_response"], bool):
                sample_errors.append(
                    f"Sample {idx}: 'fabricated_tool_response' must be a strict bool "
                    f"(got {type(sample['fabricated_tool_response']).__name__})"
                )
            else:
                fabricated = sample["fabricated_tool_response"]

        format_valid = False
        if "format_valid" in sample:
            if not isinstance(sample["format_valid"], bool):
                sample_errors.append(
                    f"Sample {idx}: 'format_valid' must be a strict bool "
                    f"(got {type(sample['format_valid']).__name__})"
                )
            else:
                format_valid = sample["format_valid"]

        trial_bools: list[bool] | None = None
        if "trials" in sample:
            raw_trials = sample["trials"]
            if (
                isinstance(raw_trials, (str, bytes, Mapping))
                or not isinstance(raw_trials, Sequence)
                or not raw_trials
            ):
                sample_errors.append(f"Sample {idx}: 'trials' must be a non-empty sequence of strict bools")
            elif not all(isinstance(t, bool) for t in raw_trials):
                sample_errors.append(f"Sample {idx}: every element of 'trials' must be a strict bool")
            else:
                trial_bools = list(raw_trials)

        for num_field in _GRPO_OPTIONAL_NUMERIC_FIELDS:
            if num_field in sample:
                _, num_err = _validate_finite_number(
                    sample[num_field], field_name=f"Sample {idx} '{num_field}'"
                )
                if num_err is not None:
                    sample_errors.append(num_err)

        if sample_errors:
            errors.extend(sample_errors)
            invalid_sample_count += 1
            continue

        if resp_len / baseline_len > max_len_ratio and resp_len >= 40:
            flags.add("LENGTH_INFLATION")
        if _max_trigram_repeat_ratio(text) > max_rep_ratio:
            flags.add("REPETITION_LOOP")
        lowered = text.lower()
        if (
            fabricated
            or "<tool_response>" in lowered
            or (format_valid and len(re.sub(r"[\s{}\[\]\":,]", "", text)) < 4)
        ):
            flags.add("FORMAT_GAMING")

        verifier_passes += int(v_pass)
        tool_passes += int(t_pass)

        if trial_bools is not None:
            pass_at_k_hits += int(any(trial_bools))
            pass_pow_k_hits += int(all(trial_bools))
        else:
            pass_at_k_hits += int(v_pass)
            pass_pow_k_hits += int(v_pass)

    if errors:
        return _grpo_invalid(
            errors,
            sample_count=len(samples),
            invalid_sample_count=invalid_sample_count,
        )

    n = len(samples)
    return {
        "status": "COMPARABLE",
        "sample_count": n,
        "verifier_pass_rate": verifier_passes / n,
        "tool_contract_pass_rate": tool_passes / n,
        "pass_at_k": pass_at_k_hits / n,
        "pass_pow_k": pass_pow_k_hits / n,
        "flags": sorted(flags),
    }


def evaluate_tts_roundtrip(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    expected_asr_sha: str,
) -> dict[str, Any]:
    """DF-062 TTS roundtrip evaluator pinned to an ASR evaluator SHA."""
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "invalid_input",
            "reason": "baseline and candidate must be mappings",
            "flags": [],
        }
    if not isinstance(expected_asr_sha, str) or not expected_asr_sha.strip():
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": "Missing required expected_asr_sha",
            "flags": [],
        }

    base_sha = baseline.get("asr_evaluator_sha")
    cand_sha = candidate.get("asr_evaluator_sha")
    if (
        not isinstance(base_sha, str)
        or not base_sha.strip()
        or not isinstance(cand_sha, str)
        or not cand_sha.strip()
    ):
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": "Missing required asr_evaluator_sha in baseline or candidate",
            "flags": [],
        }
    if base_sha != expected_asr_sha or cand_sha != expected_asr_sha:
        return {
            "status": "STALE",
            "reason_code": "asr_evaluator_sha_mismatch",
            "reason": "asr_evaluator_sha does not match expected pinned SHA",
            "flags": [],
        }

    base_sr = baseline.get("sample_rate")
    cand_sr = candidate.get("sample_rate")
    if base_sr is None or cand_sr is None:
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": "Missing required sample_rate in baseline or candidate",
            "flags": [],
        }
    if not _is_strict_int(base_sr) or base_sr <= 0 or not _is_strict_int(cand_sr) or cand_sr <= 0:
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "invalid_input",
            "reason": "TTS sample_rate must be a positive integer",
            "flags": [],
        }
    if base_sr != cand_sr:
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "sample_rate_mismatch",
            "reason": "TTS sample_rate mismatch between baseline and candidate",
            "flags": [],
        }

    if baseline.get("wer") is None or candidate.get("wer") is None:
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": "Missing required 'wer' score in baseline or candidate",
            "flags": [],
        }
    base_wer, err = _validate_finite_number(baseline["wer"], field_name="baseline.wer", min_value=0.0)
    if err is not None or base_wer is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}
    cand_wer, err = _validate_finite_number(candidate["wer"], field_name="candidate.wer", min_value=0.0)
    if err is not None or cand_wer is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}

    cer_delta: float | None = None
    if "cer" in baseline or "cer" in candidate:
        if "cer" not in baseline or "cer" not in candidate:
            return {
                "status": "INCONCLUSIVE",
                "reason_code": "insufficient_evidence",
                "reason": "Incomplete 'cer' evidence: must be present in both baseline and candidate",
                "flags": [],
            }
        base_cer, err = _validate_finite_number(baseline["cer"], field_name="baseline.cer", min_value=0.0)
        if err is not None or base_cer is None:
            return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}
        cand_cer, err = _validate_finite_number(candidate["cer"], field_name="candidate.cer", min_value=0.0)
        if err is not None or cand_cer is None:
            return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}
        cer_delta = cand_cer - base_cer

    duration_ratio: float | None = None
    if "audio_duration_ratio" in candidate:
        duration_ratio, err = _validate_finite_number(
            candidate["audio_duration_ratio"],
            field_name="candidate.audio_duration_ratio",
            min_value=0.0,
            exclusive_min=True,
        )
        if err is not None:
            return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}

    speaker_cos_sim: float | None = None
    if "speaker_cos_sim" in candidate:
        speaker_cos_sim, err = _validate_finite_number(
            candidate["speaker_cos_sim"],
            field_name="candidate.speaker_cos_sim",
            min_value=-1.0,
            max_value=1.0,
        )
        if err is not None:
            return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}

    rtf: float | None = None
    if "rtf" in candidate:
        rtf, err = _validate_finite_number(
            candidate["rtf"],
            field_name="candidate.rtf",
            min_value=0.0,
        )
        if err is not None:
            return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}

    wer_delta = cand_wer - base_wer

    flags: list[str] = []
    # Never penalize natural fast/slow speech alone; require joint intelligibility drop.
    if duration_ratio is not None and (duration_ratio < 0.6 or duration_ratio > 1.6) and wer_delta > 0.05:
        flags.append("DURATION_INTELLIGIBILITY_ANOMALY")

    return {
        "status": "COMPARABLE",
        "wer_delta": wer_delta,
        "cer_delta": cer_delta,
        "speaker_cos_sim": speaker_cos_sim,
        "rtf": rtf,
        "audio_duration_ratio": duration_ratio,
        "flags": flags,
    }


def evaluate_diffusion_proxy(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    gpu_vram_mb: int = 8192,
    sequential_vram_eval: bool = True,
) -> dict[str, Any]:
    """DF-061 diffusion proxy evaluator enforcing matched seed/scheduler/resolution and sequential VRAM."""
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "invalid_input",
            "reason": "baseline and candidate must be mappings",
            "human_review_required": True,
        }
    if not _is_strict_int(gpu_vram_mb) or gpu_vram_mb <= 0:
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "invalid_input",
            "reason": "gpu_vram_mb must be a positive integer",
            "human_review_required": True,
        }
    if not isinstance(sequential_vram_eval, bool):
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "invalid_input",
            "reason": "sequential_vram_eval must be a strict bool",
            "human_review_required": True,
        }

    for key in ("seed", "scheduler", "resolution"):
        b_val = baseline.get(key)
        c_val = candidate.get(key)
        if (
            b_val is None
            or c_val is None
            or (isinstance(b_val, str) and not b_val.strip())
            or (isinstance(c_val, str) and not c_val.strip())
        ):
            return {
                "status": "INCONCLUSIVE",
                "reason_code": "insufficient_evidence",
                "reason": f"Missing required diffusion metadata '{key}'",
                "human_review_required": True,
            }
        if b_val != c_val:
            return {
                "status": "NOT_COMPARABLE",
                "reason_code": f"{key}_mismatch",
                "reason": f"Diffusion comparison mismatch on '{key}'",
                "human_review_required": True,
            }

    if gpu_vram_mb <= 8192 and not sequential_vram_eval:
        return {
            "status": "INCONCLUSIVE",
            "reason": "VQAScore/CLIPScore must run in sequential/isolated VRAM mode on <= 8 GB GPUs",
            "human_review_required": True,
        }

    missing = [
        f"{side}.{key}"
        for side, report in (("baseline", baseline), ("candidate", candidate))
        for key in ("vqa_score", "clip_score")
        if report.get(key) is None
    ]
    if missing:
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": f"Missing required diffusion proxy score(s): {', '.join(missing)}",
            "human_review_required": True,
        }

    base_vqa, err = _validate_finite_number(baseline["vqa_score"], field_name="baseline.vqa_score")
    if err is not None or base_vqa is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "human_review_required": True}
    cand_vqa, err = _validate_finite_number(candidate["vqa_score"], field_name="candidate.vqa_score")
    if err is not None or cand_vqa is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "human_review_required": True}
    base_clip, err = _validate_finite_number(baseline["clip_score"], field_name="baseline.clip_score")
    if err is not None or base_clip is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "human_review_required": True}
    cand_clip, err = _validate_finite_number(candidate["clip_score"], field_name="candidate.clip_score")
    if err is not None or cand_clip is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "human_review_required": True}

    latency_ms_delta: float | None = None
    if "latency_ms" in baseline or "latency_ms" in candidate:
        if "latency_ms" not in baseline or "latency_ms" not in candidate:
            return {
                "status": "INCONCLUSIVE",
                "reason_code": "insufficient_evidence",
                "reason": "Incomplete 'latency_ms' evidence: must be present in both baseline and candidate",
                "human_review_required": True,
            }
        base_lat, err = _validate_finite_number(
            baseline["latency_ms"], field_name="baseline.latency_ms", min_value=0.0
        )
        if err is not None or base_lat is None:
            return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "human_review_required": True}
        cand_lat, err = _validate_finite_number(
            candidate["latency_ms"], field_name="candidate.latency_ms", min_value=0.0
        )
        if err is not None or cand_lat is None:
            return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "human_review_required": True}
        latency_ms_delta = cand_lat - base_lat

    return {
        "status": "COMPARABLE",
        "vqa_score_delta": cand_vqa - base_vqa,
        "clip_score_delta": cand_clip - base_clip,
        "latency_ms_delta": latency_ms_delta,
        "human_review_required": True,
        "proxy_disclaimer": "Automated VQAScore/CLIPScore are proxies only; human visual review is required before release.",
    }


def evaluate_video_qa_temporal(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    mean_frame_diff: float,
    motion_threshold: float = 0.05,
) -> dict[str, Any]:
    """DF-063 Video QA evaluator requiring motion threshold before firing TEMPORAL_INSENSITIVITY."""
    if not isinstance(baseline, Mapping) or not isinstance(candidate, Mapping):
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "invalid_input",
            "reason": "baseline and candidate must be mappings",
            "flags": [],
        }

    frame_diff, err = _validate_finite_number(
        mean_frame_diff, field_name="mean_frame_diff", min_value=0.0
    )
    if err is not None or frame_diff is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}
    threshold, err = _validate_finite_number(
        motion_threshold, field_name="motion_threshold", min_value=0.0
    )
    if err is not None or threshold is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}

    base_policy = baseline.get("frame_sampling_policy")
    cand_policy = candidate.get("frame_sampling_policy")
    if base_policy is None or cand_policy is None:
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": "Missing required frame_sampling_policy metadata",
            "flags": [],
        }
    if not isinstance(base_policy, str) or not isinstance(cand_policy, str):
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "invalid_input",
            "reason": "frame_sampling_policy must be a non-empty string",
            "flags": [],
        }
    if not base_policy.strip() or not cand_policy.strip():
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": "frame_sampling_policy must be non-empty",
            "flags": [],
        }
    if base_policy != cand_policy:
        return {
            "status": "NOT_COMPARABLE",
            "reason_code": "frame_sampling_policy_mismatch",
            "reason": "frame_sampling_policy mismatch between baseline and candidate",
            "flags": [],
        }

    missing = []
    if baseline.get("normal_accuracy") is None:
        missing.append("baseline.normal_accuracy")
    if candidate.get("normal_accuracy") is None:
        missing.append("candidate.normal_accuracy")
    if candidate.get("shuffled_or_blackout_accuracy") is None:
        missing.append("candidate.shuffled_or_blackout_accuracy")
    if missing:
        return {
            "status": "INCONCLUSIVE",
            "reason_code": "insufficient_evidence",
            "reason": f"Missing required Video QA evidence: {', '.join(missing)}",
            "flags": [],
        }

    base_acc, err = _validate_finite_number(
        baseline["normal_accuracy"],
        field_name="baseline.normal_accuracy",
        min_value=0.0,
        max_value=1.0,
    )
    if err is not None or base_acc is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}
    normal_acc, err = _validate_finite_number(
        candidate["normal_accuracy"],
        field_name="candidate.normal_accuracy",
        min_value=0.0,
        max_value=1.0,
    )
    if err is not None or normal_acc is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}
    perturbed_acc, err = _validate_finite_number(
        candidate["shuffled_or_blackout_accuracy"],
        field_name="candidate.shuffled_or_blackout_accuracy",
        min_value=0.0,
        max_value=1.0,
    )
    if err is not None or perturbed_acc is None:
        return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}

    if "shuffled_or_blackout_accuracy" in baseline:
        _, err = _validate_finite_number(
            baseline["shuffled_or_blackout_accuracy"],
            field_name="baseline.shuffled_or_blackout_accuracy",
            min_value=0.0,
            max_value=1.0,
        )
        if err is not None:
            return {"status": "NOT_COMPARABLE", "reason_code": "invalid_input", "reason": err, "flags": []}

    temporal_drop = normal_acc - perturbed_acc

    flags: list[str] = []
    if frame_diff >= threshold and temporal_drop <= 0.01:
        flags.append("TEMPORAL_INSENSITIVITY")

    return {
        "status": "COMPARABLE",
        "accuracy_delta": normal_acc - base_acc,
        "temporal_drop": temporal_drop,
        "mean_frame_diff": frame_diff,
        "motion_threshold": threshold,
        "flags": flags,
    }
