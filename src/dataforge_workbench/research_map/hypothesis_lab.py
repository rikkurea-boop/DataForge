"""DF-140: Level C controlled new hypothesis exploration lab.

Offline-safe, deterministic, and fail-closed:
- Persists per-experiment state and immutable audit history atomically at
  `<workspace>/research_map/hypothesis_lab/<project_id>/<experiment_id>.json`
  with `LocalFileLock`, symlink rejection, and `expected_revision` CAS.
- Intakes structured proposals directly or from DF-155 Mode C `pending_df140`
  ledger entries, enforcing a small finite `BudgetLimit` (hard ceiling unless
  explicitly overridden by human approval).
- Blocks deep weight surgery requests with `deferred_waiting_df116` (waits on
  DF-116).
- Enforces independent evaluator separation (`evaluator_author != hypothesis_author`,
  `eval_digest != train/tuning dataset digest`) and exact baseline comparison on
  the same `eval_digest` and `scoring_version`.
- Rejects forbidden novelty/invention labels and agent/MCP self-approval.
- Optionally verifies DF-138 proof receipts via `verify_proof_receipt_integrity`;
  tampered/invalid proofs downgrade verdict to `UNVERIFIED` / `rejected_invalid_proof`.
- Classifies outcomes honestly using `discovery.evaluate_statistical_claim`
  (when paired observations / p-values / seed manifest are provided) or
  deterministic delta comparison, automatically recording negative results via
  `discovery.append_negative_result` for `not_supported`, `regressed`, and
  `budget_exhausted`.
- Always attaches a tamper-evident DF-126 `verification_scope` with honest
  `not_checked` entries and keeps `model_swap_triggered=False`,
  `auto_promoted=False` (preserving DF-127 swap gate boundaries).
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..impact.verification_scope import (
    build_verification_scope,
    validate_verification_scope,
)
from ..state.locks import LocalFileLock
from ..studio.models import atomic_write_text
from ..verification_core import (
    VerificationBundle,
    VerificationRequest,
    evaluate_bundle,
)
from .conflict_resolution import BudgetLimit, load_conflict_ledger
from .discovery import (
    NegativeResultRecord,
    SeedManifest,
    StatisticalAnalysisPlan,
    append_negative_result,
    evaluate_statistical_claim,
    holm_bonferroni_adjust,
)
from .formal_gate import verify_proof_receipt_integrity
from .schema import workspace_path
from .store import RevisionConflictError

HYPOTHESIS_LAB_SCHEMA_VERSION = "1.0"

DEFAULT_MAX_BUDGET_CEILING: dict[str, float | int] = {
    "max_cost_usd": 50.0,
    "max_minutes": 120.0,
    "max_runs": 20,
    "max_vram_gb": 48.0,
}

DEEP_WEIGHT_SURGERY_OPS = frozenset(
    {
        "weight_surgery",
        "deep_weight_surgery",
        "deep_weight_edit",
        "raw_weight_patch",
        "direct_tensor_edit",
        "in_place_weight_mutation",
        "layer_surgery",
        "raw_weights_edit",
        "tensor_surgery",
        # DF-116 provides a separate merge UI; the core lab engine keeps these blocked.
        "weight_merge",
        "weight_merging",
        "merge_stack",
        "model_merge",
        "tensor_merge",
        "lora_surgery",
        "spectral_surgery",
        "tsv_m",
        "iso_c",
        "ties",
        "dare",
        "laser",
        "rank_reduction",
    }
)

FORBIDDEN_NOVELTY_LABELS = frozenset(
    {
        "invention",
        "novel_invention",
        "new_invention",
        "breakthrough",
        "phát minh",
        "phat minh",
    }
)

NEGATIVE_RESULT_OUTCOMES = frozenset({"not_supported", "regressed", "budget_exhausted"})

VALID_EXPERIMENT_STATUSES = frozenset(
    {
        "proposed",
        "approved",
        "deferred_waiting_df116",
        "supported",
        "inconclusive",
        "not_supported",
        "regressed",
        "UNVERIFIED",
        "budget_exhausted",
        "rejected_invalid_proof",
    }
)

BASE_NOT_CHECKED = (
    "deep_weight_surgery_df116",
    "production_model_swap",
    "real_gpu_hardware",
)

_SAFE_ID_RE = re.compile(r"[\w-][\w.-]*")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PLACEHOLDER_MODEL_SHA256 = "0" * 64


class HypothesisLabError(ValueError):
    """Fail-closed DF-140 error carrying a machine-readable reason `code`."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=True,
    )
    return _sha256_text(encoded)


def _norm_token(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _check_id(value: str, label: str = "ID") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise HypothesisLabError("invalid_id", f"Invalid {label}: {value!r}")
    return value


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HypothesisLabError("invalid_field", f"{label} must be a non-empty string")
    return value.strip()


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise HypothesisLabError(
            "invalid_digest",
            f"{label} must be a 64-character lowercase hexadecimal SHA-256 digest",
        )
    cleaned = value.strip().lower()
    if _SHA256_RE.fullmatch(cleaned) is None:
        raise HypothesisLabError(
            "invalid_digest",
            f"{label} must be a 64-character lowercase hexadecimal SHA-256 digest",
        )
    return cleaned


def _optional_sha256(value: Any, label: str) -> str:
    if value is None or value == "":
        return ""
    return _require_sha256(value, label)


def _require_finite_number(value: Any, label: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HypothesisLabError("invalid_measurement", f"{label} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise HypothesisLabError("invalid_measurement", f"{label} must be a finite number")
    if non_negative and num < 0:
        raise HypothesisLabError("invalid_measurement", f"{label} must be non-negative")
    return num


def _optional_finite_number(
    value: Any, label: str, *, non_negative: bool = False
) -> float | None:
    if value is None:
        return None
    return _require_finite_number(value, label, non_negative=non_negative)


def _validate_novelty_label(novelty_label: str, *, is_invention: bool = False) -> str:
    if type(is_invention) is not bool:
        raise HypothesisLabError("invalid_field", "is_invention must be a boolean")
    if is_invention:
        raise HypothesisLabError(
            "forbidden_novelty_label",
            "Unverified hypotheses cannot be labeled as inventions (is_invention=True is forbidden).",
        )
    label_clean = _require_text(novelty_label, "novelty_label")
    label_norm = _norm_token(label_clean)
    if label_norm in FORBIDDEN_NOVELTY_LABELS:
        raise HypothesisLabError(
            "forbidden_novelty_label",
            f"novelty_label '{novelty_label}' is forbidden: do not claim invention or breakthrough.",
        )
    return label_clean


def _detect_deep_weight_surgery(
    *,
    weight_surgery_requested: bool,
    requested_ops: Sequence[str] | None,
) -> list[str]:
    if type(weight_surgery_requested) is not bool:
        raise HypothesisLabError(
            "invalid_field", "weight_surgery_requested must be a boolean"
        )
    reasons: list[str] = []
    if weight_surgery_requested:
        reasons.append("weight_surgery_requested=True")
    for raw_op in requested_ops or ():
        if not isinstance(raw_op, str):
            raise HypothesisLabError(
                "invalid_field", "requested_ops entries must be strings"
            )
        norm_op = _norm_token(raw_op).replace("-", "_").replace(" ", "_")
        if (
            norm_op in DEEP_WEIGHT_SURGERY_OPS
            or "weight_surgery" in norm_op
            or "weight_merge" in norm_op
            or "merge_stack" in norm_op
        ):
            reasons.append(f"op:{raw_op.strip()}")
    return sorted(set(reasons))


def _check_budget_ceiling(
    budget: BudgetLimit,
    *,
    ceiling: Mapping[str, float | int] = DEFAULT_MAX_BUDGET_CEILING,
    human_override_approved: bool = False,
) -> list[str]:
    breaches: list[str] = []
    for key in ("max_cost_usd", "max_minutes", "max_runs", "max_vram_gb"):
        val = getattr(budget, key)
        cap = ceiling.get(key)
        if val is not None and cap is not None and val > cap:
            breaches.append(f"{key}={val} exceeds Level C ceiling {cap}")
    if breaches and not human_override_approved:
        raise HypothesisLabError(
            "budget_ceiling_exceeded",
            "Budget exceeds small finite Level C ceiling without explicit human override: "
            + "; ".join(breaches),
        )
    return breaches


def _check_budget_exhausted_state(
    usage: Mapping[str, Any], limit: Mapping[str, Any]
) -> list[str]:
    breaches: list[str] = []
    max_cost = limit.get("max_cost_usd")
    if max_cost is not None and float(usage["spent_cost_usd"]) >= float(max_cost):
        breaches.append(f"cost_usd {usage['spent_cost_usd']} reached limit {max_cost}")
    max_minutes = limit.get("max_minutes")
    if max_minutes is not None and float(usage["spent_minutes"]) >= float(max_minutes):
        breaches.append(f"minutes {usage['spent_minutes']} reached limit {max_minutes}")
    max_runs = limit.get("max_runs")
    if max_runs is not None and int(usage["runs_used"]) >= int(max_runs):
        breaches.append(f"runs {usage['runs_used']} reached limit {max_runs}")
    max_vram = limit.get("max_vram_gb")
    if max_vram is not None and float(usage["peak_vram_gb"]) > float(max_vram):
        breaches.append(
            f"peak_vram_gb {usage['peak_vram_gb']} exceeded limit {max_vram}"
        )
    return breaches


def _check_budget_overrun(
    usage: Mapping[str, Any], limit: Mapping[str, Any]
) -> list[str]:
    """Check whether a completed run strictly exceeded declared finite caps."""
    breaches: list[str] = []
    max_cost = limit.get("max_cost_usd")
    if max_cost is not None and float(usage["spent_cost_usd"]) > float(max_cost):
        breaches.append(
            f"cost_usd {usage['spent_cost_usd']} exceeded limit {max_cost}"
        )
    max_minutes = limit.get("max_minutes")
    if max_minutes is not None and float(usage["spent_minutes"]) > float(max_minutes):
        breaches.append(
            f"minutes {usage['spent_minutes']} exceeded limit {max_minutes}"
        )
    max_runs = limit.get("max_runs")
    if max_runs is not None and int(usage["runs_used"]) > int(max_runs):
        breaches.append(f"runs {usage['runs_used']} exceeded limit {max_runs}")
    max_vram = limit.get("max_vram_gb")
    if max_vram is not None and float(usage["peak_vram_gb"]) > float(max_vram):
        breaches.append(
            f"peak_vram_gb {usage['peak_vram_gb']} exceeded limit {max_vram}"
        )
    return breaches


@dataclass
class IndependentEvaluatorSpec:
    evaluator_id: str
    evaluator_author: str
    eval_digest: str
    scoring_version: str
    held_out_eval_id: str
    train_dataset_digest: str = ""
    tuning_dataset_digests: list[str] = field(default_factory=list)
    eval_split: str = "held_out"

    def __post_init__(self) -> None:
        self.evaluator_id = _check_id(self.evaluator_id, "evaluator_id")
        self.evaluator_author = _require_text(self.evaluator_author, "evaluator_author")
        self.eval_digest = _require_sha256(self.eval_digest, "eval_digest")
        self.scoring_version = _require_text(self.scoring_version, "scoring_version")
        self.held_out_eval_id = _check_id(self.held_out_eval_id, "held_out_eval_id")
        self.train_dataset_digest = _optional_sha256(
            self.train_dataset_digest, "train_dataset_digest"
        )
        if not isinstance(self.tuning_dataset_digests, list):
            raise HypothesisLabError(
                "invalid_field", "tuning_dataset_digests must be a list of SHA-256 digests"
            )
        self.tuning_dataset_digests = [
            _require_sha256(d, f"tuning_dataset_digests[{idx}]")
            for idx, d in enumerate(self.tuning_dataset_digests)
        ]
        self.eval_split = _require_text(self.eval_split, "eval_split")

    @classmethod
    def from_dict(
        cls, raw: IndependentEvaluatorSpec | Mapping[str, Any]
    ) -> IndependentEvaluatorSpec:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise HypothesisLabError(
                "invalid_field", "evaluator must be an IndependentEvaluatorSpec or mapping"
            )
        return cls(**dict(raw))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BaselineSpec:
    baseline_method_id: str
    description: str = ""
    eval_digest: str = ""
    scoring_version: str = ""
    baseline_score: float | None = None
    baseline_observations: list[float] | None = None
    higher_is_better: bool = True

    def __post_init__(self) -> None:
        self.baseline_method_id = _check_id(
            self.baseline_method_id, "baseline_method_id"
        )
        if not isinstance(self.description, str):
            raise HypothesisLabError("invalid_field", "description must be a string")
        self.description = self.description.strip()
        self.eval_digest = _optional_sha256(self.eval_digest, "baseline.eval_digest")
        if not isinstance(self.scoring_version, str):
            raise HypothesisLabError(
                "invalid_field", "baseline.scoring_version must be a string"
            )
        self.scoring_version = self.scoring_version.strip()
        self.baseline_score = _optional_finite_number(
            self.baseline_score, "baseline_score"
        )
        if self.baseline_observations is not None:
            if not isinstance(self.baseline_observations, list):
                raise HypothesisLabError(
                    "invalid_measurement", "baseline_observations must be a list of numbers"
                )
            self.baseline_observations = [
                _require_finite_number(v, f"baseline_observations[{idx}]")
                for idx, v in enumerate(self.baseline_observations)
            ]
        if type(self.higher_is_better) is not bool:
            raise HypothesisLabError(
                "invalid_field", "higher_is_better must be a boolean"
            )

    @classmethod
    def from_dict(cls, raw: BaselineSpec | Mapping[str, Any]) -> BaselineSpec:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise HypothesisLabError(
                "invalid_field", "baseline must be a BaselineSpec or mapping"
            )
        return cls(**dict(raw))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _lab_root(workspace_root: Path | str) -> Path:
    root = Path(workspace_root).resolve()
    directory = root / "research_map" / "hypothesis_lab"
    if directory.parent.is_symlink() or directory.is_symlink():
        raise HypothesisLabError("unsafe_path", "Symlink in hypothesis_lab directory")
    return workspace_path(directory, root)


def _project_dir(workspace_root: Path | str, project_id: str) -> Path:
    pid = _check_id(project_id, "project_id")
    root = Path(workspace_root).resolve()
    directory = _lab_root(root) / pid
    if directory.is_symlink():
        raise HypothesisLabError("unsafe_path", "Symlink in project hypothesis_lab directory")
    return workspace_path(directory, root)


def _experiment_path(
    workspace_root: Path | str, project_id: str, experiment_id: str, suffix: str = ".json"
) -> Path:
    eid = _check_id(experiment_id, "experiment_id")
    root = Path(workspace_root).resolve()
    target = _project_dir(root, project_id) / f"{eid}{suffix}"
    if target.is_symlink():
        raise HypothesisLabError("unsafe_path", "Symlink in experiment path")
    return workspace_path(target, root)


def _load_experiment_unlocked(
    path: Path, project_id: str, experiment_id: str
) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != HYPOTHESIS_LAB_SCHEMA_VERSION
        or data.get("project_id") != project_id
        or data.get("experiment_id") != experiment_id
        or not isinstance(data.get("audit_log"), list)
        or not isinstance(data.get("idempotency_index"), dict)
    ):
        raise HypothesisLabError(
            "schema_error",
            "Unsupported hypothesis_lab schema or mismatched project/experiment ID",
        )
    return data


def _write_experiment(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path,
        json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2),
    )


def _public_snapshot(record: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(record))


def _check_idempotency_replay(
    record: Mapping[str, Any], idempotency_key: str, expected_action: str
) -> dict[str, Any] | None:
    entry = record.get("idempotency_index", {}).get(idempotency_key)
    if entry is None:
        return None
    if entry.get("action") != expected_action:
        raise HypothesisLabError(
            "idempotency_conflict",
            f"idempotency_key '{idempotency_key}' was already used for action "
            f"'{entry.get('action')}', not '{expected_action}'",
        )
    return copy.deepcopy(entry["response"])


def _validate_evaluator_separation(
    *,
    hypothesis_author: str,
    evaluator: IndependentEvaluatorSpec,
    baseline: BaselineSpec | None,
    train_dataset_digest: str = "",
    tuning_dataset_digests: Sequence[str] = (),
) -> tuple[bool, list[str]]:
    """Enforce author separation, train/eval digest disjointness, and baseline parity.

    Returns `(holdout_isolated, extra_not_checked)`.
    Raises `HypothesisLabError` fail-closed on any violation.
    """
    if _norm_token(evaluator.evaluator_author) == _norm_token(hypothesis_author):
        raise HypothesisLabError(
            "self_evaluation_rejected",
            f"Independent evaluator required: evaluator_author '{evaluator.evaluator_author}' "
            f"cannot equal hypothesis_author '{hypothesis_author}'.",
        )

    forbidden_digests: set[str] = set()
    if evaluator.train_dataset_digest:
        forbidden_digests.add(evaluator.train_dataset_digest)
    for d in evaluator.tuning_dataset_digests:
        forbidden_digests.add(d)
    if train_dataset_digest:
        forbidden_digests.add(_require_sha256(train_dataset_digest, "train_dataset_digest"))
    for idx, d in enumerate(tuning_dataset_digests):
        forbidden_digests.add(_require_sha256(d, f"tuning_dataset_digests[{idx}]"))

    for digest in sorted(forbidden_digests):
        if hmac.compare_digest(evaluator.eval_digest, digest):
            raise HypothesisLabError(
                "data_leakage_rejected",
                "eval_digest matches a training/tuning dataset digest; held-out evaluation required.",
            )

    if baseline is not None:
        if baseline.eval_digest and not hmac.compare_digest(
            baseline.eval_digest, evaluator.eval_digest
        ):
            raise HypothesisLabError(
                "baseline_eval_mismatch",
                "Baseline comparison must use the exact same eval_digest as the independent evaluator.",
            )
        if baseline.scoring_version and baseline.scoring_version != evaluator.scoring_version:
            raise HypothesisLabError(
                "baseline_scoring_mismatch",
                f"Baseline scoring_version '{baseline.scoring_version}' does not match "
                f"evaluator scoring_version '{evaluator.scoring_version}'.",
            )

    if forbidden_digests:
        return True, []
    return False, ["train_eval_digest_cross_check_missing"]


def _verify_eval_output_integrity(
    *,
    raw_eval: Mapping[str, Any],
    evaluator: IndependentEvaluatorSpec,
    baseline: BaselineSpec,
) -> None:
    """Fail-closed integrity checks on evaluator output before comparing against control."""
    if "eval_digest" in raw_eval and not hmac.compare_digest(
        _require_sha256(raw_eval["eval_digest"], "eval_result.eval_digest"),
        evaluator.eval_digest,
    ):
        raise HypothesisLabError(
            "eval_digest_mismatch",
            "Evaluator output eval_digest does not match declared IndependentEvaluatorSpec.",
        )
    if (
        "scoring_version" in raw_eval
        and str(raw_eval["scoring_version"]).strip() != evaluator.scoring_version
    ):
        raise HypothesisLabError(
            "scoring_version_mismatch",
            "Evaluator output scoring_version does not match declared IndependentEvaluatorSpec.",
        )
    if "holdout_isolated" in raw_eval and raw_eval["holdout_isolated"] is not True:
        raise HypothesisLabError(
            "data_leakage_rejected",
            "Evaluator reported holdout_isolated=False; held-out evaluation is required.",
        )
    if "eval_split" in raw_eval and _norm_token(raw_eval["eval_split"]) != _norm_token(
        evaluator.eval_split
    ):
        raise HypothesisLabError(
            "eval_split_mismatch",
            f"Evaluator output eval_split {raw_eval['eval_split']!r} does not match "
            f"declared eval_split {evaluator.eval_split!r}.",
        )
    forbidden_eval_digests: list[str] = []
    if raw_eval.get("train_dataset_digest"):
        forbidden_eval_digests.append(
            _require_sha256(raw_eval["train_dataset_digest"], "eval_result.train_dataset_digest")
        )
    raw_tuning = raw_eval.get("tuning_dataset_digests")
    if raw_tuning is not None:
        if not isinstance(raw_tuning, list):
            raise HypothesisLabError(
                "invalid_field", "eval_result.tuning_dataset_digests must be a list of SHA-256 digests"
            )
        forbidden_eval_digests.extend(
            _require_sha256(d, f"eval_result.tuning_dataset_digests[{idx}]")
            for idx, d in enumerate(raw_tuning)
        )
    for digest in forbidden_eval_digests:
        if hmac.compare_digest(evaluator.eval_digest, digest):
            raise HypothesisLabError(
                "data_leakage_rejected",
                "Evaluator output reports a training/tuning digest matching eval_digest.",
            )
    if "baseline_eval_digest" in raw_eval and not hmac.compare_digest(
        _require_sha256(raw_eval["baseline_eval_digest"], "eval_result.baseline_eval_digest"),
        evaluator.eval_digest,
    ):
        raise HypothesisLabError(
            "baseline_eval_mismatch",
            "Baseline evaluation digest in evaluator output does not match eval_digest.",
        )
    if (
        "baseline_scoring_version" in raw_eval
        and str(raw_eval["baseline_scoring_version"]).strip() != evaluator.scoring_version
    ):
        raise HypothesisLabError(
            "baseline_scoring_mismatch",
            "Baseline scoring_version in evaluator output does not match evaluator scoring_version.",
        )
    if (
        "baseline_method_id" in raw_eval
        and _norm_token(raw_eval["baseline_method_id"])
        != _norm_token(baseline.baseline_method_id)
    ):
        raise HypothesisLabError(
            "baseline_method_mismatch",
            f"Evaluator output baseline_method_id {raw_eval['baseline_method_id']!r} does not "
            f"match declared baseline '{baseline.baseline_method_id}'.",
        )


def _run_independent_verification(
    *,
    root: Path,
    run_id: str,
    scope: Mapping[str, Any],
    proof_receipt: Mapping[str, Any] | None = None,
    current_implementation_sha256: str | None = None,
) -> dict[str, Any]:
    """Invoke pure-stdlib `verification_core.evaluate_bundle` independently."""
    artifact_hashes = {
        str(inp["path_or_id"]): str(inp["sha256"])
        for inp in scope.get("inputs") or ()
        if isinstance(inp, Mapping) and inp.get("path_or_id") and inp.get("sha256")
    }
    evidence_hashes = {
        str(ref["id"]): str(ref["sha256"])
        for ref in scope.get("evidence_refs") or ()
        if isinstance(ref, Mapping) and ref.get("id") and ref.get("sha256")
    }
    requests: list[VerificationRequest] = [
        VerificationRequest(
            request_id=f"{run_id}-scope",
            kind="scope",
            payload={"scope": dict(scope)},
            artifact_hashes=artifact_hashes or None,
            evidence_hashes=evidence_hashes or None,
            strict=True,
        )
    ]
    if isinstance(proof_receipt, Mapping):
        requests.append(
            VerificationRequest(
                request_id=f"{run_id}-receipt",
                kind="receipt",
                payload={"receipt": dict(proof_receipt)},
                workspace_root=str(root),
                current_implementation_sha256=current_implementation_sha256,
                strict=True,
            )
        )
    bundle = VerificationBundle(bundle_id=f"df140-{run_id}", requests=tuple(requests))
    report = evaluate_bundle(bundle)
    return {
        "engine": "verification_core",
        "bundle_id": report.bundle_id,
        "verdict": report.verdict,
        "ok": bool(report.ok),
        "content_sha256": report.content_sha256,
        "blocking_reasons": list(report.blocking_reasons),
        "not_checked": list(report.not_checked),
    }


def _build_lab_verification_scope(
    *,
    method: str,
    verdict: str,
    sample_count: int,
    evaluator: IndependentEvaluatorSpec | None,
    baseline: BaselineSpec | None,
    evidence_payload: Mapping[str, Any],
    evidence_id: str,
    holdout_isolated: bool,
    model_id: str = "unspecified_model",
    model_sha256: str = "",
    train_dataset_digest: str = "",
    extra_not_checked: Sequence[str] = (),
    assumptions: Sequence[str] = (),
) -> dict[str, Any]:
    not_checked = set(BASE_NOT_CHECKED)
    not_checked.update(extra_not_checked)

    effective_model_sha = model_sha256
    if effective_model_sha:
        effective_model_sha = _require_sha256(effective_model_sha, "model_sha256")
    else:
        effective_model_sha = _PLACEHOLDER_MODEL_SHA256
        not_checked.add("model_sha256_placeholder")

    inputs: list[dict[str, Any]] = []
    if evaluator is not None:
        inputs.append(
            {
                "role": "eval_dataset",
                "path_or_id": evaluator.held_out_eval_id,
                "sha256": evaluator.eval_digest,
            }
        )
    if baseline is not None:
        inputs.append(
            {
                "role": "baseline_method",
                "path_or_id": baseline.baseline_method_id,
                "sha256": _sha256_json(
                    {
                        "baseline_method_id": baseline.baseline_method_id,
                        "eval_digest": baseline.eval_digest,
                        "scoring_version": baseline.scoring_version,
                    }
                ),
            }
        )
    if train_dataset_digest:
        inputs.append(
            {
                "role": "train_dataset",
                "path_or_id": "train_dataset",
                "sha256": _require_sha256(train_dataset_digest, "train_dataset_digest"),
            }
        )

    evidence_digest = _sha256_json(evidence_payload)
    evidence_refs = [
        {
            "id": evidence_id,
            "kind": "hypothesis_lab_record",
            "sha256": evidence_digest,
        }
    ]
    versions = {
        "app_version": f"dataforge-hypothesis-lab-{HYPOTHESIS_LAB_SCHEMA_VERSION}",
        "model_id": model_id.strip() or "unspecified_model",
        "model_sha256": effective_model_sha,
        "dataset_version": evaluator.held_out_eval_id if evaluator else "not_evaluated",
        "evaluator_version": evaluator.scoring_version if evaluator else "not_evaluated",
    }
    scope = build_verification_scope(
        method=method,
        inputs=inputs,
        versions=versions,
        assumptions=list(assumptions)
        or ["Offline deterministic Level C hypothesis evaluation; no model swap performed."],
        sample_count=sample_count,
        split=evaluator.eval_split if evaluator else "not_evaluated",
        holdout_isolated=holdout_isolated,
        not_checked=sorted(not_checked),
        verdict=verdict,
        evidence_refs=evidence_refs,
    )
    return validate_verification_scope(scope, verify_digest=True)


def _record_negative_if_needed(
    root: Path,
    project_id: str,
    *,
    record: Mapping[str, Any],
    run_id: str,
    outcome: str,
    reason_code: str,
    summary: str,
    metrics: Mapping[str, Any],
) -> dict[str, Any] | None:
    if outcome not in NEGATIVE_RESULT_OUTCOMES:
        return None
    experiment_id = str(record["experiment_id"])
    claim_id = str(record["hypothesis"].get("claim_id") or experiment_id)
    hypothesis_id = str(record["hypothesis"]["hypothesis_id"])
    neg_id = "neg-" + _sha256_text(f"{experiment_id}|{run_id}|{outcome}")[:12]
    scientific_outcome = (
        "refuted"
        if outcome == "regressed"
        else ("null_result" if outcome == "not_supported" else "inconclusive")
    )
    neg_record = NegativeResultRecord(
        id=neg_id,
        claim_id=claim_id,
        hypothesis_id=hypothesis_id,
        summary=summary,
        reason_code=reason_code,
        metrics=dict(metrics),
        reproduction_status="failed",
        scientific_outcome=scientific_outcome,
    )
    return append_negative_result(root, project_id, neg_record)


def _make_hypothesis_id(statement: str, prediction: str, falsifiable_test: str, baseline_control: str) -> str:
    digest = _sha256_json(
        {
            "statement": _norm_token(statement),
            "prediction": _norm_token(prediction),
            "test": _norm_token(falsifiable_test),
            "baseline": _norm_token(baseline_control),
        }
    )[:12]
    return f"hyp-{digest}"


def _make_experiment_id(project_id: str, hypothesis_id: str, idempotency_key: str) -> str:
    digest = _sha256_text(f"{project_id}|{hypothesis_id}|{idempotency_key}")[:12]
    return f"exp-{digest}"


def _classify_comparison(
    *,
    baseline: BaselineSpec,
    eval_output: Mapping[str, Any],
    min_improvement: float = 0.0,
    regression_tolerance: float = 1e-12,
    statistical_plan: StatisticalAnalysisPlan | None = None,
    seed_manifest: SeedManifest | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Deterministically compare candidate measurements against baseline."""
    cand_obs_raw = eval_output.get("candidate_observations")
    base_obs_raw = eval_output.get("baseline_observations", baseline.baseline_observations)
    cand_score = _optional_finite_number(eval_output.get("candidate_score"), "candidate_score")
    base_score = _optional_finite_number(
        eval_output.get("baseline_score", baseline.baseline_score), "baseline_score"
    )
    higher_is_better = bool(eval_output.get("higher_is_better", baseline.higher_is_better))
    p_values_raw = eval_output.get("p_values")

    has_obs = cand_obs_raw is not None or base_obs_raw is not None
    if has_obs:
        if cand_obs_raw is None or base_obs_raw is None:
            return (
                "UNVERIFIED",
                "missing_paired_measurements",
                {
                    "sample_count": 0,
                    "statistically_verified": False,
                    "higher_is_better": higher_is_better,
                    "missing": "baseline_observations" if base_obs_raw is None else "candidate_observations",
                },
            )
        if not isinstance(cand_obs_raw, list) or not isinstance(base_obs_raw, list):
            raise HypothesisLabError(
                "invalid_paired_observations",
                "candidate_observations and baseline_observations must be lists",
            )
        cand_obs = [
            _require_finite_number(v, f"candidate_observations[{i}]")
            for i, v in enumerate(cand_obs_raw)
        ]
        base_obs = [
            _require_finite_number(v, f"baseline_observations[{i}]")
            for i, v in enumerate(base_obs_raw)
        ]
        if len(cand_obs) != len(base_obs):
            raise HypothesisLabError(
                "invalid_paired_observations",
                f"Paired observations length mismatch: candidate={len(cand_obs)}, baseline={len(base_obs)}",
            )
        if not cand_obs:
            return (
                "UNVERIFIED",
                "missing_paired_measurements",
                {
                    "sample_count": 0,
                    "statistically_verified": False,
                    "higher_is_better": higher_is_better,
                },
            )
        mean_cand = sum(cand_obs) / len(cand_obs)
        mean_base = sum(base_obs) / len(base_obs)
        diffs = [
            (c - b) if higher_is_better else (b - c)
            for c, b in zip(cand_obs, base_obs, strict=True)
        ]
        effective_delta = sum(diffs) / len(diffs)
        raw_delta = mean_cand - mean_base
        wins = sum(1 for d in diffs if d > regression_tolerance)
        losses = sum(1 for d in diffs if d < -regression_tolerance)
        ties = len(diffs) - wins - losses
        metrics: dict[str, Any] = {
            "sample_count": len(diffs),
            "baseline_mean": round(mean_base, 8),
            "candidate_mean": round(mean_cand, 8),
            "delta": round(raw_delta, 8),
            "effective_delta": round(effective_delta, 8),
            "higher_is_better": higher_is_better,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "statistically_verified": False,
        }

        if p_values_raw is not None:
            if not isinstance(p_values_raw, list):
                raise HypothesisLabError("invalid_field", "p_values must be a list of floats")
            p_values = [float(p) for p in p_values_raw]
            eff_plan = statistical_plan or StatisticalAnalysisPlan(
                primary_metric="score",
                weighting_mode="macro_benchmark",
                alpha=0.05,
                min_seeds=2,
            )
            eff_manifest = seed_manifest or SeedManifest(
                seeds=list(range(len(diffs))),
                completed_seeds=list(range(len(diffs))),
            )
            stat_result = evaluate_statistical_claim(
                seed_manifest=eff_manifest, p_values=p_values, plan=eff_plan
            )
            metrics["statistical_evaluation"] = stat_result
            metrics["adjusted_p_values"] = stat_result["adjusted_p_values"]
            metrics["statistically_verified"] = bool(stat_result["statistically_verified"])
            if effective_delta < -regression_tolerance:
                return "regressed", "regressed_vs_baseline", metrics
            if stat_result["reason_code"] == "insufficient_seeds":
                return "inconclusive", "insufficient_seeds", metrics
            if stat_result["statistically_verified"] and effective_delta > min_improvement:
                return "supported", "statistically_supported_over_baseline", metrics
            return "not_supported", str(stat_result["reason_code"]), metrics

        if len(diffs) == 1:
            return "inconclusive", "single_observation_inconclusive", metrics
        if seed_manifest is not None and not seed_manifest.meets_statistical_minimum(
            statistical_plan.min_seeds if statistical_plan else 2
        ):
            return "inconclusive", "insufficient_seeds", metrics
        if effective_delta < -regression_tolerance:
            return "regressed", "regressed_vs_baseline", metrics
        if effective_delta > min_improvement:
            return "supported", "beats_baseline_delta", metrics
        return "not_supported", "no_improvement_over_baseline", metrics

    if cand_score is None or base_score is None:
        return (
            "UNVERIFIED",
            "missing_paired_measurements",
            {
                "sample_count": 0,
                "statistically_verified": False,
                "higher_is_better": higher_is_better,
                "missing": "baseline_score" if base_score is None else "candidate_score",
            },
        )

    raw_delta = cand_score - base_score
    effective_delta = raw_delta if higher_is_better else -raw_delta
    metrics = {
        "sample_count": int(eval_output.get("sample_count", 1)),
        "baseline_score": base_score,
        "candidate_score": cand_score,
        "delta": round(raw_delta, 8),
        "effective_delta": round(effective_delta, 8),
        "higher_is_better": higher_is_better,
        "statistically_verified": False,
    }
    if p_values_raw is not None:
        metrics["adjusted_p_values"] = holm_bonferroni_adjust([float(p) for p in p_values_raw])
    if effective_delta < -regression_tolerance:
        return "regressed", "regressed_vs_baseline", metrics
    if effective_delta > min_improvement:
        return "supported", "beats_baseline_delta", metrics
    return "not_supported", "no_improvement_over_baseline", metrics


def propose_hypothesis_experiment(
    workspace_root: Path | str,
    project_id: str,
    *,
    statement: str,
    prediction: str,
    falsifiable_test: str,
    baseline_control: str,
    stop_condition: str,
    budget_limit: BudgetLimit | Mapping[str, Any],
    hypothesis_author: str,
    idempotency_key: str,
    experiment_id: str | None = None,
    hypothesis_id: str | None = None,
    claim_id: str | None = None,
    novelty_label: str = "unverified_hypothesis",
    is_invention: bool = False,
    prior_art_checked: bool = False,
    prior_art_refs: Sequence[Mapping[str, Any]] = (),
    evaluator: IndependentEvaluatorSpec | Mapping[str, Any] | None = None,
    baseline: BaselineSpec | Mapping[str, Any] | None = None,
    weight_surgery_requested: bool = False,
    requested_ops: Sequence[str] = (),
    train_dataset_digest: str = "",
    tuning_dataset_digests: Sequence[str] = (),
    model_id: str = "unspecified_model",
    model_sha256: str = "",
    source_conflict_id: str | None = None,
    source_decision_id: str | None = None,
    df155_handoff_ref: Mapping[str, Any] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Create (or idempotently replay) a Level C hypothesis experiment record."""
    pid = _check_id(project_id, "project_id")
    stmt = _require_text(statement, "statement")
    pred = _require_text(prediction, "prediction")
    ftest = _require_text(falsifiable_test, "falsifiable_test")
    bctrl = _require_text(baseline_control, "baseline_control")
    scond = _require_text(stop_condition, "stop_condition")
    author = _require_text(hypothesis_author, "hypothesis_author")
    idem_key = _require_text(idempotency_key, "idempotency_key")
    clean_novelty = _validate_novelty_label(novelty_label, is_invention=is_invention)
    if type(prior_art_checked) is not bool:
        raise HypothesisLabError("invalid_field", "prior_art_checked must be a boolean")

    budget_obj = BudgetLimit.from_dict(
        budget_limit if isinstance(budget_limit, BudgetLimit) else dict(budget_limit)
    )
    _check_budget_ceiling(budget_obj, human_override_approved=False)

    hyp_id = (
        _check_id(hypothesis_id, "hypothesis_id")
        if hypothesis_id
        else _make_hypothesis_id(stmt, pred, ftest, bctrl)
    )
    exp_id = (
        _check_id(experiment_id, "experiment_id")
        if experiment_id
        else _make_experiment_id(pid, hyp_id, idem_key)
    )
    eff_claim_id = _check_id(claim_id, "claim_id") if claim_id else exp_id

    eval_obj = IndependentEvaluatorSpec.from_dict(evaluator) if evaluator is not None else None
    base_obj = BaselineSpec.from_dict(baseline) if baseline is not None else None
    train_digest = _optional_sha256(train_dataset_digest, "train_dataset_digest")
    tuning_digests = [
        _require_sha256(d, f"tuning_dataset_digests[{idx}]")
        for idx, d in enumerate(tuning_dataset_digests)
    ]

    surgery_reasons = _detect_deep_weight_surgery(
        weight_surgery_requested=weight_surgery_requested,
        requested_ops=requested_ops,
    )

    holdout_isolated = False
    extra_not_checked: list[str] = []
    if eval_obj is not None and not surgery_reasons:
        holdout_isolated, extra_not_checked = _validate_evaluator_separation(
            hypothesis_author=author,
            evaluator=eval_obj,
            baseline=base_obj,
            train_dataset_digest=train_digest,
            tuning_dataset_digests=tuning_digests,
        )
    elif eval_obj is None:
        extra_not_checked.append("evaluator_not_yet_assigned")
    if not prior_art_checked:
        extra_not_checked.append("full_prior_art_review")

    root = Path(workspace_root).resolve()
    path = _experiment_path(root, pid, exp_id)
    lock_path = _experiment_path(root, pid, exp_id, ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with LocalFileLock(lock_path, timeout=10):
        if path.exists():
            existing = _load_experiment_unlocked(path, pid, exp_id)
            replay = _check_idempotency_replay(existing, idem_key, "propose")
            if replay is not None:
                return replay
            raise HypothesisLabError(
                "experiment_exists", f"Experiment '{exp_id}' already exists in project '{pid}'"
            )

        if expected_revision is not None and expected_revision != 0:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found 0"
            )

        now = _now_iso()
        if surgery_reasons:
            status = "deferred_waiting_df116"
            reason_code = "deferred_waiting_df116"
            blocked = True
            deferred_on = "DF-116"
        else:
            status = "proposed"
            reason_code = "awaiting_human_approval"
            blocked = False
            deferred_on = None

        scope = _build_lab_verification_scope(
            method="simulation_only",
            verdict="UNVERIFIED",
            sample_count=0,
            evaluator=eval_obj,
            baseline=base_obj,
            evidence_payload={
                "experiment_id": exp_id,
                "hypothesis_id": hyp_id,
                "status": status,
                "reason_code": reason_code,
                "surgery_reasons": surgery_reasons,
            },
            evidence_id=f"{exp_id}-intake",
            holdout_isolated=holdout_isolated,
            model_id=model_id,
            model_sha256=model_sha256,
            train_dataset_digest=train_digest or (eval_obj.train_dataset_digest if eval_obj else ""),
            extra_not_checked=extra_not_checked,
        )

        record: dict[str, Any] = {
            "schema_version": HYPOTHESIS_LAB_SCHEMA_VERSION,
            "project_id": pid,
            "experiment_id": exp_id,
            "revision": 1,
            "status": status,
            "reason_code": reason_code,
            "blocked": blocked,
            "deferred_on": deferred_on,
            "surgery_reasons": surgery_reasons,
            "is_invention": False,
            "novelty_label": clean_novelty,
            "execution_allowed": False,
            "model_swap_triggered": False,
            "auto_promoted": False,
            "created_at": now,
            "updated_at": now,
            "hypothesis": {
                "hypothesis_id": hyp_id,
                "claim_id": eff_claim_id,
                "statement": stmt,
                "prediction": pred,
                "falsifiable_test": ftest,
                "baseline_control": bctrl,
                "stop_condition": scond,
                "author": author,
                "prior_art_checked": prior_art_checked,
                "prior_art_refs": [dict(r) for r in prior_art_refs],
                "novelty_label": clean_novelty,
                "is_invention": False,
            },
            "df155_handoff": dict(df155_handoff_ref)
            if df155_handoff_ref is not None
            else (
                {
                    "conflict_id": source_conflict_id,
                    "decision_id": source_decision_id,
                    "handoff_target": "DF-140",
                    "handoff_status": "pending_df140",
                }
                if source_conflict_id
                else None
            ),
            "evaluator": eval_obj.to_dict() if eval_obj is not None else None,
            "baseline": base_obj.to_dict() if base_obj is not None else None,
            "train_dataset_digest": train_digest,
            "tuning_dataset_digests": tuning_digests,
            "model_id": model_id.strip() or "unspecified_model",
            "model_sha256": _optional_sha256(model_sha256, "model_sha256"),
            "budget_usage": {
                "spent_cost_usd": 0.0,
                "spent_minutes": 0.0,
                "runs_used": 0,
                "peak_vram_gb": 0.0,
                "budget_limit": budget_obj.to_dict(),
                "exhausted": False,
                "breaches": [],
            },
            "approval": None,
            "runs": [],
            "latest_outcome": None,
            "proof_check": None,
            "independent_verification": None,
            "negative_result_refs": [],
            "verification_scope": scope,
            "audit_log": [
                {
                    "event": "intake",
                    "status": status,
                    "reason_code": reason_code,
                    "actor": author,
                    "recorded_at": now,
                    "revision": 1,
                }
            ],
            "idempotency_index": {},
        }
        snapshot = _public_snapshot(record)
        record["idempotency_index"][idem_key] = {
            "action": "propose",
            "response": snapshot,
        }
        _write_experiment(path, record)
    return _public_snapshot(record)


def intake_from_df155_proposal(
    workspace_root: Path | str,
    project_id: str,
    *,
    conflict_id: str,
    hypothesis_author: str,
    idempotency_key: str,
    experiment_id: str | None = None,
    evaluator: IndependentEvaluatorSpec | Mapping[str, Any] | None = None,
    baseline: BaselineSpec | Mapping[str, Any] | None = None,
    weight_surgery_requested: bool = False,
    requested_ops: Sequence[str] = (),
    train_dataset_digest: str = "",
    tuning_dataset_digests: Sequence[str] = (),
    model_id: str = "unspecified_model",
    model_sha256: str = "",
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Import a DF-155 Mode C `pending_df140` proposal into the DF-140 hypothesis lab."""
    pid = _check_id(project_id, "project_id")
    cid = _check_id(conflict_id, "conflict_id")
    ledger = load_conflict_ledger(workspace_root, pid)
    box = ledger.get("conflicts", {}).get(cid)
    if box is None:
        raise KeyError(f"Unknown conflict_id '{cid}' in DF-155 ledger for '{pid}'")
    if box.get("active_choice") != "C" or box.get("status") != "pending_df140":
        raise HypothesisLabError(
            "invalid_df155_handoff",
            f"Conflict '{cid}' is not an active Mode C pending_df140 handoff "
            f"(choice={box.get('active_choice')}, status={box.get('status')}).",
        )

    decision: dict[str, Any] | None = None
    for entry in reversed(box.get("history", [])):
        payload = entry.get("payload") or {}
        if (
            entry.get("choice") == "C"
            and payload.get("handoff_target") == "DF-140"
            and payload.get("handoff_status") == "pending_df140"
        ):
            decision = entry
            break
    if decision is None:
        raise HypothesisLabError(
            "invalid_df155_handoff",
            f"Conflict '{cid}' has no Mode C decision record targeting DF-140.",
        )

    payload = decision["payload"]
    proposal = dict(payload["proposal"])
    handoff_ref = {
        "conflict_id": cid,
        "decision_id": decision["decision_id"],
        "handoff_target": "DF-140",
        "handoff_status": "pending_df140",
        "ledger_revision": int(ledger["revision"]),
        "halted_group": payload.get("halted_group"),
    }
    return propose_hypothesis_experiment(
        workspace_root,
        pid,
        statement=proposal["statement"],
        prediction=proposal["prediction"],
        falsifiable_test=proposal["falsifiable_test"],
        baseline_control=proposal["baseline_control"],
        stop_condition=proposal["stop_condition"],
        budget_limit=proposal["budget_limit"],
        hypothesis_author=hypothesis_author,
        idempotency_key=idempotency_key,
        experiment_id=experiment_id,
        hypothesis_id=proposal.get("hypothesis_id"),
        novelty_label=proposal.get("novelty_label", "unverified_hypothesis"),
        is_invention=bool(payload.get("is_invention", False)),
        prior_art_checked=bool(proposal.get("prior_art_checked", False)),
        prior_art_refs=proposal.get("prior_art_refs") or (),
        evaluator=evaluator,
        baseline=baseline,
        weight_surgery_requested=weight_surgery_requested,
        requested_ops=requested_ops,
        train_dataset_digest=train_dataset_digest,
        tuning_dataset_digests=tuning_dataset_digests,
        model_id=model_id,
        model_sha256=model_sha256,
        source_conflict_id=cid,
        source_decision_id=decision["decision_id"],
        df155_handoff_ref=handoff_ref,
        expected_revision=expected_revision,
    )


def approve_hypothesis_run(
    workspace_root: Path | str,
    project_id: str,
    experiment_id: str,
    *,
    actor: str,
    actor_kind: str,
    rationale: str,
    idempotency_key: str,
    via_mcp: bool = False,
    budget_limit_override: BudgetLimit | Mapping[str, Any] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Record explicit human approval for a Level C hypothesis experiment run."""
    pid = _check_id(project_id, "project_id")
    eid = _check_id(experiment_id, "experiment_id")
    actor_clean = _require_text(actor, "actor")
    rationale_clean = _require_text(rationale, "rationale")
    idem_key = _require_text(idempotency_key, "idempotency_key")
    if type(via_mcp) is not bool:
        raise HypothesisLabError("invalid_field", "via_mcp must be a boolean")
    if via_mcp:
        raise HypothesisLabError(
            "mcp_approval_rejected",
            "Hypothesis execution approval cannot be granted via MCP.",
        )
    if _norm_token(actor_kind) != "human":
        raise HypothesisLabError(
            "agent_self_approval_rejected",
            f"Only human actors may approve hypothesis runs (got actor_kind={actor_kind!r}).",
        )

    root = Path(workspace_root).resolve()
    path = _experiment_path(root, pid, eid)
    lock_path = _experiment_path(root, pid, eid, ".lock")
    with LocalFileLock(lock_path, timeout=10):
        if not path.exists():
            raise FileNotFoundError(f"Unknown hypothesis experiment: {pid}/{eid}")
        record = _load_experiment_unlocked(path, pid, eid)

        replay = _check_idempotency_replay(record, idem_key, "approve")
        if replay is not None:
            return replay

        current_rev = int(record["revision"])
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )

        if record["status"] == "deferred_waiting_df116":
            raise HypothesisLabError(
                "deferred_waiting_df116",
                f"Experiment '{eid}' requires deep weight surgery and is deferred waiting on DF-116.",
            )

        if budget_limit_override is not None:
            new_limit = BudgetLimit.from_dict(
                budget_limit_override
                if isinstance(budget_limit_override, BudgetLimit)
                else dict(budget_limit_override)
            )
            _check_budget_ceiling(new_limit, human_override_approved=True)
            record["budget_usage"]["budget_limit"] = new_limit.to_dict()
            record["budget_usage"]["breaches"] = _check_budget_exhausted_state(
                record["budget_usage"], new_limit.to_dict()
            )
            record["budget_usage"]["exhausted"] = bool(record["budget_usage"]["breaches"])

        now = _now_iso()
        new_rev = current_rev + 1
        record["approval"] = {
            "actor": actor_clean,
            "actor_kind": "human",
            "via_mcp": False,
            "rationale": rationale_clean,
            "approved_at": now,
            "budget_limit_override": (
                copy.deepcopy(record["budget_usage"]["budget_limit"])
                if budget_limit_override is not None
                else None
            ),
        }
        record["status"] = "approved"
        record["reason_code"] = "human_approved"
        record["execution_allowed"] = True
        record["revision"] = new_rev
        record["updated_at"] = now
        record["audit_log"].append(
            {
                "event": "approve",
                "status": "approved",
                "reason_code": "human_approved",
                "actor": actor_clean,
                "actor_kind": "human",
                "via_mcp": False,
                "rationale": rationale_clean,
                "recorded_at": now,
                "revision": new_rev,
            }
        )
        snapshot = _public_snapshot(record)
        record["idempotency_index"][idem_key] = {
            "action": "approve",
            "response": snapshot,
        }
        _write_experiment(path, record)
    return _public_snapshot(record)


def run_hypothesis_experiment(
    workspace_root: Path | str,
    project_id: str,
    experiment_id: str,
    *,
    idempotency_key: str,
    evaluator: IndependentEvaluatorSpec | Mapping[str, Any] | None = None,
    baseline: BaselineSpec | Mapping[str, Any] | None = None,
    experiment_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    evaluator_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]] | None = None,
    eval_result: Mapping[str, Any] | None = None,
    run_cost_usd: float | None = None,
    run_minutes: float | None = None,
    peak_vram_gb: float | None = None,
    proof_receipt: Mapping[str, Any] | None = None,
    current_implementation_sha256: str | None = None,
    weight_surgery_requested: bool = False,
    requested_ops: Sequence[str] = (),
    train_dataset_digest: str = "",
    tuning_dataset_digests: Sequence[str] = (),
    statistical_plan: StatisticalAnalysisPlan | None = None,
    seed_manifest: SeedManifest | None = None,
    min_improvement: float = 0.0,
    regression_tolerance: float = 1e-12,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Execute one bounded offline Level C hypothesis evaluation against baseline."""
    pid = _check_id(project_id, "project_id")
    eid = _check_id(experiment_id, "experiment_id")
    idem_key = _require_text(idempotency_key, "idempotency_key")
    _require_finite_number(min_improvement, "min_improvement", non_negative=True)
    _require_finite_number(regression_tolerance, "regression_tolerance", non_negative=True)

    root = Path(workspace_root).resolve()
    path = _experiment_path(root, pid, eid)
    lock_path = _experiment_path(root, pid, eid, ".lock")

    with LocalFileLock(lock_path, timeout=10):
        if not path.exists():
            raise FileNotFoundError(f"Unknown hypothesis experiment: {pid}/{eid}")
        record = _load_experiment_unlocked(path, pid, eid)

        replay = _check_idempotency_replay(record, idem_key, "run")
        if replay is not None:
            return replay

        current_rev = int(record["revision"])
        if expected_revision is not None and current_rev != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current_rev}"
            )

        if record["status"] == "deferred_waiting_df116":
            raise HypothesisLabError(
                "deferred_waiting_df116",
                f"Experiment '{eid}' is deferred waiting on DF-116 and cannot execute.",
            )

        surgery_reasons = _detect_deep_weight_surgery(
            weight_surgery_requested=weight_surgery_requested,
            requested_ops=requested_ops,
        )
        if surgery_reasons:
            now = _now_iso()
            new_rev = current_rev + 1
            record["status"] = "deferred_waiting_df116"
            record["reason_code"] = "deferred_waiting_df116"
            record["blocked"] = True
            record["deferred_on"] = "DF-116"
            record["execution_allowed"] = False
            record["surgery_reasons"] = sorted(
                set(record.get("surgery_reasons") or []) | set(surgery_reasons)
            )
            record["model_swap_triggered"] = False
            record["auto_promoted"] = False
            record["revision"] = new_rev
            record["updated_at"] = now
            record["audit_log"].append(
                {
                    "event": "run_blocked_df116",
                    "status": "deferred_waiting_df116",
                    "reason_code": "deferred_waiting_df116",
                    "surgery_reasons": surgery_reasons,
                    "recorded_at": now,
                    "revision": new_rev,
                }
            )
            snapshot = _public_snapshot(record)
            record["idempotency_index"][idem_key] = {"action": "run", "response": snapshot}
            _write_experiment(path, record)
            return _public_snapshot(record)

        approval = record.get("approval")
        if (
            not approval
            or approval.get("actor_kind") != "human"
            or approval.get("via_mcp") is True
            or record.get("execution_allowed") is not True
        ):
            raise HypothesisLabError(
                "approval_required",
                f"Experiment '{eid}' requires explicit human non-MCP approval before execution.",
            )

        eval_raw = evaluator if evaluator is not None else record.get("evaluator")
        base_raw = baseline if baseline is not None else record.get("baseline")
        if eval_raw is None:
            raise HypothesisLabError(
                "missing_evaluator",
                "An IndependentEvaluatorSpec is required before running a hypothesis experiment.",
            )
        if base_raw is None:
            raise HypothesisLabError(
                "missing_baseline",
                "A BaselineSpec is required before running a hypothesis experiment.",
            )
        eval_obj = IndependentEvaluatorSpec.from_dict(eval_raw)
        base_obj = BaselineSpec.from_dict(base_raw)
        eff_train_digest = _optional_sha256(
            train_dataset_digest or record.get("train_dataset_digest", ""),
            "train_dataset_digest",
        )
        eff_tuning = list(tuning_dataset_digests or record.get("tuning_dataset_digests") or [])

        try:
            holdout_isolated, extra_not_checked = _validate_evaluator_separation(
                hypothesis_author=record["hypothesis"]["author"],
                evaluator=eval_obj,
                baseline=base_obj,
                train_dataset_digest=eff_train_digest,
                tuning_dataset_digests=eff_tuning,
            )
        except HypothesisLabError as exc:
            now = _now_iso()
            record["audit_log"].append(
                {
                    "event": "run_rejected",
                    "reason_code": exc.code,
                    "detail": str(exc),
                    "recorded_at": now,
                    "revision": current_rev,
                }
            )
            record["updated_at"] = now
            _write_experiment(path, record)
            raise

        record["evaluator"] = eval_obj.to_dict()
        record["baseline"] = base_obj.to_dict()
        record["train_dataset_digest"] = eff_train_digest
        record["tuning_dataset_digests"] = eff_tuning

        # Pre-check budget BEFORE invoking experiment_fn or evaluator_fn.
        usage = dict(record["budget_usage"])
        limit = dict(usage["budget_limit"])
        pre_breaches = _check_budget_exhausted_state(usage, limit)
        run_id = "run-" + _sha256_text(f"{eid}|{idem_key}|{current_rev + 1}")[:12]
        now = _now_iso()
        if pre_breaches:
            usage["exhausted"] = True
            usage["breaches"] = pre_breaches
            outcome = "budget_exhausted"
            reason_code = "budget_exhausted"
            metrics: dict[str, Any] = {
                "sample_count": 0,
                "budget_breaches": pre_breaches,
                "statistically_verified": False,
            }
            neg = _record_negative_if_needed(
                root,
                pid,
                record=record,
                run_id=run_id,
                outcome=outcome,
                reason_code=reason_code,
                summary=f"Hypothesis '{record['hypothesis']['hypothesis_id']}' halted: budget exhausted ({'; '.join(pre_breaches)}).",
                metrics=metrics,
            )
            if neg is not None:
                record["negative_result_refs"].append(neg["id"])
            scope = _build_lab_verification_scope(
                method="simulation_only",
                verdict="INCONCLUSIVE",
                sample_count=0,
                evaluator=eval_obj,
                baseline=base_obj,
                evidence_payload={"run_id": run_id, "outcome": outcome, "breaches": pre_breaches},
                evidence_id=run_id,
                holdout_isolated=holdout_isolated,
                model_id=record.get("model_id", "unspecified_model"),
                model_sha256=record.get("model_sha256", ""),
                train_dataset_digest=eff_train_digest or eval_obj.train_dataset_digest,
                extra_not_checked=[*extra_not_checked, "budget_exhausted_before_run"],
            )
            new_rev = current_rev + 1
            record["budget_usage"] = usage
            record["status"] = outcome
            record["reason_code"] = reason_code
            record["latest_outcome"] = {
                "run_id": run_id,
                "outcome": outcome,
                "reason_code": reason_code,
                "metrics": metrics,
            }
            record["runs"].append(
                {
                    "run_id": run_id,
                    "outcome": outcome,
                    "reason_code": reason_code,
                    "metrics": metrics,
                    "budget_usage": copy.deepcopy(usage),
                    "recorded_at": now,
                }
            )
            record["verification_scope"] = scope
            record["model_swap_triggered"] = False
            record["auto_promoted"] = False
            record["revision"] = new_rev
            record["updated_at"] = now
            record["audit_log"].append(
                {
                    "event": "run_budget_exhausted",
                    "run_id": run_id,
                    "status": outcome,
                    "reason_code": reason_code,
                    "breaches": pre_breaches,
                    "recorded_at": now,
                    "revision": new_rev,
                }
            )
            snapshot = _public_snapshot(record)
            record["idempotency_index"][idem_key] = {"action": "run", "response": snapshot}
            _write_experiment(path, record)
            return _public_snapshot(record)

        # Optional DF-138 proof receipt verification.
        proof_check: dict[str, Any] | None = None
        if proof_receipt is not None:
            if not isinstance(proof_receipt, Mapping):
                proof_check = {
                    "broker_signature_valid": False,
                    "proof_status": "invalid_type",
                    "binding_status": "unbound",
                    "scope_valid": False,
                    "lean_version": "",
                    "effective_valid": False,
                }
            else:
                proof_check = verify_proof_receipt_integrity(
                    root,
                    dict(proof_receipt),
                    current_implementation_sha256=current_implementation_sha256,
                )
            record["proof_check"] = proof_check
            if proof_check.get("effective_valid") is not True:
                outcome = "rejected_invalid_proof"
                reason_code = "invalid_proof_receipt"
                metrics = {
                    "sample_count": 0,
                    "statistically_verified": False,
                    "proof_check": proof_check,
                }
                scope = _build_lab_verification_scope(
                    method="paired_eval",
                    verdict="UNVERIFIED",
                    sample_count=0,
                    evaluator=eval_obj,
                    baseline=base_obj,
                    evidence_payload={
                        "run_id": run_id,
                        "outcome": outcome,
                        "proof_check": proof_check,
                    },
                    evidence_id=run_id,
                    holdout_isolated=holdout_isolated,
                    model_id=record.get("model_id", "unspecified_model"),
                    model_sha256=record.get("model_sha256", ""),
                    train_dataset_digest=eff_train_digest or eval_obj.train_dataset_digest,
                    extra_not_checked=[*extra_not_checked, "invalid_df138_proof_receipt"],
                )
                new_rev = current_rev + 1
                record["status"] = outcome
                record["reason_code"] = reason_code
                record["latest_outcome"] = {
                    "run_id": run_id,
                    "outcome": outcome,
                    "reason_code": reason_code,
                    "verdict": "UNVERIFIED",
                    "metrics": metrics,
                }
                record["runs"].append(
                    {
                        "run_id": run_id,
                        "outcome": outcome,
                        "reason_code": reason_code,
                        "verdict": "UNVERIFIED",
                        "metrics": metrics,
                        "proof_check": proof_check,
                        "recorded_at": now,
                    }
                )
                record["verification_scope"] = scope
                record["model_swap_triggered"] = False
                record["auto_promoted"] = False
                record["revision"] = new_rev
                record["updated_at"] = now
                record["audit_log"].append(
                    {
                        "event": "run_rejected_invalid_proof",
                        "run_id": run_id,
                        "status": outcome,
                        "reason_code": reason_code,
                        "recorded_at": now,
                        "revision": new_rev,
                    }
                )
                snapshot = _public_snapshot(record)
                record["idempotency_index"][idem_key] = {"action": "run", "response": snapshot}
                _write_experiment(path, record)
                return _public_snapshot(record)

        # Execute offline injectable experiment_fn & evaluator_fn.
        exp_context = {
            "project_id": pid,
            "experiment_id": eid,
            "run_id": run_id,
            "hypothesis": copy.deepcopy(record["hypothesis"]),
            "budget_limit": copy.deepcopy(limit),
            "evaluator": eval_obj.to_dict(),
            "baseline": base_obj.to_dict(),
        }
        artifact = dict(experiment_fn(exp_context)) if experiment_fn is not None else {}

        # Defense-in-depth: block deep weight edits / DF-116 merge ops even if reported by a trial.
        artifact_ops_raw = artifact.get("ops_performed")
        if artifact_ops_raw is None:
            artifact_ops_raw = artifact.get("requested_ops")
        artifact_ops: list[str] = []
        if artifact_ops_raw is not None:
            if not isinstance(artifact_ops_raw, (list, tuple)):
                raise HypothesisLabError(
                    "invalid_field", "artifact ops_performed/requested_ops must be a list of strings"
                )
            artifact_ops = list(artifact_ops_raw)
        artifact_surgery_reasons = _detect_deep_weight_surgery(
            weight_surgery_requested=bool(
                artifact.get("weight_surgery_performed") or artifact.get("weight_surgery_requested")
            ),
            requested_ops=artifact_ops,
        )
        if artifact_surgery_reasons:
            now = _now_iso()
            new_rev = current_rev + 1
            record["status"] = "deferred_waiting_df116"
            record["reason_code"] = "deferred_waiting_df116"
            record["blocked"] = True
            record["deferred_on"] = "DF-116"
            record["execution_allowed"] = False
            record["surgery_reasons"] = sorted(
                set(record.get("surgery_reasons") or []) | set(artifact_surgery_reasons)
            )
            record["model_swap_triggered"] = False
            record["auto_promoted"] = False
            record["revision"] = new_rev
            record["updated_at"] = now
            record["audit_log"].append(
                {
                    "event": "run_blocked_df116",
                    "status": "deferred_waiting_df116",
                    "reason_code": "deferred_waiting_df116",
                    "surgery_reasons": artifact_surgery_reasons,
                    "recorded_at": now,
                    "revision": new_rev,
                }
            )
            snapshot = _public_snapshot(record)
            record["idempotency_index"][idem_key] = {"action": "run", "response": snapshot}
            _write_experiment(path, record)
            return _public_snapshot(record)

        if evaluator_fn is not None:
            raw_eval = dict(evaluator_fn(artifact, eval_obj.to_dict()))
        elif eval_result is not None:
            raw_eval = dict(eval_result)
        else:
            raw_eval = {}

        # Account for post-run resource usage.
        cost_delta = _require_finite_number(
            run_cost_usd if run_cost_usd is not None else artifact.get("cost_usd", raw_eval.get("cost_usd", 0.0)),
            "cost_usd",
            non_negative=True,
        )
        min_delta = _require_finite_number(
            run_minutes if run_minutes is not None else artifact.get("minutes", raw_eval.get("minutes", 0.0)),
            "minutes",
            non_negative=True,
        )
        vram_val = _require_finite_number(
            peak_vram_gb if peak_vram_gb is not None else artifact.get("peak_vram_gb", raw_eval.get("peak_vram_gb", 0.0)),
            "peak_vram_gb",
            non_negative=True,
        )

        usage["spent_cost_usd"] = round(float(usage["spent_cost_usd"]) + cost_delta, 6)
        usage["spent_minutes"] = round(float(usage["spent_minutes"]) + min_delta, 6)
        usage["runs_used"] = int(usage["runs_used"]) + 1
        usage["peak_vram_gb"] = max(float(usage["peak_vram_gb"]), vram_val)

        overrun_breaches = _check_budget_overrun(usage, limit)
        exhausted_breaches = _check_budget_exhausted_state(usage, limit)
        usage["breaches"] = exhausted_breaches
        usage["exhausted"] = bool(exhausted_breaches)

        if overrun_breaches:
            outcome = "budget_exhausted"
            reason_code = "budget_exhausted"
            metrics = {
                "sample_count": int(raw_eval.get("sample_count", 0) or 0),
                "budget_breaches": overrun_breaches,
                "statistically_verified": False,
                "partial_eval": {
                    k: raw_eval[k]
                    for k in ("candidate_score", "baseline_score")
                    if k in raw_eval
                },
            }
            scope_verdict = "INCONCLUSIVE"
        else:
            # Verify evaluator output integrity, held-out isolation, and control parity.
            _verify_eval_output_integrity(
                raw_eval=raw_eval,
                evaluator=eval_obj,
                baseline=base_obj,
            )
            outcome, reason_code, metrics = _classify_comparison(
                baseline=base_obj,
                eval_output=raw_eval,
                min_improvement=min_improvement,
                regression_tolerance=regression_tolerance,
                statistical_plan=statistical_plan,
                seed_manifest=seed_manifest,
            )
            scope_verdict = {
                "supported": "PASS",
                "not_supported": "FAIL",
                "regressed": "FAIL",
                "inconclusive": "INCONCLUSIVE",
                "UNVERIFIED": "UNVERIFIED",
            }[outcome]

        if not metrics.get("statistically_verified"):
            extra_not_checked.append("statistical_significance_test")
        if not record["hypothesis"].get("prior_art_checked"):
            extra_not_checked.append("full_prior_art_review")

        neg = _record_negative_if_needed(
            root,
            pid,
            record=record,
            run_id=run_id,
            outcome=outcome,
            reason_code=reason_code,
            summary=(
                f"Hypothesis '{record['hypothesis']['hypothesis_id']}' outcome='{outcome}' "
                f"({reason_code}) vs baseline '{base_obj.baseline_method_id}'."
            ),
            metrics=metrics,
        )
        if neg is not None:
            record["negative_result_refs"].append(neg["id"])

        scope = _build_lab_verification_scope(
            method="paired_eval" if metrics.get("sample_count", 0) > 0 else "simulation_only",
            verdict=scope_verdict,
            sample_count=int(metrics.get("sample_count", 0)),
            evaluator=eval_obj,
            baseline=base_obj,
            evidence_payload={
                "run_id": run_id,
                "outcome": outcome,
                "reason_code": reason_code,
                "metrics": metrics,
                "budget_usage": usage,
            },
            evidence_id=run_id,
            holdout_isolated=holdout_isolated,
            model_id=record.get("model_id", "unspecified_model"),
            model_sha256=record.get("model_sha256", ""),
            train_dataset_digest=eff_train_digest or eval_obj.train_dataset_digest,
            extra_not_checked=extra_not_checked,
        )

        # Independently verify the DF-126 scope (and proof receipt if supplied) via verification_core.
        independent_verification = _run_independent_verification(
            root=root,
            run_id=run_id,
            scope=scope,
            proof_receipt=proof_receipt,
            current_implementation_sha256=current_implementation_sha256,
        )
        if outcome == "supported" and (
            independent_verification["ok"] is not True
            or independent_verification["verdict"] != "PASS"
        ):
            outcome = "UNVERIFIED"
            reason_code = "independent_verifier_rejected"
            scope_verdict = "UNVERIFIED"
            extra_not_checked.append("independent_verifier_rejected")
            scope = _build_lab_verification_scope(
                method="paired_eval" if metrics.get("sample_count", 0) > 0 else "simulation_only",
                verdict=scope_verdict,
                sample_count=int(metrics.get("sample_count", 0)),
                evaluator=eval_obj,
                baseline=base_obj,
                evidence_payload={
                    "run_id": run_id,
                    "outcome": outcome,
                    "reason_code": reason_code,
                    "metrics": metrics,
                    "budget_usage": usage,
                    "independent_verification": independent_verification,
                },
                evidence_id=run_id,
                holdout_isolated=holdout_isolated,
                model_id=record.get("model_id", "unspecified_model"),
                model_sha256=record.get("model_sha256", ""),
                train_dataset_digest=eff_train_digest or eval_obj.train_dataset_digest,
                extra_not_checked=extra_not_checked,
            )

        new_rev = current_rev + 1
        record["budget_usage"] = usage
        record["status"] = outcome
        record["reason_code"] = reason_code
        record["independent_verification"] = independent_verification
        record["latest_outcome"] = {
            "run_id": run_id,
            "outcome": outcome,
            "reason_code": reason_code,
            "verdict": scope_verdict,
            "metrics": metrics,
            "independent_verification": independent_verification,
        }
        record["runs"].append(
            {
                "run_id": run_id,
                "outcome": outcome,
                "reason_code": reason_code,
                "verdict": scope_verdict,
                "metrics": metrics,
                "budget_usage": copy.deepcopy(usage),
                "proof_check": copy.deepcopy(proof_check) if proof_check is not None else None,
                "independent_verification": independent_verification,
                "recorded_at": now,
            }
        )
        record["verification_scope"] = scope
        record["is_invention"] = False
        record["model_swap_triggered"] = False
        record["auto_promoted"] = False
        record["revision"] = new_rev
        record["updated_at"] = now
        record["audit_log"].append(
            {
                "event": "run_completed",
                "run_id": run_id,
                "status": outcome,
                "reason_code": reason_code,
                "verdict": scope_verdict,
                "negative_result_id": neg["id"] if neg is not None else None,
                "recorded_at": now,
                "revision": new_rev,
            }
        )
        snapshot = _public_snapshot(record)
        record["idempotency_index"][idem_key] = {"action": "run", "response": snapshot}
        _write_experiment(path, record)
    return _public_snapshot(record)


def get_hypothesis_experiment(
    workspace_root: Path | str, project_id: str, experiment_id: str
) -> dict[str, Any]:
    """Read-only lookup of a single Level C hypothesis experiment within `project_id`."""
    pid = _check_id(project_id, "project_id")
    eid = _check_id(experiment_id, "experiment_id")
    path = _experiment_path(workspace_root, pid, eid)
    if not path.exists():
        raise FileNotFoundError(f"Unknown hypothesis experiment: {pid}/{eid}")
    return _public_snapshot(_load_experiment_unlocked(path, pid, eid))


def list_hypothesis_experiments(
    workspace_root: Path | str, project_id: str
) -> list[dict[str, Any]]:
    """Read-only listing of all Level C hypothesis experiments scoped to `project_id`."""
    pid = _check_id(project_id, "project_id")
    directory = _project_dir(workspace_root, pid)
    if not directory.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(directory.glob("*.json")):
        if entry.is_symlink() or not entry.is_file():
            continue
        items.append(_public_snapshot(_load_experiment_unlocked(entry, pid, entry.stem)))
    return items


__all__ = [
    "BASE_NOT_CHECKED",
    "DEEP_WEIGHT_SURGERY_OPS",
    "DEFAULT_MAX_BUDGET_CEILING",
    "FORBIDDEN_NOVELTY_LABELS",
    "HYPOTHESIS_LAB_SCHEMA_VERSION",
    "NEGATIVE_RESULT_OUTCOMES",
    "VALID_EXPERIMENT_STATUSES",
    "BaselineSpec",
    "BudgetLimit",
    "HypothesisLabError",
    "IndependentEvaluatorSpec",
    "approve_hypothesis_run",
    "get_hypothesis_experiment",
    "intake_from_df155_proposal",
    "list_hypothesis_experiments",
    "propose_hypothesis_experiment",
    "run_hypothesis_experiment",
]
