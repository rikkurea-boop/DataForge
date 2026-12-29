"""Paired artifact evidence and confirmed transitions for a stable serving alias."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dataforge_workbench.impact import mcnemar_exact_test

from .eval_lab import EvalRubricSpec, EvalSuiteRequest, grade_rubric_suite
from .models import StudioError, require_text, utc_now_iso
from .swap_evidence import (
    SWAP_STATE_SCHEMA,
    ManualOverrideAuthorization,
    SwapAuthorization,
    SwapErrorCode,
    SwapEvidenceError,
    SwapMode,
    SwapPolicy,
    SwapVerificationResult,
    SwapVerificationVerdict,
    load_swap_state,
    normalize_swap_mode,
    persist_swap_state,
    verify_swap_evidence_binding,
)
from .training_handoff import verify_artifact

SCORE_SOURCES = frozenset({"live_eval", "machine_run", "user_imported"})


def _sha(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise StudioError("DF618", "Expected a lowercase SHA-256 digest")
    return value


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_score_source(run: Mapping) -> str:
    raw = run.get("score_source")
    if raw is None:
        return "user_imported"
    if not isinstance(raw, str) or raw not in SCORE_SOURCES:
        raise StudioError("DF618", "Invalid score_source")
    return raw


def _validate_noise_band(value: float | None) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise StudioError("DF618", "Invalid aa_noise_band")
    return float(value)


def _holdout_digest(eval_cases: Sequence[Mapping]) -> str:
    canonical_cases = sorted(
        (
            {
                "case_id": case["case_id"],
                "split": case["split"],
                "prompt": case["prompt"],
                "rubric": case["rubric"],
            }
            for case in eval_cases
        ),
        key=lambda item: item["case_id"],
    )
    encoded = json.dumps(
        canonical_cases,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return _sha256_text(encoded)


def _grade(case, output, rubric):
    sample = {"sample_id": case["case_id"], "prompt": case["prompt"], "output": output}
    return (
        grade_rubric_suite(EvalSuiteRequest("Swap", rubric, samples=(sample,)))
        .samples[0]
        .passed
    )


def compare_candidate_artifacts(
    baseline: Mapping,
    candidate: Mapping,
    eval_cases: Sequence[Mapping],
    config: dict,
    *,
    aa_noise_band: float | None = None,
) -> dict:
    """Grade paired outputs keyed by case_id using one Eval Lab rubric per case.

    Each run supplies sha256, eval_config, outputs and optionally a local path,
    score_source, holdout_digest, config_digest, evaluated_sha256, and LoRA state.
    Status fails closed on stale scores, regressions, missing holdout evidence,
    or gains inside the repeat-run noise band.
    """
    if not isinstance(config, dict) or not config:
        raise StudioError("DF618", "Evaluation config required")
    noise_band = _validate_noise_band(aa_noise_band)
    canonical = json.dumps(config, sort_keys=True, allow_nan=False)
    config_digest = _sha256_text(canonical)

    seen_ids = set()
    for case in eval_cases:
        key = case["case_id"]
        split = case["split"]
        if key in seen_ids or split not in ("unseen", "holdout", "regression"):
            raise StudioError("DF618", "Expected unique unseen or regression cases")
        seen_ids.add(key)
    holdout_digest = _holdout_digest(eval_cases)

    stale_reasons: list[str] = []
    sources: dict[str, str] = {}
    for role, run in (("baseline", baseline), ("candidate", candidate)):
        if (
            json.dumps(run.get("eval_config"), sort_keys=True, allow_nan=False)
            != canonical
        ):
            raise StudioError("DF618", "Evaluation config mismatch")
        if "config_digest" in run and run["config_digest"] != config_digest:
            raise StudioError("DF618", "Evaluation config mismatch")
        digest = _sha(run["sha256"])
        if "evaluated_sha256" in run and _sha(run["evaluated_sha256"]) != digest:
            raise StudioError("DF618", "Evaluated artifact SHA-256 mismatch")
        if "path" in run:
            verify_artifact(run["path"], digest)
        declared_holdout = run.get("holdout_digest", run.get("suite_digest"))
        if declared_holdout is not None and declared_holdout != holdout_digest:
            raise StudioError("DF618", "Holdout set mismatch")
        sources[role] = _resolve_score_source(run)
        if run.get("stale") is True:
            stale_reasons.append(f"{role}_stale_evaluation")
        if "evaluated_config_digest" in run and run["evaluated_config_digest"] != config_digest:
            stale_reasons.append(f"{role}_config_changed_after_eval")
        if "evaluated_lora_scale" in run and run["evaluated_lora_scale"] != run.get("lora_scale"):
            stale_reasons.append(f"{role}_lora_scale_changed_after_eval")
        if "evaluated_adapter_enabled" in run and run["evaluated_adapter_enabled"] != run.get("adapter_enabled"):
            stale_reasons.append(f"{role}_adapter_enabled_changed_after_eval")

    if baseline["sha256"] == candidate["sha256"]:
        raise StudioError("DF618", "Expected distinct artifacts")

    if "user_imported" in sources.values():
        effective_source = "user_imported"
    elif "machine_run" in sources.values():
        effective_source = "machine_run"
    else:
        effective_source = "live_eval"
    score_provenance = {
        "baseline": sources["baseline"],
        "candidate": sources["candidate"],
        "effective": effective_source,
        "verified_live": effective_source in ("live_eval", "machine_run"),
    }

    buckets = {
        key: []
        for key in (
            "improved",
            "regressed",
            "insufficient_evidence",
            "still_passing",
            "still_failing",
        )
    }
    rows = []
    coverage = set()
    holdout_total = 0
    holdout_graded = 0
    missing_holdout = False
    for case in eval_cases:
        key = case["case_id"]
        split = case["split"]
        is_holdout = split in ("unseen", "holdout")
        if is_holdout:
            holdout_total += 1
        outputs = [run["outputs"].get(key) for run in (baseline, candidate)]
        before = after = None
        if all(isinstance(output, str) for output in outputs):
            rubric = EvalRubricSpec.from_dict(case["rubric"])
            before, after = (_grade(case, output, rubric) for output in outputs)
            coverage.add("unseen" if is_holdout else split)
            if is_holdout:
                holdout_graded += 1
            if before:
                outcome = "still_passing" if after else "regressed"
            else:
                outcome = "improved" if after else "still_failing"
        else:
            outcome = "insufficient_evidence"
            if is_holdout:
                missing_holdout = True
        rows.append(
            {
                "case_id": key,
                "split": split,
                "prompt": case["prompt"],
                "baseline_output": outputs[0] if isinstance(outputs[0], str) else None,
                "candidate_output": outputs[1] if isinstance(outputs[1], str) else None,
                "baseline_passed": before,
                "candidate_passed": after,
                "outcome": outcome,
            }
        )
        buckets[outcome].append(key)

    n_graded = sum(
        len(buckets[key])
        for key in ("improved", "regressed", "still_passing", "still_failing")
    )
    pass_rate_delta = (
        (len(buckets["improved"]) - len(buckets["regressed"])) / n_graded
        if n_graded
        else None
    )

    reasons: list[str] = []
    if stale_reasons:
        status = "stale"
        reasons.append("stale_evaluation")
        reasons.extend(stale_reasons)
    elif buckets["regressed"]:
        status = "regressed"
        reasons.append("regressions_detected")
    elif buckets["insufficient_evidence"] or len(coverage) < 2 or holdout_total == 0:
        status = "insufficient_evidence"
        if holdout_total == 0 or holdout_graded == 0 or missing_holdout:
            reasons.append("missing_holdout_samples")
        if buckets["insufficient_evidence"]:
            reasons.append("missing_eval_outputs")
        if len(coverage) < 2:
            reasons.append("incomplete_split_coverage")
    elif (
        noise_band is not None
        and pass_rate_delta is not None
        and abs(pass_rate_delta) <= noise_band
    ):
        status = "inconclusive"
        reasons.append("WITHIN_AA_NOISE_BAND")
    elif buckets["improved"]:
        status = "improved"
    else:
        status = "insufficient_evidence"
        reasons.append("no_improvement")

    return {
        "status": status,
        "reasons": reasons,
        "buckets": buckets,
        "summary": {
            "fixed": len(buckets["improved"]),
            "regressed": len(buckets["regressed"]),
            "unchecked": len(buckets["insufficient_evidence"]),
            "still_passing": len(buckets["still_passing"]),
            "still_failing": len(buckets["still_failing"]),
            "holdout_total": holdout_total,
            "holdout_graded": holdout_graded,
        },
        "cases": rows,
        "eval_config": json.loads(canonical),
        "config_digest": config_digest,
        "holdout_digest": holdout_digest,
        "score_source": effective_source,
        "score_provenance": score_provenance,
        "pass_rate_delta": pass_rate_delta,
        "aa_noise_band": noise_band,
        "baseline_sha256": baseline["sha256"],
        "candidate_sha256": candidate["sha256"],
        "mcnemar": mcnemar_exact_test(
            len(buckets["improved"]), len(buckets["regressed"])
        ),
    }


def evaluate_and_compare_models(
    *,
    baseline_sha256: str,
    candidate_sha256: str,
    baseline_runner: Callable[[str, dict], str],
    candidate_runner: Callable[[str, dict], str],
    eval_cases: Sequence[Mapping],
    config: dict,
    baseline_path: str | None = None,
    candidate_path: str | None = None,
    aa_noise_band: float | None = None,
) -> dict:
    """Run baseline and candidate callables on the exact same holdout set and compare."""
    if not isinstance(config, dict) or not config:
        raise StudioError("DF618", "Evaluation config required")
    canonical = json.dumps(config, sort_keys=True, allow_nan=False)
    config_digest = _sha256_text(canonical)
    holdout_digest = _holdout_digest(eval_cases)
    base_sha = _sha(baseline_sha256)
    cand_sha = _sha(candidate_sha256)

    baseline_outputs = {
        case["case_id"]: baseline_runner(case["prompt"], dict(config))
        for case in eval_cases
    }
    candidate_outputs = {
        case["case_id"]: candidate_runner(case["prompt"], dict(config))
        for case in eval_cases
    }

    baseline_run: dict = {
        "sha256": base_sha,
        "evaluated_sha256": base_sha,
        "eval_config": json.loads(canonical),
        "config_digest": config_digest,
        "evaluated_config_digest": config_digest,
        "holdout_digest": holdout_digest,
        "score_source": "live_eval",
        "outputs": baseline_outputs,
    }
    candidate_run: dict = {
        "sha256": cand_sha,
        "evaluated_sha256": cand_sha,
        "eval_config": json.loads(canonical),
        "config_digest": config_digest,
        "evaluated_config_digest": config_digest,
        "holdout_digest": holdout_digest,
        "score_source": "live_eval",
        "outputs": candidate_outputs,
    }
    if baseline_path is not None:
        baseline_run["path"] = baseline_path
    if candidate_path is not None:
        candidate_run["path"] = candidate_path

    return compare_candidate_artifacts(
        baseline_run,
        candidate_run,
        eval_cases,
        config,
        aa_noise_band=aa_noise_band,
    )


def _validate_swap_evidence(
    *,
    active_sha256: str,
    target_sha256: str,
    comparison: Mapping | None,
    require_live_eval: bool,
    release_artifact_sha256: str | None,
    aa_noise_band: float | None,
) -> dict:
    noise_band = _validate_noise_band(aa_noise_band)
    if release_artifact_sha256 is not None and _sha(release_artifact_sha256) != target_sha256:
        raise StudioError("DF618", "Release artifact SHA-256 mismatch")
    if require_live_eval and comparison is None:
        raise StudioError("DF618", "Live model evaluation comparison required")
    if comparison is None:
        return {}

    if comparison.get("baseline_sha256") != active_sha256:
        raise StudioError("DF618", "Baseline artifact SHA-256 mismatch")
    if comparison.get("candidate_sha256") != target_sha256:
        raise StudioError("DF618", "Candidate artifact SHA-256 mismatch")

    status = comparison.get("status")
    reasons = list(comparison.get("reasons") or ())
    buckets = comparison.get("buckets") or {}
    summary = comparison.get("summary") or {}
    if status == "stale" or "stale_evaluation" in reasons:
        raise StudioError("DF618", "Stale evaluation cannot authorize swap")
    if status == "regressed" or buckets.get("regressed"):
        raise StudioError("DF618", "Regressions detected; swap blocked")
    if buckets.get("insufficient_evidence") or status == "insufficient_evidence":
        raise StudioError("DF618", "Missing holdout samples or insufficient evidence")
    holdout_total = summary.get("holdout_total")
    holdout_graded = summary.get("holdout_graded")
    if holdout_total is not None and holdout_total == 0:
        raise StudioError("DF618", "Missing holdout samples")
    if holdout_graded is not None and holdout_graded == 0:
        raise StudioError("DF618", "Missing holdout samples")
    if status == "inconclusive" or "WITHIN_AA_NOISE_BAND" in reasons:
        raise StudioError("DF618", "Gain within repeat-run noise band; swap blocked")
    delta = comparison.get("pass_rate_delta")
    if (
        noise_band is not None
        and type(delta) in (int, float)
        and math.isfinite(delta)
        and abs(delta) <= noise_band
    ):
        raise StudioError("DF618", "Gain within repeat-run noise band; swap blocked")
    provenance = comparison.get("score_provenance") or {}
    if require_live_eval and provenance.get("verified_live") is not True:
        raise StudioError("DF618", "Live model evaluation provenance required")
    if status != "improved":
        raise StudioError("DF618", "Comparison did not approve candidate swap")

    return {
        key: comparison[key]
        for key in ("config_digest", "holdout_digest", "score_source", "score_provenance")
        if key in comparison
    }


class ModelSwapController:
    """Record a transition only after evidence binding and served-digest verification."""

    def __init__(
        self,
        api_model_id: str,
        active_sha256: str,
        *,
        active_artifact_ref: str | None = None,
        active_adapter_sha256: str | None = None,
        state_path: str | Path | None = None,
    ):
        self.api_model_id = require_text(api_model_id, "api_model_id")
        self.active_sha256 = _sha(active_sha256)
        self.previous_sha256: str | None = None
        self.active_artifact_ref = active_artifact_ref
        self.previous_artifact_ref: str | None = None
        self.active_adapter_sha256 = (
            _sha(active_adapter_sha256) if active_adapter_sha256 is not None else None
        )
        self.previous_adapter_sha256: str | None = None
        self.pending_swap: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self.audit_log: list[dict[str, Any]] = []
        self.state_path = Path(state_path) if state_path is not None else None

    @classmethod
    def from_state(cls, state_path: str | Path) -> ModelSwapController:
        """Restore serving pointer, pending marker, history, and audit trail fail-closed."""
        state = load_swap_state(state_path)
        controller = cls(
            state["api_model_id"],
            state["active_sha256"],
            active_artifact_ref=state["active_artifact_ref"],
            active_adapter_sha256=state["active_adapter_sha256"],
            state_path=state_path,
        )
        controller.previous_sha256 = state["previous_sha256"]
        controller.previous_artifact_ref = state["previous_artifact_ref"]
        controller.previous_adapter_sha256 = state["previous_adapter_sha256"]
        controller.pending_swap = (
            dict(state["pending_swap"]) if isinstance(state["pending_swap"], Mapping) else None
        )
        controller.history = [dict(item) for item in state["history"]]
        controller.audit_log = [dict(item) for item in state["audit_log"]]
        return controller

    def _state_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SWAP_STATE_SCHEMA,
            "api_model_id": self.api_model_id,
            "active_sha256": self.active_sha256,
            "previous_sha256": self.previous_sha256,
            "active_artifact_ref": self.active_artifact_ref,
            "previous_artifact_ref": self.previous_artifact_ref,
            "active_adapter_sha256": self.active_adapter_sha256,
            "previous_adapter_sha256": self.previous_adapter_sha256,
            "pending_swap": self.pending_swap,
            "history": self.history,
            "audit_log": self.audit_log,
        }

    def save_state(self) -> str | None:
        """Atomically persist controller state when state_path is configured."""
        if self.state_path is None:
            return None
        return persist_swap_state(self.state_path, self._state_payload())

    def _record_audit(self, entry: dict[str, Any]) -> None:
        self.audit_log.append(entry.copy())
        self.save_state()

    def _resolve_swap_mode(
        self,
        swap_mode: SwapMode | str | None,
        *,
        has_policy_signals: bool,
        manual_override: ManualOverrideAuthorization | None,
    ) -> SwapMode:
        explicit = normalize_swap_mode(swap_mode)
        if explicit is not None:
            return explicit
        if has_policy_signals:
            return SwapMode.POLICY_GATED
        if manual_override is not None:
            return SwapMode.MANUAL_OVERRIDE
        return SwapMode.LEGACY

    def swap(
        self,
        candidate_sha256: str,
        *,
        confirmed: bool,
        served_sha256_fn: Callable[[], str],
        candidate_artifact_ref: str | None = None,
        candidate_model_id: str | None = None,
        adapter_sha256: str | None = None,
        comparison: Mapping | None = None,
        require_live_eval: bool = False,
        release_artifact_sha256: str | None = None,
        aa_noise_band: float | None = None,
        swap_mode: SwapMode | str | None = None,
        policy: SwapPolicy | None = None,
        authorization: SwapAuthorization | None = None,
        verification_scope: Mapping[str, Any] | None = None,
        artifact_paths: Mapping[str, str | Path] | None = None,
        artifact_hashes: Mapping[str, str] | None = None,
        evidence_paths: Mapping[str, str | Path] | None = None,
        evidence_hashes: Mapping[str, str] | None = None,
        baseline_artifact_path: str | Path | None = None,
        candidate_artifact_path: str | Path | None = None,
        adapter_artifact_path: str | Path | None = None,
        manual_override: ManualOverrideAuthorization | None = None,
        apply_swap_fn: Callable[[str], str | None] | None = None,
        restore_fn: Callable[[str], str | None] | None = None,
    ):
        if confirmed is not True:
            raise SwapEvidenceError(
                SwapErrorCode.CONFIRMATION_REQUIRED, "Explicit confirmation required"
            )
        target = _sha(candidate_sha256)
        if target == self.active_sha256:
            raise SwapEvidenceError(
                SwapErrorCode.NO_DISTINCT_TARGET, "No distinct target artifact"
            )

        has_policy_signals = any(
            item is not None
            for item in (
                policy,
                authorization,
                verification_scope,
                artifact_paths,
                artifact_hashes,
                evidence_paths,
                evidence_hashes,
                baseline_artifact_path,
                candidate_artifact_path,
                adapter_artifact_path,
                adapter_sha256,
                candidate_model_id,
            )
        )
        effective_mode = self._resolve_swap_mode(
            swap_mode,
            has_policy_signals=has_policy_signals,
            manual_override=manual_override,
        )

        try:
            verification = verify_swap_evidence_binding(
                api_model_id=self.api_model_id,
                active_sha256=self.active_sha256,
                candidate_sha256=target,
                swap_mode=effective_mode,
                candidate_model_id=candidate_model_id,
                adapter_sha256=adapter_sha256,
                release_artifact_sha256=release_artifact_sha256,
                policy=policy,
                authorization=authorization,
                manual_override=manual_override,
                comparison=comparison,
                verification_scope=verification_scope,
                artifact_paths=artifact_paths,
                artifact_hashes=artifact_hashes,
                evidence_paths=evidence_paths,
                evidence_hashes=evidence_hashes,
                baseline_artifact_path=baseline_artifact_path,
                candidate_artifact_path=candidate_artifact_path,
                adapter_artifact_path=adapter_artifact_path,
            )
            evidence: dict[str, Any] = {}
            if effective_mode != SwapMode.MANUAL_OVERRIDE:
                effective_noise_band = (
                    aa_noise_band
                    if aa_noise_band is not None
                    else (policy.aa_noise_band if policy is not None else None)
                )
                effective_require_live = require_live_eval or (
                    effective_mode == SwapMode.POLICY_GATED
                    and (policy.require_live_eval if policy is not None else True)
                    and comparison is not None
                )
                evidence = _validate_swap_evidence(
                    active_sha256=self.active_sha256,
                    target_sha256=target,
                    comparison=comparison,
                    require_live_eval=effective_require_live,
                    release_artifact_sha256=release_artifact_sha256,
                    aa_noise_band=effective_noise_band,
                )
            if effective_mode != SwapMode.LEGACY:
                evidence.update(verification.to_receipt_fields())
        except SwapEvidenceError as exc:
            self._record_audit(
                {
                    "action": "swap_rejected",
                    "api_model_id": self.api_model_id,
                    "verified": False,
                    "verification_verdict": SwapVerificationVerdict.REJECTED.value,
                    "swap_mode": effective_mode.value,
                    "previous_sha256": self.active_sha256,
                    "target_sha256": target,
                    "error_code": exc.reason_code.value,
                    "error": exc.message,
                    "timestamp": utc_now_iso(),
                }
            )
            raise
        except StudioError as exc:
            self._record_audit(
                {
                    "action": "swap_rejected",
                    "api_model_id": self.api_model_id,
                    "verified": False,
                    "verification_verdict": SwapVerificationVerdict.REJECTED.value,
                    "swap_mode": effective_mode.value,
                    "previous_sha256": self.active_sha256,
                    "target_sha256": target,
                    "error_code": SwapErrorCode.COMPARISON_REJECTED.value,
                    "error": exc.message,
                    "timestamp": utc_now_iso(),
                }
            )
            raise

        return self._transition(
            "swap",
            target,
            confirmed,
            served_sha256_fn,
            target_artifact_ref=candidate_artifact_ref,
            target_adapter_sha256=verification.adapter_sha256,
            evidence=evidence,
            apply_swap_fn=apply_swap_fn,
            restore_fn=restore_fn,
        )

    def rollback(
        self,
        *,
        confirmed: bool,
        served_sha256_fn: Callable[[], str],
        apply_swap_fn: Callable[[str], str | None] | None = None,
    ):
        return self._transition(
            "rollback",
            self.previous_sha256,
            confirmed,
            served_sha256_fn,
            target_artifact_ref=self.previous_artifact_ref,
            target_adapter_sha256=self.previous_adapter_sha256,
            apply_swap_fn=apply_swap_fn,
        )

    def _attempt_restore(
        self,
        *,
        previous_sha: str,
        served_sha256_fn: Callable[[], str],
        apply_swap_fn: Callable[[str], str | None] | None,
        restore_fn: Callable[[str], str | None] | None,
    ) -> tuple[bool, bool, str | None, str | None]:
        restorer = restore_fn if restore_fn is not None else apply_swap_fn
        if restorer is None:
            return False, False, None, None
        try:
            restorer(previous_sha)
            restored_served = served_sha256_fn()
        except Exception as exc:  # noqa: BLE001 — fail-closed rollback boundary for arbitrary runtime errors
            return True, False, None, str(exc)
        ok = restored_served == previous_sha
        return True, ok, restored_served, None if ok else "Restored served SHA-256 mismatch"

    def _transition(
        self,
        action: str,
        target: str | None,
        confirmed: bool,
        served_sha256_fn: Callable[[], str],
        *,
        target_artifact_ref: str | None = None,
        target_adapter_sha256: str | None = None,
        evidence: dict[str, Any] | None = None,
        apply_swap_fn: Callable[[str], str | None] | None = None,
        restore_fn: Callable[[str], str | None] | None = None,
    ):
        if confirmed is not True:
            raise SwapEvidenceError(
                SwapErrorCode.CONFIRMATION_REQUIRED, "Explicit confirmation required"
            )
        if target is None or _sha(target) == self.active_sha256:
            raise SwapEvidenceError(
                SwapErrorCode.NO_DISTINCT_TARGET, "No distinct target artifact"
            )

        previous_sha = self.active_sha256
        if apply_swap_fn is not None:
            self.pending_swap = {
                "action": action,
                "previous_sha256": previous_sha,
                "target_sha256": target,
                "target_artifact_ref": target_artifact_ref,
                "started_at": utc_now_iso(),
            }
            self.save_state()
            try:
                apply_swap_fn(target)
            except Exception as exc:
                attempted, restored_ok, restored_served, restore_error = self._attempt_restore(
                    previous_sha=previous_sha,
                    served_sha256_fn=served_sha256_fn,
                    apply_swap_fn=apply_swap_fn,
                    restore_fn=restore_fn,
                )
                self.pending_swap = None
                err_code = (
                    SwapErrorCode.ROLLBACK_FAILED
                    if attempted and not restored_ok
                    else SwapErrorCode.LOAD_FAILED
                )
                self._record_audit(
                    {
                        "action": f"{action}_failed",
                        "api_model_id": self.api_model_id,
                        "verified": False,
                        "previous_sha256": previous_sha,
                        "target_sha256": target,
                        "active_sha256_after": self.active_sha256,
                        "rollback_attempted": attempted,
                        "rollback_verified": restored_ok,
                        "restored_served_sha256": restored_served,
                        "error_code": err_code.value,
                        "error": str(exc),
                        "restore_error": restore_error,
                        "timestamp": utc_now_iso(),
                    }
                )
                raise SwapEvidenceError(
                    err_code,
                    (
                        f"Swap failed and rollback verification failed: {restore_error}"
                        if err_code == SwapErrorCode.ROLLBACK_FAILED
                        else f"Mid-swap load failed; previous serving model retained: {exc}"
                    ),
                    details={
                        "rollback_attempted": attempted,
                        "rollback_verified": restored_ok,
                        "active_sha256": self.active_sha256,
                    },
                ) from exc

        try:
            served = served_sha256_fn()
        except Exception as exc:
            attempted, restored_ok, restored_served, restore_error = self._attempt_restore(
                previous_sha=previous_sha,
                served_sha256_fn=served_sha256_fn,
                apply_swap_fn=apply_swap_fn,
                restore_fn=restore_fn,
            )
            self.pending_swap = None
            err_code = (
                SwapErrorCode.ROLLBACK_FAILED
                if attempted and not restored_ok
                else SwapErrorCode.LOAD_FAILED
            )
            self._record_audit(
                {
                    "action": f"{action}_failed",
                    "api_model_id": self.api_model_id,
                    "verified": False,
                    "previous_sha256": previous_sha,
                    "target_sha256": target,
                    "active_sha256_after": self.active_sha256,
                    "rollback_attempted": attempted,
                    "rollback_verified": restored_ok,
                    "restored_served_sha256": restored_served,
                    "error_code": err_code.value,
                    "error": str(exc),
                    "restore_error": restore_error,
                    "timestamp": utc_now_iso(),
                }
            )
            raise SwapEvidenceError(
                err_code,
                f"Served model probe failed during swap: {exc}",
            ) from exc

        if served != target:
            attempted, restored_ok, restored_served, restore_error = self._attempt_restore(
                previous_sha=previous_sha,
                served_sha256_fn=served_sha256_fn,
                apply_swap_fn=apply_swap_fn,
                restore_fn=restore_fn,
            )
            self.pending_swap = None
            err_code = (
                SwapErrorCode.ROLLBACK_FAILED
                if attempted and not restored_ok
                else SwapErrorCode.SERVED_DIGEST_MISMATCH
            )
            self._record_audit(
                {
                    "action": f"{action}_failed",
                    "api_model_id": self.api_model_id,
                    "verified": False,
                    "previous_sha256": previous_sha,
                    "target_sha256": target,
                    "served_sha256": served,
                    "active_sha256_after": self.active_sha256,
                    "rollback_attempted": attempted,
                    "rollback_verified": restored_ok,
                    "restored_served_sha256": restored_served,
                    "error_code": err_code.value,
                    "error": "Served SHA-256 mismatch",
                    "restore_error": restore_error,
                    "timestamp": utc_now_iso(),
                }
            )
            raise SwapEvidenceError(
                err_code,
                (
                    f"Served SHA-256 mismatch and rollback failed: {restore_error}"
                    if err_code == SwapErrorCode.ROLLBACK_FAILED
                    else "Served SHA-256 mismatch"
                ),
                details={
                    "expected": target,
                    "served": served,
                    "rollback_attempted": attempted,
                    "rollback_verified": restored_ok,
                },
            )

        receipt: dict[str, Any] = {
            "action": action,
            "api_model_id": self.api_model_id,
            "verified": True,
            "previous_sha256": self.active_sha256,
            "active_sha256": target,
            "previous_artifact_ref": self.active_artifact_ref,
            "active_artifact_ref": target_artifact_ref,
            "served_sha256": served,
            "timestamp": utc_now_iso(),
            **(evidence or {}),
        }
        self.pending_swap = None
        self.previous_sha256, self.active_sha256 = self.active_sha256, target
        self.previous_artifact_ref, self.active_artifact_ref = (
            self.active_artifact_ref,
            target_artifact_ref,
        )
        self.previous_adapter_sha256, self.active_adapter_sha256 = (
            self.active_adapter_sha256,
            target_adapter_sha256,
        )
        self.history.append(receipt.copy())
        self.audit_log.append(receipt.copy())
        self.save_state()
        return receipt


__all__ = [
    "SCORE_SOURCES",
    "ManualOverrideAuthorization",
    "ModelSwapController",
    "SwapAuthorization",
    "SwapErrorCode",
    "SwapEvidenceError",
    "SwapMode",
    "SwapPolicy",
    "SwapVerificationResult",
    "SwapVerificationVerdict",
    "compare_candidate_artifacts",
    "evaluate_and_compare_models",
]
