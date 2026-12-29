"""DF-127 tests: fail-closed model swap evidence binding, rollback safety, and restart recovery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.impact.gate import ImpactGatePolicy
from dataforge_workbench.impact.verification_scope import build_verification_scope
from dataforge_workbench.studio.autoforge import (
    AutoForgeExecutors,
    AutoForgeOrchestrator,
    AutoForgeRequest,
)
from dataforge_workbench.studio.model_swap import (
    ModelSwapController,
    compare_candidate_artifacts,
    evaluate_and_compare_models,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.swap_evidence import (
    ManualOverrideAuthorization,
    SwapAuthorization,
    SwapErrorCode,
    SwapEvidenceError,
    SwapMode,
    SwapPolicy,
    SwapVerificationVerdict,
)

CONFIG = {"temperature": 0.0, "max_tokens": 64, "prompt_template": "chatml"}
POLICY_DIGEST = "d" * 64
OTHER_POLICY_DIGEST = "e" * 64
OTHER_SHA = "f" * 64


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _eval_cases() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "holdout-1",
            "split": "holdout",
            "prompt": "Return JSON with status ok",
            "rubric": {
                "rubric_id": "holdout-1",
                "name": "holdout-1",
                "pass_threshold": 100,
                "rules": [
                    {"rule_id": "0", "kind": "json_valid"},
                    {"rule_id": "1", "kind": "json_keys_present", "target": "status"},
                ],
            },
        },
        {
            "case_id": "reg-1",
            "split": "regression",
            "prompt": "Say hello in Vietnamese",
            "rubric": {
                "rubric_id": "reg-1",
                "name": "reg-1",
                "pass_threshold": 100,
                "rules": [{"rule_id": "0", "kind": "contains", "target": "xin chào"}],
            },
        },
    ]


def _make_artifacts(tmp_path: Path) -> dict[str, Any]:
    base = tmp_path / "base.gguf"
    cand = tmp_path / "candidate.gguf"
    adapter = tmp_path / "adapter.safetensors"
    ev_report = tmp_path / "eval_report.json"

    base.write_bytes(b"base-model-bytes-v1")
    cand.write_bytes(b"candidate-model-bytes-v2")
    adapter.write_bytes(b"adapter-weights-v2")
    ev_report.write_text(json.dumps({"passed": 24, "total": 24}), encoding="utf-8")

    return {
        "base_path": base,
        "base_sha": _sha_file(base),
        "cand_path": cand,
        "cand_sha": _sha_file(cand),
        "adapter_path": adapter,
        "adapter_sha": _sha_file(adapter),
        "ev_path": ev_report,
        "ev_sha": _sha_file(ev_report),
    }


def _make_scope(
    art: dict[str, Any],
    *,
    verdict: str = "PASS",
    method: str = "paired_eval",
    sample_count: int = 24,
    holdout_isolated: bool = True,
    model_id: str = "qwen2.5-2b-vi-v2",
    include_adapter: bool = False,
    model_sha_override: str | None = None,
) -> dict[str, Any]:
    inputs = [
        {"role": "baseline", "path_or_id": str(art["base_path"]), "sha256": art["base_sha"]},
        {"role": "candidate", "path_or_id": str(art["cand_path"]), "sha256": art["cand_sha"]},
    ]
    versions: dict[str, str] = {
        "app_version": "1.0.0",
        "model_id": model_id,
        "model_sha256": model_sha_override or art["cand_sha"],
        "dataset_version": "vi-holdout-v1",
        "evaluator_version": "eval-lab-v1",
    }
    if include_adapter:
        inputs.append(
            {"role": "adapter", "path_or_id": str(art["adapter_path"]), "sha256": art["adapter_sha"]}
        )
        versions["adapter_sha256"] = art["adapter_sha"]
    return build_verification_scope(
        method=method,
        inputs=inputs,
        versions=versions,
        assumptions=["same_prompt_template", "same_temperature"],
        sample_count=sample_count,
        split="holdout",
        holdout_isolated=holdout_isolated,
        not_checked=["long_context_32k"],
        verdict=verdict,
        evidence_refs=[
            {
                "id": "ev-report-1",
                "kind": "paired_eval_report",
                "path": str(art["ev_path"]),
                "sha256": art["ev_sha"],
            }
        ],
    )


def _make_comparison(base_sha: str, cand_sha: str, *, score_source: str = "live_eval") -> dict[str, Any]:
    if score_source == "live_eval":
        return evaluate_and_compare_models(
            baseline_sha256=base_sha,
            candidate_sha256=cand_sha,
            baseline_runner=lambda p, _c: "bad" if "JSON" in p else "xin chào",
            candidate_runner=lambda p, _c: '{"status":"ok"}' if "JSON" in p else "xin chào",
            eval_cases=_eval_cases(),
            config=CONFIG,
        )
    return compare_candidate_artifacts(
        {
            "sha256": base_sha,
            "eval_config": dict(CONFIG),
            "score_source": score_source,
            "outputs": {"holdout-1": "bad", "reg-1": "xin chào"},
        },
        {
            "sha256": cand_sha,
            "eval_config": dict(CONFIG),
            "score_source": score_source,
            "outputs": {"holdout-1": '{"status":"ok"}', "reg-1": "xin chào"},
        },
        _eval_cases(),
        CONFIG,
    )


def _make_policy(**overrides: Any) -> SwapPolicy:
    params: dict[str, Any] = {
        "policy_id": "prod-vi-2b",
        "policy_digest": POLICY_DIGEST,
        "min_samples": 20,
        "require_holdout_isolated": True,
        "require_verification_scope": True,
        "require_live_eval": True,
    }
    params.update(overrides)
    return SwapPolicy(**params)


def _make_auth(cand_sha: str, **overrides: Any) -> SwapAuthorization:
    params: dict[str, Any] = {
        "caller_id": "autoforge-bot",
        "role": "autonomous_gate",
        "permissions": frozenset({"swap:promote"}),
        "approved": True,
        "target_sha256": cand_sha,
        "api_model_id": "serving-vi-2b",
        "policy_digest": POLICY_DIGEST,
    }
    params.update(overrides)
    return SwapAuthorization(**params)


# ---------------------------------------------------------------------------
# Happy path + explicit binding checks
# ---------------------------------------------------------------------------


def test_policy_gated_swap_succeeds_with_full_df126_binding(tmp_path: Path) -> None:
    art = _make_artifacts(tmp_path)
    scope = _make_scope(art, include_adapter=True)
    cmp_res = _make_comparison(art["base_sha"], art["cand_sha"])
    policy = _make_policy()
    auth = _make_auth(art["cand_sha"], adapter_sha256=art["adapter_sha"])
    state_path = tmp_path / "swap_state.json"

    ctrl = ModelSwapController(
        "serving-vi-2b",
        art["base_sha"],
        active_artifact_ref=str(art["base_path"]),
        state_path=state_path,
    )
    receipt = ctrl.swap(
        art["cand_sha"],
        confirmed=True,
        served_sha256_fn=lambda: art["cand_sha"],
        candidate_artifact_ref=str(art["cand_path"]),
        candidate_model_id="qwen2.5-2b-vi-v2",
        adapter_sha256=art["adapter_sha"],
        comparison=cmp_res,
        swap_mode=SwapMode.POLICY_GATED,
        policy=policy,
        authorization=auth,
        verification_scope=scope,
        baseline_artifact_path=art["base_path"],
        candidate_artifact_path=art["cand_path"],
        adapter_artifact_path=art["adapter_path"],
    )

    assert receipt["verified"] is True
    assert receipt["swap_mode"] == "policy_gated"
    assert receipt["verification_verdict"] == SwapVerificationVerdict.VERIFIED.value
    assert receipt["evidence_bypassed"] is False
    assert receipt["scope_content_sha256"] == scope["content_sha256"]
    assert receipt["policy_id"] == "prod-vi-2b"
    assert receipt["policy_digest"] == POLICY_DIGEST
    assert receipt["caller_id"] == "autoforge-bot"
    assert receipt["adapter_sha256"] == art["adapter_sha"]
    assert receipt["checked_inputs"] == 3
    assert receipt["checked_evidence"] == 1
    assert state_path.is_file()


# ---------------------------------------------------------------------------
# 1. Manual / self-reported score rejected for autonomous / policy-gated swap
# ---------------------------------------------------------------------------


def test_manual_and_self_reported_scores_rejected_in_policy_gated_swap(tmp_path: Path) -> None:
    art = _make_artifacts(tmp_path)
    scope = _make_scope(art)
    policy = _make_policy()
    auth = _make_auth(art["cand_sha"])
    ctrl = ModelSwapController("serving-vi-2b", art["base_sha"])

    # (a) user_imported comparison rejected
    imported_cmp = _make_comparison(art["base_sha"], art["cand_sha"], score_source="user_imported")
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            comparison=imported_cmp,
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope=scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.MANUAL_SCORE_REJECTED
    assert ctrl.active_sha256 == art["base_sha"]

    # (b) self_reported raw score source rejected
    self_reported_cmp = {
        **imported_cmp,
        "score_source": "self_reported",
        "score_provenance": {
            "baseline": "self_reported",
            "candidate": "self_reported",
            "effective": "self_reported",
            "verified_live": False,
        },
    }
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            comparison=self_reported_cmp,
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope=scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.MANUAL_SCORE_REJECTED

    # (c) manual_review DF-126 scope rejected for policy-gated swap
    manual_scope = _make_scope(art, method="manual_review")
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope=manual_scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.MANUAL_SCORE_REJECTED

    # (d) Missing scope (no DF-126 evidence) rejected
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope=None,
        )
    assert exc_info.value.reason_code == SwapErrorCode.EVIDENCE_MISSING

    # (e) FAIL / INCONCLUSIVE / UNVERIFIED scope verdicts rejected
    for bad_verdict in ("FAIL", "INCONCLUSIVE", "UNVERIFIED"):
        bad_scope = _make_scope(art, verdict=bad_verdict)
        with pytest.raises(SwapEvidenceError) as exc_info:
            ctrl.swap(
                art["cand_sha"],
                confirmed=True,
                served_sha256_fn=lambda: art["cand_sha"],
                swap_mode=SwapMode.POLICY_GATED,
                policy=policy,
                authorization=auth,
                verification_scope=bad_scope,
            )
        assert exc_info.value.reason_code == SwapErrorCode.SCOPE_VERDICT_REJECTED

    # (f) Legacy pre-DF-126 scope rejected
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope={"verdict": "PASS", "legacy_format": True},
        )
    assert exc_info.value.reason_code == SwapErrorCode.SCOPE_LEGACY_REJECTED

    assert ctrl.history == []
    assert len(ctrl.audit_log) >= 6


# ---------------------------------------------------------------------------
# 2. Tampered or digest-mismatched evidence/model file rejected fail-closed
# ---------------------------------------------------------------------------


def test_tampered_evidence_and_model_files_rejected_fail_closed(tmp_path: Path) -> None:
    art = _make_artifacts(tmp_path)
    scope = _make_scope(art, include_adapter=True)
    policy = _make_policy()
    auth = _make_auth(art["cand_sha"], adapter_sha256=art["adapter_sha"])
    ctrl = ModelSwapController("serving-vi-2b", art["base_sha"])

    # (a) Tampered scope content_sha256 digest
    tampered_scope = {**scope, "sample_count": 999}
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            adapter_sha256=art["adapter_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope=tampered_scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.EVIDENCE_TAMPERED

    # (b) Model SHA mismatch between scope and candidate swap target
    wrong_model_scope = _make_scope(art, model_sha_override=OTHER_SHA)
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=_make_auth(art["cand_sha"]),
            verification_scope=wrong_model_scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.IDENTITY_MISMATCH

    # (c) Evidence file modified on disk between eval and swap (TOCTOU)
    orig_ev = art["ev_path"].read_bytes()
    art["ev_path"].write_bytes(b'{"passed": 0, "total": 24}')
    try:
        with pytest.raises(SwapEvidenceError) as exc_info:
            ctrl.swap(
                art["cand_sha"],
                confirmed=True,
                served_sha256_fn=lambda: art["cand_sha"],
                adapter_sha256=art["adapter_sha"],
                swap_mode=SwapMode.POLICY_GATED,
                policy=policy,
                authorization=auth,
                verification_scope=scope,
            )
        assert exc_info.value.reason_code == SwapErrorCode.EVIDENCE_TAMPERED
    finally:
        art["ev_path"].write_bytes(orig_ev)

    # (d) Candidate model file modified on disk between eval and swap
    orig_cand = art["cand_path"].read_bytes()
    art["cand_path"].write_bytes(b"corrupted-candidate-weights")
    try:
        with pytest.raises(SwapEvidenceError) as exc_info:
            ctrl.swap(
                art["cand_sha"],
                confirmed=True,
                served_sha256_fn=lambda: art["cand_sha"],
                adapter_sha256=art["adapter_sha"],
                swap_mode=SwapMode.POLICY_GATED,
                policy=policy,
                authorization=auth,
                verification_scope=scope,
                candidate_artifact_path=art["cand_path"],
            )
        assert exc_info.value.reason_code == SwapErrorCode.ARTIFACT_TAMPERED
    finally:
        art["cand_path"].write_bytes(orig_cand)

    # (e) Adapter file modified on disk between eval and swap
    orig_adapter = art["adapter_path"].read_bytes()
    art["adapter_path"].write_bytes(b"tampered-adapter-weights")
    try:
        with pytest.raises(SwapEvidenceError) as exc_info:
            ctrl.swap(
                art["cand_sha"],
                confirmed=True,
                served_sha256_fn=lambda: art["cand_sha"],
                adapter_sha256=art["adapter_sha"],
                swap_mode=SwapMode.POLICY_GATED,
                policy=policy,
                authorization=auth,
                verification_scope=scope,
                adapter_artifact_path=art["adapter_path"],
            )
        assert exc_info.value.reason_code == SwapErrorCode.ARTIFACT_TAMPERED
    finally:
        art["adapter_path"].write_bytes(orig_adapter)

    # (f) Missing evidence file on disk
    ev_backup = art["ev_path"].read_bytes()
    art["ev_path"].unlink()
    try:
        with pytest.raises(SwapEvidenceError) as exc_info:
            ctrl.swap(
                art["cand_sha"],
                confirmed=True,
                served_sha256_fn=lambda: art["cand_sha"],
                adapter_sha256=art["adapter_sha"],
                swap_mode=SwapMode.POLICY_GATED,
                policy=policy,
                authorization=auth,
                verification_scope=scope,
            )
        assert exc_info.value.reason_code == SwapErrorCode.EVIDENCE_MISSING
    finally:
        art["ev_path"].write_bytes(ev_backup)

    assert ctrl.active_sha256 == art["base_sha"]


# ---------------------------------------------------------------------------
# 3. Permission or policy mismatch rejected
# ---------------------------------------------------------------------------


def test_permission_and_policy_mismatch_rejected(tmp_path: Path) -> None:
    art = _make_artifacts(tmp_path)
    scope = _make_scope(art)
    policy = _make_policy(min_samples=20, require_holdout_isolated=True)
    ctrl = ModelSwapController("serving-vi-2b", art["base_sha"])

    # (a) Missing authorization
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=None,
            verification_scope=scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.PERMISSION_DENIED

    # (b) Disallowed role / missing permission / unapproved
    for bad_auth in (
        _make_auth(art["cand_sha"], role="readonly_viewer"),
        _make_auth(art["cand_sha"], permissions=frozenset({"eval:read"})),
        _make_auth(art["cand_sha"], approved=False),
        _make_auth(OTHER_SHA),
        _make_auth(art["cand_sha"], api_model_id="different-alias"),
    ):
        with pytest.raises(SwapEvidenceError) as exc_info:
            ctrl.swap(
                art["cand_sha"],
                confirmed=True,
                served_sha256_fn=lambda: art["cand_sha"],
                swap_mode=SwapMode.POLICY_GATED,
                policy=policy,
                authorization=bad_auth,
                verification_scope=scope,
            )
        assert exc_info.value.reason_code in (
            SwapErrorCode.PERMISSION_DENIED,
            SwapErrorCode.IDENTITY_MISMATCH,
        )

    # (c) Policy digest mismatch
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=_make_auth(art["cand_sha"], policy_digest=OTHER_POLICY_DIGEST),
            verification_scope=scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.POLICY_MISMATCH

    # (d) Insufficient sample count for policy
    small_scope = _make_scope(art, sample_count=5)
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=_make_auth(art["cand_sha"]),
            verification_scope=small_scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.SCOPE_INSUFFICIENT_SAMPLES

    # (e) Non-isolated holdout rejected by policy
    leaky_scope = _make_scope(art, holdout_isolated=False)
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=_make_auth(art["cand_sha"]),
            verification_scope=leaky_scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.SCOPE_HOLDOUT_NOT_ISOLATED

    # (f) Candidate model_id mismatch
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            candidate_model_id="wrong-model-id",
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=_make_auth(art["cand_sha"]),
            verification_scope=scope,
        )
    assert exc_info.value.reason_code == SwapErrorCode.IDENTITY_MISMATCH

    assert ctrl.active_sha256 == art["base_sha"]
    assert ctrl.history == []


# ---------------------------------------------------------------------------
# 4. Mid-swap failure / wrong loaded model restores/keeps previous model safely
# ---------------------------------------------------------------------------


def test_mid_swap_failure_and_wrong_loaded_model_restore_previous(tmp_path: Path) -> None:
    art = _make_artifacts(tmp_path)
    scope = _make_scope(art)
    policy = _make_policy()
    auth = _make_auth(art["cand_sha"])
    state_path = tmp_path / "swap_state.json"
    ctrl = ModelSwapController(
        "serving-vi-2b",
        art["base_sha"],
        active_artifact_ref=str(art["base_path"]),
        state_path=state_path,
    )

    runtime = {"loaded": art["base_sha"], "restores": 0}

    def failing_apply(target: str) -> str:
        runtime["loaded"] = target
        raise RuntimeError("GPU OOM during model reload")

    def restore(prev: str) -> str:
        runtime["restores"] += 1
        runtime["loaded"] = prev
        return prev

    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: runtime["loaded"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope=scope,
            apply_swap_fn=failing_apply,
            restore_fn=restore,
        )
    assert exc_info.value.reason_code == SwapErrorCode.LOAD_FAILED
    assert runtime["loaded"] == art["base_sha"]
    assert runtime["restores"] == 1
    assert ctrl.active_sha256 == art["base_sha"]
    assert ctrl.pending_swap is None
    assert ctrl.history == []
    assert ctrl.audit_log[-1]["rollback_verified"] is True

    # Wrong loaded model reported after apply -> auto-restores previous model
    def wrong_model_apply(_target: str) -> str:
        runtime["loaded"] = OTHER_SHA
        return OTHER_SHA

    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: runtime["loaded"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope=scope,
            apply_swap_fn=wrong_model_apply,
            restore_fn=restore,
        )
    assert exc_info.value.reason_code == SwapErrorCode.SERVED_DIGEST_MISMATCH
    assert runtime["loaded"] == art["base_sha"]
    assert runtime["restores"] == 2
    assert ctrl.active_sha256 == art["base_sha"]
    assert ctrl.audit_log[-1]["rollback_verified"] is True

    # Failed restore surfaces explicit ROLLBACK_FAILED fail-closed error
    def broken_restore(_prev: str) -> str:
        raise RuntimeError("disk offline during rollback")

    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: OTHER_SHA,
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=auth,
            verification_scope=scope,
            apply_swap_fn=wrong_model_apply,
            restore_fn=broken_restore,
        )
    assert exc_info.value.reason_code == SwapErrorCode.ROLLBACK_FAILED
    assert ctrl.active_sha256 == art["base_sha"]
    assert ctrl.audit_log[-1]["rollback_verified"] is False


# ---------------------------------------------------------------------------
# 5. Recovery after simulated restart preserves serving pointer and audit trail
# ---------------------------------------------------------------------------


def test_recovery_after_simulated_restart_preserves_pointer_and_audit_trail(tmp_path: Path) -> None:
    art = _make_artifacts(tmp_path)
    scope = _make_scope(art)
    policy = _make_policy()
    auth = _make_auth(art["cand_sha"])
    state_path = tmp_path / "persisted" / "swap_state.json"

    ctrl = ModelSwapController(
        "serving-vi-2b",
        art["base_sha"],
        active_artifact_ref=str(art["base_path"]),
        state_path=state_path,
    )
    # Record a rejected attempt first
    with pytest.raises(SwapEvidenceError):
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            policy=policy,
            authorization=None,
            verification_scope=scope,
        )

    # Commit a valid swap
    swap_receipt = ctrl.swap(
        art["cand_sha"],
        confirmed=True,
        served_sha256_fn=lambda: art["cand_sha"],
        candidate_artifact_ref=str(art["cand_path"]),
        swap_mode=SwapMode.POLICY_GATED,
        policy=policy,
        authorization=auth,
        verification_scope=scope,
    )

    # Simulate process restart by loading from disk into a fresh controller
    restarted = ModelSwapController.from_state(state_path)
    assert restarted.api_model_id == "serving-vi-2b"
    assert restarted.active_sha256 == art["cand_sha"]
    assert restarted.previous_sha256 == art["base_sha"]
    assert restarted.active_artifact_ref == str(art["cand_path"])
    assert restarted.previous_artifact_ref == str(art["base_path"])
    assert restarted.history == [swap_receipt]
    assert len(restarted.audit_log) == 2
    assert restarted.audit_log[0]["action"] == "swap_rejected"
    assert restarted.audit_log[1]["action"] == "swap"

    # Rollback after restart restores exact previous serving model
    rb = restarted.rollback(confirmed=True, served_sha256_fn=lambda: art["base_sha"])
    assert rb["active_sha256"] == art["base_sha"]
    assert rb["active_artifact_ref"] == str(art["base_path"])

    # Reload again and verify rollback persisted cleanly
    restarted2 = ModelSwapController.from_state(state_path)
    assert restarted2.active_sha256 == art["base_sha"]
    assert restarted2.previous_sha256 == art["cand_sha"]
    assert len(restarted2.history) == 2
    assert len(restarted2.audit_log) == 3

    # Tampered state file is rejected fail-closed on restart
    raw_state = json.loads(state_path.read_text(encoding="utf-8"))
    raw_state["active_sha256"] = OTHER_SHA
    state_path.write_text(json.dumps(raw_state), encoding="utf-8")
    with pytest.raises(SwapEvidenceError) as exc_info:
        ModelSwapController.from_state(state_path)
    assert exc_info.value.reason_code == SwapErrorCode.STATE_CORRUPTED


# ---------------------------------------------------------------------------
# Explicit manual human override (authorized, audited, never silent)
# ---------------------------------------------------------------------------


def test_explicit_manual_override_allowed_only_for_authorized_human(tmp_path: Path) -> None:
    art = _make_artifacts(tmp_path)
    ctrl = ModelSwapController("serving-vi-2b", art["base_sha"])

    # Cannot use manual override in policy_gated mode
    override = ManualOverrideAuthorization(
        authorized_by="owner-alice",
        actor_kind="human",
        role="owner",
        permissions=frozenset({"swap:manual_override"}),
        reason="Emergency hotfix approved during outage",
        target_sha256=art["cand_sha"],
        ticket_or_ref="INC-1042",
    )
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.POLICY_GATED,
            manual_override=override,
        )
    assert exc_info.value.reason_code == SwapErrorCode.OVERRIDE_FORBIDDEN

    # Autonomous agent actor cannot invoke manual override
    bot_override = ManualOverrideAuthorization(
        authorized_by="autoforge-bot",
        actor_kind="agent",
        role="owner",
        permissions=frozenset({"swap:manual_override"}),
        reason="Trying to bypass gate",
        target_sha256=art["cand_sha"],
    )
    with pytest.raises(SwapEvidenceError) as exc_info:
        ctrl.swap(
            art["cand_sha"],
            confirmed=True,
            served_sha256_fn=lambda: art["cand_sha"],
            swap_mode=SwapMode.MANUAL_OVERRIDE,
            manual_override=bot_override,
        )
    assert exc_info.value.reason_code == SwapErrorCode.OVERRIDE_INVALID

    # Valid authorized human override succeeds and is explicitly flagged in receipt
    receipt = ctrl.swap(
        art["cand_sha"],
        confirmed=True,
        served_sha256_fn=lambda: art["cand_sha"],
        swap_mode=SwapMode.MANUAL_OVERRIDE,
        manual_override=override,
    )
    assert receipt["swap_mode"] == "manual_override"
    assert receipt["manual_override"] is True
    assert receipt["evidence_bypassed"] is True
    assert receipt["verified_evidence"] is False
    assert receipt["verification_verdict"] == SwapVerificationVerdict.MANUAL_OVERRIDE_AUTHORIZED.value
    assert receipt["override_actor"] == "owner-alice"
    assert receipt["override_reason"] == "Emergency hotfix approved during outage"
    assert receipt["override_ticket_or_ref"] == "INC-1042"


# ---------------------------------------------------------------------------
# AutoForge integration smoke check with DF-126 verification scope
# ---------------------------------------------------------------------------


def test_autoforge_forwards_df126_verification_scope_to_gated_swap(tmp_path: Path) -> None:
    art = _make_artifacts(tmp_path)
    scope = _make_scope(art)
    orch = AutoForgeOrchestrator(tmp_path / "autoforge_state")
    req = AutoForgeRequest(
        project_id="proj-df127",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        dataset_rows=(
            '{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"1"}]}',
            '{"messages":[{"role":"user","content":"b"},{"role":"assistant","content":"2"}]}',
            '{"messages":[{"role":"user","content":"c"},{"role":"assistant","content":"3"}]}',
            '{"messages":[{"role":"user","content":"d"},{"role":"assistant","content":"4"}]}',
        ),
        available_vram_gb=16.0,
        active_sha256=art["base_sha"],
        api_model_id="serving-vi-2b",
        serving_active=False,
        impact_policy=ImpactGatePolicy(min_samples=20, max_regression_rate=0.02, min_pass_rate=0.5),
    )
    plan = orch.build_plan(req)
    policy = _make_policy(policy_digest=plan.policy_digest)
    auth = _make_auth(art["cand_sha"], policy_digest=plan.policy_digest)

    # First: tampered scope blocks promotion inside AutoForge
    tampered_scope = {**scope, "sample_count": 999}
    bad_exec = AutoForgeExecutors(
        train_fn=lambda _ctx: {"checkpoint_path": str(tmp_path / "ckpt1")},
        export_fn=lambda _ctx: {"candidate_sha256": art["cand_sha"], "artifact_path": str(art["cand_path"])},
        impact_eval_fn=lambda ctx: {
            "policy_digest": ctx["policy_digest"],
            "release_artifact": {"content_digest": ctx["candidate_sha256"]},
            "candidate_eval": {
                "content_digest": ctx["candidate_sha256"],
                "verification_tier": "VERIFIED_LOCAL",
                "stale": False,
                "contamination_status": "CLEAN",
            },
            "comparison": {
                "status": "COMPARABLE",
                "contamination_status": "CLEAN",
                "n_paired": 24,
                "regression_rate": 0.0,
                "candidate_pass_rate": 0.95,
                "score_source": "live_eval",
            },
            "verification_scope": tampered_scope,
            "swap_policy": policy,
            "swap_authorization": auth,
        },
        served_sha256_fn=lambda: art["cand_sha"],
    )
    blocked = orch.run(req, executors=bad_exec, confirm_swap=True, intent_key="df127-bad")
    assert blocked["promoted"] is False
    assert blocked["serving_model_untouched"] is True
    assert any("verification_scope_digest_mismatch" in r for r in blocked["impact_gate"]["reasons"])

    # Second: valid scope + policy + auth promotes cleanly (fresh orchestrator state to avoid DF-111 replay)
    orch_good = AutoForgeOrchestrator(tmp_path / "autoforge_state_good")
    good_exec = AutoForgeExecutors(
        train_fn=lambda _ctx: {"checkpoint_path": str(tmp_path / "ckpt2")},
        export_fn=lambda _ctx: {"candidate_sha256": art["cand_sha"], "artifact_path": str(art["cand_path"])},
        impact_eval_fn=lambda ctx: {
            "policy_digest": ctx["policy_digest"],
            "release_artifact": {"content_digest": ctx["candidate_sha256"]},
            "candidate_eval": {
                "content_digest": ctx["candidate_sha256"],
                "verification_tier": "VERIFIED_LOCAL",
                "stale": False,
                "contamination_status": "CLEAN",
            },
            "comparison": {
                "status": "COMPARABLE",
                "contamination_status": "CLEAN",
                "n_paired": 24,
                "regression_rate": 0.0,
                "candidate_pass_rate": 0.95,
                "score_source": "live_eval",
            },
            "verification_scope": scope,
            "swap_policy": policy,
            "swap_authorization": auth,
            "candidate_artifact_path": str(art["cand_path"]),
            "baseline_artifact_path": str(art["base_path"]),
        },
        served_sha256_fn=lambda: art["cand_sha"],
    )
    promoted = orch_good.run(req, executors=good_exec, confirm_swap=True, intent_key="df127-good")
    assert promoted["outcome"] == "promoted"
    assert promoted["promoted"] is True
    assert promoted["swap_receipt"]["scope_content_sha256"] == scope["content_sha256"]
    assert promoted["swap_receipt"]["verification_verdict"] == "VERIFIED"
    # Verify StudioError compatibility on SwapEvidenceError
    assert issubclass(SwapEvidenceError, StudioError)
