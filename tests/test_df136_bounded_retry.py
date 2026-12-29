from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state import create_project
from dataforge_workbench.studio.bounded_retry import (
    DEFAULT_BLOCKED_METHODS,
    FORBIDDEN_SELECTION_SPLITS,
    PERMITTED_SELECTION_SPLITS,
    AttemptOutcome,
    AttemptRequest,
    BoundedRetryCampaign,
    BoundedRetryError,
    BudgetIncreaseApproval,
    BudgetIncreaseForbiddenError,
    CampaignState,
    CampaignStoppedError,
    HoldoutSelectionBlockedError,
    LedgerIntegrityError,
    MethodNotPermittedError,
    RetryBudget,
    StopReason,
)


def _make_project(base: Path, folder: str, name: str) -> tuple[Path, str]:
    ws = base / folder
    ws.mkdir(parents=True, exist_ok=True)
    ident = create_project(
        ws,
        display_name=name,
        initializer=lambda root: init_workspace(root, persist_identity=False),
    )
    assert ident.project_id is not None
    return ws, ident.project_id


def _default_budget(**overrides: object) -> RetryBudget:
    params: dict[str, object] = {
        "max_attempts": 4,
        "max_wall_seconds": 120.0,
        "max_cost_units": 10.0,
        "max_no_gain_streak": 3,
    }
    params.update(overrides)
    return RetryBudget(**params)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("max_attempts", 0),
        ("max_attempts", -1),
        ("max_attempts", True),
        ("max_attempts", 1.5),
        ("max_wall_seconds", 0.0),
        ("max_wall_seconds", -5.0),
        ("max_wall_seconds", False),
        ("max_wall_seconds", math.nan),
        ("max_wall_seconds", math.inf),
        ("max_cost_units", 0.0),
        ("max_cost_units", -0.1),
        ("max_cost_units", True),
        ("max_cost_units", math.nan),
        ("max_cost_units", -math.inf),
        ("max_no_gain_streak", 0),
        ("max_no_gain_streak", -2),
        ("max_no_gain_streak", True),
        ("max_no_gain_streak", 2.0),
    ],
)
def test_retry_budget_rejects_invalid_values(field_name: str, bad_value: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        _default_budget(**{field_name: bad_value})


def test_allowlist_blocks_disallowed_experimental_and_unapproved_methods(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-a", "Project Alpha")

    # Cannot whitelist globally blocked, experimental, or unapproved methods at creation.
    for bad_method in sorted(DEFAULT_BLOCKED_METHODS):
        with pytest.raises(MethodNotPermittedError):
            BoundedRetryCampaign.create(
                ws,
                project_id=pid,
                campaign_id="camp-blocked-init",
                budget=_default_budget(),
                permitted_methods=("lora_lr_sweep", bad_method),
            )

    with pytest.raises(MethodNotPermittedError):
        BoundedRetryCampaign.create(
            ws,
            project_id=pid,
            campaign_id="camp-exp-init",
            budget=_default_budget(),
            permitted_methods=("lora_lr_sweep", "my_exp"),
            experimental_methods=("my_exp",),
        )

    campaign = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-allow",
        budget=_default_budget(),
        permitted_methods=("lora_lr_sweep", "lora_rank_sweep"),
        experimental_methods=("new_optimizer",),
        unapproved_methods=("weight_surgery_v2",),
    )

    called = 0

    def executor(_req: AttemptRequest) -> AttemptOutcome:
        nonlocal called
        called += 1
        return AttemptOutcome(score=0.8, cost_units=1.0, elapsed_seconds=1.0)

    # Disallowed method stops campaign without invoking executor and records audit entry.
    with pytest.raises(MethodNotPermittedError):
        campaign.run_attempt(
            idempotency_key="k-bad-1",
            method_id="new_optimizer",
            eval_split="val",
            executor=executor,
        )

    assert called == 0
    assert campaign.state == CampaignState.STOPPED
    assert campaign.stop_reason == StopReason.METHOD_DISALLOWED
    assert campaign.attempts_used == 0
    assert len(campaign.attempts) == 1
    assert campaign.attempts[0].status == "blocked"
    assert campaign.attempts[0].method_id == "new_optimizer"

    # Restart sees the exact persisted stop reason and audit history.
    reloaded = BoundedRetryCampaign.load(ws, project_id=pid, campaign_id="camp-allow")
    assert reloaded.state == CampaignState.STOPPED
    assert reloaded.stop_reason == StopReason.METHOD_DISALLOWED
    assert len(reloaded.attempts) == 1

    with pytest.raises(CampaignStoppedError):
        reloaded.run_attempt(
            idempotency_key="k-after-stop",
            method_id="lora_lr_sweep",
            eval_split="val",
            executor=executor,
        )
    assert called == 0


def test_holdout_and_non_validation_splits_blocked_before_execution(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-h", "Project Holdout")

    for idx, split in enumerate((*sorted(FORBIDDEN_SELECTION_SPLITS), "train", "test", "HOLDOut")):
        campaign = BoundedRetryCampaign.create(
            ws,
            project_id=pid,
            campaign_id=f"camp-split-{idx}",
            budget=_default_budget(),
            permitted_methods=("lora_lr_sweep",),
        )
        called = False

        def executor(_req: AttemptRequest) -> AttemptOutcome:
            nonlocal called
            called = True
            return AttemptOutcome(score=0.99, cost_units=1.0, elapsed_seconds=1.0)

        with pytest.raises(HoldoutSelectionBlockedError):
            campaign.run_attempt(
                idempotency_key=f"k-{idx}",
                method_id="lora_lr_sweep",
                eval_split=split,
                executor=executor,
            )

        assert not called
        assert campaign.state == CampaignState.STOPPED
        assert campaign.stop_reason == StopReason.HOLDOUT_SELECTION_BLOCKED
        assert campaign.best_candidate is None
        assert campaign.attempts_used == 0
        assert campaign.attempts[-1].status == "blocked"


def test_executor_returning_holdout_split_is_blocked_without_updating_best(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-hexec", "Project Holdout Exec")
    campaign = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-hexec",
        budget=_default_budget(),
        permitted_methods=("lora_lr_sweep",),
    )

    def sneaky_executor(_req: AttemptRequest) -> AttemptOutcome:
        return AttemptOutcome(score=0.95, cost_units=1.0, elapsed_seconds=1.0, eval_split="private_test")

    with pytest.raises(HoldoutSelectionBlockedError):
        campaign.run_attempt(
            idempotency_key="k-sneaky",
            method_id="lora_lr_sweep",
            eval_split="val",
            executor=sneaky_executor,
        )

    assert campaign.state == CampaignState.STOPPED
    assert campaign.stop_reason == StopReason.HOLDOUT_SELECTION_BLOCKED
    assert campaign.best_candidate is None
    assert campaign.attempts_used == 0


def test_post_selection_holdout_report_is_separate_and_read_only(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-post", "Project Post")
    campaign = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-post",
        budget=_default_budget(max_attempts=1),
        permitted_methods=("lora_lr_sweep",),
    )

    # Cannot record holdout report while campaign selection is still active.
    with pytest.raises(HoldoutSelectionBlockedError):
        campaign.record_post_selection_holdout_report(
            eval_split="holdout",
            metrics={"f1": 0.91},
        )

    assert sorted(PERMITTED_SELECTION_SPLITS) == ["dev", "val", "validation"]
    result = campaign.run_attempt(
        idempotency_key="k-val-1",
        method_id="lora_lr_sweep",
        eval_split="validation",
        executor=lambda _req: AttemptOutcome(score=0.77, cost_units=2.0, elapsed_seconds=5.0),
    )
    assert result.state == CampaignState.STOPPED
    assert result.stop_reason == StopReason.BUDGET_ATTEMPTS_EXHAUSTED
    assert result.best_candidate is not None
    best_before = result.best_candidate

    report = campaign.record_post_selection_holdout_report(
        eval_split="holdout",
        metrics={"f1": 0.74},
    )
    assert report["read_only"] is True
    assert report["eval_split"] == "holdout"
    assert report["candidate_attempt_id"] == best_before.attempt_id

    # Mutating returned dict does not mutate internal state.
    report["metrics"]["f1"] = 999.0
    stored = campaign.post_selection_holdout_report
    assert stored is not None
    assert stored["metrics"]["f1"] == 0.74
    assert campaign.best_candidate == best_before

    # Write-once: cannot overwrite to cherry-pick holdout results.
    with pytest.raises(HoldoutSelectionBlockedError):
        campaign.record_post_selection_holdout_report(
            eval_split="holdout",
            metrics={"f1": 0.99},
        )

    reloaded = BoundedRetryCampaign.load(ws, project_id=pid, campaign_id="camp-post")
    assert reloaded.post_selection_holdout_report == stored
    assert reloaded.best_candidate == best_before


def test_budget_increase_requires_human_non_mcp_approval_and_digest_match(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-b", "Project Budget")
    initial = _default_budget(max_attempts=1, max_cost_units=5.0)
    campaign = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-budget",
        budget=initial,
        permitted_methods=("lora_lr_sweep",),
    )
    campaign.run_attempt(
        idempotency_key="k1",
        method_id="lora_lr_sweep",
        eval_split="dev",
        executor=lambda _req: AttemptOutcome(score=0.5, cost_units=1.0, elapsed_seconds=2.0),
    )
    assert campaign.state == CampaignState.STOPPED
    assert campaign.stop_reason == StopReason.BUDGET_ATTEMPTS_EXHAUSTED
    raised = _default_budget(max_attempts=3, max_cost_units=5.0)
    digest = campaign.campaign_digest

    # None, MCP, agent, system, empty approver, and mismatched digest all fail closed.
    bad_approvals: list[BudgetIncreaseApproval | None] = [
        None,
        BudgetIncreaseApproval(actor_kind="mcp", approver_id="mcp-tool", campaign_digest=digest, reason="more"),
        BudgetIncreaseApproval(actor_kind="agent", approver_id="auto-agent", campaign_digest=digest, reason="more"),
        BudgetIncreaseApproval(actor_kind="system", approver_id="loop", campaign_digest=digest, reason="more"),
        BudgetIncreaseApproval(actor_kind="human", approver_id="   ", campaign_digest=digest, reason="more"),
        BudgetIncreaseApproval(actor_kind="human", approver_id="alice", campaign_digest="0" * 64, reason="more"),
    ]
    for bad in bad_approvals:
        with pytest.raises(BudgetIncreaseForbiddenError):
            campaign.increase_budget(raised, approval=bad)
        assert campaign.budget == initial
        assert campaign.state == CampaignState.STOPPED
        assert campaign.stop_reason == StopReason.BUDGET_ATTEMPTS_EXHAUSTED

    # Valid human approval matching campaign_digest raises budget and re-opens exhausted campaign.
    good = BudgetIncreaseApproval(
        actor_kind="human",
        approver_id="operator-alice",
        campaign_digest=digest,
        reason="Approved 2 extra trials after reviewing dev curve",
    )
    assert campaign.increase_budget(raised, approval=good) == raised
    assert campaign.state == CampaignState.PENDING
    assert campaign.stop_reason is None
    assert len(campaign.budget_changes) == 1

    # Persisted across restart and cannot be decreased.
    reloaded = BoundedRetryCampaign.load(ws, project_id=pid, campaign_id="camp-budget")
    assert reloaded.budget == raised
    assert reloaded.remaining_attempts == 2
    assert len(reloaded.budget_changes) == 1

    with pytest.raises(ValueError):
        reloaded.increase_budget(
            initial,
            approval=BudgetIncreaseApproval(
                actor_kind="human",
                approver_id="operator-alice",
                campaign_digest=reloaded.campaign_digest,
                reason="shrink",
            ),
        )


def test_restart_recovery_idempotency_and_exhaustion_stop_reasons(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-r", "Project Restart")
    campaign = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-restart",
        budget=_default_budget(
            max_attempts=5,
            max_wall_seconds=100.0,
            max_cost_units=10.0,
            max_no_gain_streak=3,
        ),
        permitted_methods=("lora_lr_sweep",),
    )

    calls = 0

    def run_once(req: AttemptRequest) -> AttemptOutcome:
        nonlocal calls
        calls += 1
        return AttemptOutcome(score=0.60, cost_units=3.5, elapsed_seconds=12.5, metadata={"lr": 1e-4})

    first = campaign.run_attempt(
        idempotency_key="trial-1",
        method_id="lora_lr_sweep",
        eval_split="val",
        executor=run_once,
    )
    assert first.replayed is False
    assert calls == 1

    # Reload from disk and verify exact remaining budget & state.
    reloaded = BoundedRetryCampaign.load(ws, project_id=pid, campaign_id="camp-restart")
    assert reloaded.attempts_used == 1
    assert reloaded.remaining_attempts == 4
    assert reloaded.elapsed_seconds == pytest.approx(12.5)
    assert reloaded.remaining_wall_seconds == pytest.approx(87.5)
    assert reloaded.cost_units_used == pytest.approx(3.5)
    assert reloaded.remaining_cost_units == pytest.approx(6.5)
    assert reloaded.no_gain_streak == 0
    assert reloaded.best_candidate is not None
    assert reloaded.best_candidate.score == pytest.approx(0.60)

    # Re-submitting same idempotency_key returns recorded attempt without double-charging.
    replayed = reloaded.run_attempt(
        idempotency_key="trial-1",
        method_id="lora_lr_sweep",
        eval_split="val",
        executor=run_once,
    )
    assert replayed.replayed is True
    assert replayed.record == first.record
    assert calls == 1
    assert reloaded.attempts_used == 1
    assert reloaded.cost_units_used == pytest.approx(3.5)

    # Conflicting method/split on same idempotency_key fails closed.
    with pytest.raises(BoundedRetryError):
        reloaded.run_attempt(
            idempotency_key="trial-1",
            method_id="lora_lr_sweep",
            eval_split="dev",
            executor=run_once,
        )

    # Trigger cost exhaustion on next attempt.
    second = reloaded.run_attempt(
        idempotency_key="trial-2",
        method_id="lora_lr_sweep",
        eval_split="val",
        executor=lambda _req: AttemptOutcome(score=0.65, cost_units=6.5, elapsed_seconds=5.0),
    )
    assert second.state == CampaignState.STOPPED
    assert second.stop_reason == StopReason.BUDGET_COST_EXHAUSTED
    assert second.remaining_cost_units == pytest.approx(0.0)
    assert second.best_candidate is not None
    assert second.best_candidate.score == pytest.approx(0.65)

    # Completed idempotency key still replays even after campaign stopped.
    replayed_after_stop = reloaded.run_attempt(
        idempotency_key="trial-2",
        method_id="lora_lr_sweep",
        eval_split="val",
        executor=run_once,
    )
    assert replayed_after_stop.replayed is True
    assert replayed_after_stop.record == second.record
    assert calls == 1

    # Fresh key refused immediately without calling executor.
    with pytest.raises(CampaignStoppedError) as exc_info:
        reloaded.run_attempt(
            idempotency_key="trial-3",
            method_id="lora_lr_sweep",
            eval_split="val",
            executor=run_once,
        )
    assert exc_info.value.stop_reason == StopReason.BUDGET_COST_EXHAUSTED
    assert calls == 1


def test_time_plateau_target_and_cancel_stop_reasons(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-s", "Project StopReasons")

    # 1. Time exhaustion
    c_time = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-time",
        budget=_default_budget(max_wall_seconds=10.0),
        permitted_methods=("m1",),
    )
    r_time = c_time.run_attempt(
        idempotency_key="t1",
        method_id="m1",
        eval_split="val",
        executor=lambda _req: AttemptOutcome(score=0.4, cost_units=0.5, elapsed_seconds=10.0),
    )
    assert r_time.stop_reason == StopReason.BUDGET_TIME_EXHAUSTED

    # 2. No-gain plateau
    c_plat = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-plat",
        budget=_default_budget(max_attempts=10, max_no_gain_streak=2),
        permitted_methods=("m1",),
        min_delta=0.05,
    )
    c_plat.run_attempt(
        idempotency_key="p1",
        method_id="m1",
        eval_split="val",
        executor=lambda _req: AttemptOutcome(score=0.50, cost_units=0.5, elapsed_seconds=1.0),
    )
    c_plat.run_attempt(
        idempotency_key="p2",
        method_id="m1",
        eval_split="val",
        executor=lambda _req: AttemptOutcome(score=0.52, cost_units=0.5, elapsed_seconds=1.0),
    )
    r_plat = c_plat.run_attempt(
        idempotency_key="p3",
        method_id="m1",
        eval_split="val",
        executor=lambda _req: AttemptOutcome(score=0.49, cost_units=0.5, elapsed_seconds=1.0),
    )
    assert r_plat.state == CampaignState.STOPPED
    assert r_plat.stop_reason == StopReason.NO_GAIN_PLATEAU
    assert r_plat.best_candidate is not None
    assert r_plat.best_candidate.score == pytest.approx(0.50)

    # 3. Target reached
    c_tgt = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-tgt",
        budget=_default_budget(),
        permitted_methods=("m1",),
        higher_is_better=False,
        target_score=0.20,
    )
    r_tgt = c_tgt.run_attempt(
        idempotency_key="g1",
        method_id="m1",
        eval_split="dev",
        executor=lambda _req: AttemptOutcome(score=0.18, cost_units=1.0, elapsed_seconds=1.0),
    )
    assert r_tgt.state == CampaignState.COMPLETED
    assert r_tgt.stop_reason == StopReason.TARGET_REACHED

    # 4. Explicit cancel persists across restart
    c_cancel = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-cancel",
        budget=_default_budget(),
        permitted_methods=("m1",),
    )
    assert c_cancel.cancel("stopped by operator", cancelled_by="alice") == StopReason.USER_CANCELLED
    reloaded = BoundedRetryCampaign.load(ws, project_id=pid, campaign_id="camp-cancel")
    assert reloaded.state == CampaignState.STOPPED
    assert reloaded.stop_reason == StopReason.USER_CANCELLED
    with pytest.raises(CampaignStoppedError):
        reloaded.run_attempt(
            idempotency_key="after-cancel",
            method_id="m1",
            eval_split="val",
            executor=lambda _req: AttemptOutcome(score=0.9, cost_units=1.0, elapsed_seconds=1.0),
        )


def test_cross_project_access_and_symlink_ledger_rejected(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-a", "Project Alpha")
    ws_b, pid_b = _make_project(tmp_path, "proj-b", "Project Beta")

    campaign_a = BoundedRetryCampaign.create(
        ws_a,
        project_id=pid_a,
        campaign_id="camp-iso",
        budget=_default_budget(),
        permitted_methods=("m1",),
    )
    assert campaign_a.ledger_path.exists()

    # Wrong project_id against ws_a rejected by verify_project_target.
    with pytest.raises(ProjectGateError) as exc:
        BoundedRetryCampaign.load(ws_a, project_id=pid_b, campaign_id="camp-iso")
    assert exc.value.code == "project_mismatch"

    # Copying Project A's ledger into Project B's directory fails closed on project_id check.
    dir_b = ws_b / "studio" / "bounded_retry"
    dir_b.mkdir(parents=True, exist_ok=True)
    (dir_b / "camp-iso.json").write_text(
        campaign_a.ledger_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(ProjectGateError) as exc2:
        BoundedRetryCampaign.load(ws_b, project_id=pid_b, campaign_id="camp-iso")
    assert exc2.value.code == "project_mismatch"

    # Symlinked ledger file rejected.
    sym_dir = ws_a / "studio" / "bounded_retry"
    sym_path = sym_dir / "camp-sym.json"
    sym_path.symlink_to(campaign_a.ledger_path)
    with pytest.raises(ValueError):
        BoundedRetryCampaign.load(ws_a, project_id=pid_a, campaign_id="camp-sym")

    # Non-finite JSON (both string and bare NaN token) tampered into ledger rejected fail-closed.
    tampered = json.loads(campaign_a.ledger_path.read_text(encoding="utf-8"))
    tampered["cost_units_used"] = "NaN"
    (sym_dir / "camp-bad.json").write_text(json.dumps({**tampered, "campaign_id": "camp-bad"}), encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        BoundedRetryCampaign.load(ws_a, project_id=pid_a, campaign_id="camp-bad")

    raw_nan = json.dumps({**tampered, "campaign_id": "camp-nan", "cost_units_used": 0.0}).replace(
        '"cost_units_used": 0.0',
        '"cost_units_used": NaN',
    )
    (sym_dir / "camp-nan.json").write_text(raw_nan, encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        BoundedRetryCampaign.load(ws_a, project_id=pid_a, campaign_id="camp-nan")


def test_executor_exception_is_accounted_and_bounded(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-exc", "Project Exc")
    campaign = BoundedRetryCampaign.create(
        ws,
        project_id=pid,
        campaign_id="camp-exc",
        budget=_default_budget(max_attempts=2, max_no_gain_streak=5),
        permitted_methods=("m1",),
    )

    def boom(_req: AttemptRequest) -> AttemptOutcome:
        raise RuntimeError("transient gpu oom")

    first = campaign.run_attempt(
        idempotency_key="e1",
        method_id="m1",
        eval_split="val",
        executor=boom,
    )
    assert first.record.status == "failed"
    assert first.record.error is not None
    assert "RuntimeError: transient gpu oom" in first.record.error
    assert first.state == CampaignState.RUNNING
    assert campaign.attempts_used == 1
    assert campaign.no_gain_streak == 1
    assert campaign.best_candidate is None

    second = campaign.run_attempt(
        idempotency_key="e2",
        method_id="m1",
        eval_split="val",
        executor=boom,
    )
    assert second.state == CampaignState.STOPPED
    assert second.stop_reason == StopReason.BUDGET_ATTEMPTS_EXHAUSTED
    assert campaign.attempts_used == 2

