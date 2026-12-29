"""DF-155 tests: Paper2Exec conflict resolution following user choice A / B / C."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataforge_workbench.research_map.compatibility import (
    EvidenceRef,
    MethodSpec,
    ProjectConstraints,
    ResourceEstimate,
    WeightRegionAccess,
)
from dataforge_workbench.research_map.conflict_resolution import (
    AdaptationProposal,
    BudgetLimit,
    ConflictDescriptor,
    ConflictingRequirement,
    HypothesisProposal,
    MethodTimingAdjustment,
    adapt_known_method,
    explain_and_halt,
    explore_new_hypothesis,
    load_conflict_ledger,
    record_branch_outcome,
    record_hypothesis_usage,
    resolve_conflict,
    resolve_continue_intent,
    resume_halted_check,
)
from dataforge_workbench.research_map.store import RevisionConflictError


def _conflict(
    *,
    conflict_id: str = "cnf-emb-01",
    group_id: str = "grp-blocked-01",
    timing_mandatory_a: bool = False,
    timing_mandatory_b: bool = False,
    independent_approved_groups: list[str] | None = None,
) -> ConflictDescriptor:
    return ConflictDescriptor(
        conflict_id=conflict_id,
        group_id=group_id,
        plan_revision=2,
        methods=["freeze_emb", "update_emb"],
        requirement_a=ConflictingRequirement(
            method_id="freeze_emb",
            requirement="Freeze table X during step_1",
            region="embeddings",
            access="freeze",
            step="step_1",
            timing_mandatory=timing_mandatory_a,
            evidence_refs=[EvidenceRef(location="paperA Sec 3.1, p.4", evidence_id="ev-a1")],
        ),
        requirement_b=ConflictingRequirement(
            method_id="update_emb",
            requirement="Update table X during step_1",
            region="embeddings",
            access="update",
            step="step_1",
            timing_mandatory=timing_mandatory_b,
            evidence_refs=[EvidenceRef(location="paperB Sec 2.2, p.2", evidence_id="ev-b1")],
        ),
        condition="freeze_emb (freeze) and update_emb (update) both target 'embeddings' at step_1",
        change_needed="Defer update_emb to step_2 (if timing is flexible) or introduce a separate residual adapter",
        independent_approved_groups=(
            independent_approved_groups
            if independent_approved_groups is not None
            else ["grp-approved-eval", "grp-approved-token"]
        ),
    )


def _group_methods(
    *,
    timing_mandatory_a: bool = False,
    timing_mandatory_b: bool = False,
    extra_vram_c: float | None = None,
) -> list[MethodSpec]:
    methods = [
        MethodSpec(
            method_id="freeze_emb",
            item_id="item-a",
            paper_id="paper-a",
            purpose="Freeze embeddings",
            provenance="author_explicit",
            evidence_refs=[EvidenceRef(location="paperA Sec 3.1, p.4", evidence_id="ev-a1")],
            weight_regions=[
                WeightRegionAccess(
                    region="embeddings",
                    access="freeze",
                    step="step_1",
                    timing_mandatory=timing_mandatory_a,
                )
            ],
            training_step="step_1",
            resource_estimate=ResourceEstimate(vram_gb=4.0, measurement_status="estimated"),
        ),
        MethodSpec(
            method_id="update_emb",
            item_id="item-b",
            paper_id="paper-b",
            purpose="Update embeddings",
            provenance="author_explicit",
            evidence_refs=[EvidenceRef(location="paperB Sec 2.2, p.2", evidence_id="ev-b1")],
            weight_regions=[
                WeightRegionAccess(
                    region="embeddings",
                    access="update",
                    step="step_1",
                    timing_mandatory=timing_mandatory_b,
                )
            ],
            training_step="step_1",
            resource_estimate=ResourceEstimate(vram_gb=4.0, measurement_status="estimated"),
        ),
    ]
    if extra_vram_c is not None:
        methods.append(
            MethodSpec(
                method_id="aux_reranker",
                item_id="item-c",
                paper_id="paper-c",
                purpose="Auxiliary reranker",
                provenance="author_explicit",
                evidence_refs=[EvidenceRef(location="paperC Sec 4, p.6", evidence_id="ev-c1")],
                weight_regions=[
                    WeightRegionAccess(
                        region="reranker_head",
                        access="update",
                        step="step_2",
                        timing_mandatory=False,
                    )
                ],
                training_step="step_2",
                resource_estimate=ResourceEstimate(
                    vram_gb=extra_vram_c, measurement_status="estimated"
                ),
            )
        )
    return methods


def _hypothesis(*, novelty_label: str = "unverified_hypothesis") -> HypothesisProposal:
    return HypothesisProposal(
        statement="Keep embedding table X frozen and learn a domain-specific residual adapter.",
        prediction="Terminology accuracy rises by >= 2% without regressing dialogue fluency.",
        falsifiable_test="Compare frozen+residual vs frozen-only baseline on the held-out domain glossary set.",
        baseline_control="frozen-only baseline under identical data, seed, and training budget",
        budget_limit=BudgetLimit(max_cost_usd=5.0, max_minutes=30.0, max_runs=2, max_vram_gb=16.0),
        stop_condition="Stop immediately if BLEU drops > 0.5 or budget limit is reached.",
        prior_art_checked=False,
        novelty_label=novelty_label,
    )


def test_mode_a_halt_stays_halted_across_actor_switch_and_events(tmp_path: Path):
    conflict = _conflict()
    dec = explain_and_halt(
        tmp_path,
        "proj-1",
        conflict=conflict,
        actor="agent-alpha",
        rationale="Both papers constrain embeddings at step_1; halting blocked group only.",
        idempotency_key="idem-a-1",
    )

    assert dec["choice"] == "A"
    assert dec["mode"] == "explain_and_halt"
    assert dec["status"] == "halted"
    assert dec["halted_groups"] == ["grp-blocked-01"]
    assert dec["preserved_approved_groups"] == ["grp-approved-eval", "grp-approved-token"]
    assert dec["payload"]["auto_transition_allowed"] is False
    assert dec["payload"]["source_locations"]["requirement_a"][0]["location"] == "paperA Sec 3.1, p.4"
    assert dec["payload"]["source_locations"]["requirement_b"][0]["location"] == "paperB Sec 2.2, p.2"

    # Wait, switch actor, and observe a new paper -> never auto-transitions to B or C.
    for event in ("wait", "agent_switch", "new_paper"):
        check = resume_halted_check(
            tmp_path,
            "proj-1",
            conflict_id=conflict.conflict_id,
            actor="agent-beta",
            event=event,
        )
        assert check["status"] == "halted"
        assert check["active_choice"] == "A"
        assert check["auto_transitioned"] is False
        assert check["halted_groups"] == ["grp-blocked-01"]
        assert check["preserved_approved_groups"] == ["grp-approved-eval", "grp-approved-token"]

    ledger_file = tmp_path / "research_map" / "conflicts" / "proj-1.json"
    assert ledger_file.exists()
    raw = json.loads(ledger_file.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "1.0"
    assert raw["revision"] == 1
    assert len(raw["conflicts"]["cnf-emb-01"]["history"]) == 1


def test_direct_a_to_c_records_pending_df140_and_rejects_missing_controls_or_invention_label(
    tmp_path: Path,
):
    conflict = _conflict(timing_mandatory_a=True)
    explain_and_halt(
        tmp_path,
        "proj-2",
        conflict=conflict,
        actor="user-1",
        rationale="Initial halt before selecting research track.",
        idempotency_key="idem-a-init",
    )

    # Missing baseline / falsifiable test / budget must be rejected.
    with pytest.raises(ValueError, match="baseline_control"):
        HypothesisProposal(
            statement="Try residual adapter.",
            prediction="Better accuracy.",
            falsifiable_test="Run eval.",
            baseline_control="   ",
            budget_limit=BudgetLimit(max_runs=1),
            stop_condition="Stop on regression.",
        )

    with pytest.raises(ValueError, match="BudgetLimit"):
        BudgetLimit()

    with pytest.raises(ValueError, match="forbidden"):
        _hypothesis(novelty_label="invention")

    with pytest.raises(ValueError, match="forbidden"):
        _hypothesis(novelty_label="phát minh")

    dec_c = explore_new_hypothesis(
        tmp_path,
        "proj-2",
        conflict_id=conflict.conflict_id,
        hypothesis=_hypothesis(),
        actor="user-1",
        rationale="Directly explore residual adapter hypothesis instead of timing shift.",
        idempotency_key="idem-c-direct",
    )
    assert dec_c["previous_status"] == "halted"
    assert dec_c["choice"] == "C"
    assert dec_c["mode"] == "explore_new_hypothesis"
    assert dec_c["status"] == "pending_df140"
    assert dec_c["payload"]["handoff_target"] == "DF-140"
    assert dec_c["payload"]["handoff_status"] == "pending_df140"
    assert dec_c["payload"]["is_invention"] is False
    assert dec_c["payload"]["proposal"]["baseline_control"].startswith("frozen-only")
    assert dec_c["payload"]["proposal"]["falsifiable_test"].startswith("Compare")
    assert dec_c["payload"]["proposal"]["stop_condition"].startswith("Stop immediately")
    assert dec_c["preserved_approved_groups"] == ["grp-approved-eval", "grp-approved-token"]

    ledger = load_conflict_ledger(tmp_path, "proj-2")
    history = ledger["conflicts"][conflict.conflict_id]["history"]
    assert [h["choice"] for h in history] == ["A", "C"]
    # Original conflict snapshot preserved verbatim across history.
    assert history[0]["original_conflict"] == history[1]["original_conflict"]


def test_mode_b_succeeds_when_non_mandatory_timing_adjusted_and_full_group_compatible(
    tmp_path: Path,
):
    conflict = _conflict(timing_mandatory_a=False, timing_mandatory_b=False)
    explain_and_halt(
        tmp_path,
        "proj-3",
        conflict=conflict,
        actor="user-1",
        rationale="Record conflict before phase adaptation.",
        idempotency_key="idem-b-init",
    )

    adaptation = AdaptationProposal(
        summary="Phase embeddings: freeze in step_1, update in step_2.",
        rationale="Neither paper requires simultaneous step_1 update.",
        tradeoff="Longer wall-clock training (two stages) vs resolving freeze/update clash.",
        adjustments=[
            MethodTimingAdjustment(
                method_id="update_emb",
                region="embeddings",
                from_step="step_1",
                to_step="step_2",
            )
        ],
    )
    dec_b = adapt_known_method(
        tmp_path,
        "proj-3",
        conflict_id=conflict.conflict_id,
        adaptation=adaptation,
        group_methods=_group_methods(extra_vram_c=4.0),
        constraints=ProjectConstraints(vram_budget_gb=16.0),
        actor="user-1",
        rationale="Accept phased adaptation after checking full 3-method group.",
        idempotency_key="idem-b-ok",
    )
    assert dec_b["choice"] == "B"
    assert dec_b["status"] == "adaptation_accepted"
    assert dec_b["halted_groups"] == []
    assert dec_b["payload"]["compatibility_verdict"] == "compatible_sequential"
    assert dec_b["payload"]["full_group_check"]["methods"] == [
        "aux_reranker",
        "freeze_emb",
        "update_emb",
    ]
    assert dec_b["payload"]["adaptation"]["tradeoff"].startswith("Longer wall-clock")


def test_mode_b_rejects_full_group_resource_excess_and_never_escalates_to_c(
    tmp_path: Path,
):
    conflict = _conflict(timing_mandatory_a=False, timing_mandatory_b=False)
    adaptation = AdaptationProposal(
        summary="Defer update_emb to step_2.",
        rationale="Resolves freeze/update clash.",
        tradeoff="Two-phase schedule.",
        adjustments=[
            MethodTimingAdjustment(
                method_id="update_emb",
                region="embeddings",
                from_step="step_1",
                to_step="step_2",
            )
        ],
    )
    dec_b = adapt_known_method(
        tmp_path,
        "proj-3b",
        conflict_id=conflict.conflict_id,
        conflict=conflict,
        adaptation=adaptation,
        group_methods=_group_methods(extra_vram_c=10.0),
        constraints=ProjectConstraints(vram_budget_gb=12.0),  # 4 + 4 + 10 = 18 > 12
        actor="user-1",
        rationale="Test full-group resource check.",
        idempotency_key="idem-b-vram",
    )
    assert dec_b["status"] == "adaptation_rejected_incompatible"
    assert dec_b["halted_groups"] == ["grp-blocked-01"]
    assert dec_b["payload"]["compatibility_verdict"] == "resource_exceeded"
    assert dec_b["payload"]["auto_escalate_to_c"] is False


def test_mode_b_fails_closed_when_timing_mandatory_and_never_escalates_to_c(
    tmp_path: Path,
):
    conflict = _conflict(timing_mandatory_a=True, timing_mandatory_b=False)
    adaptation = AdaptationProposal(
        summary="Attempt to shift update_emb to step_2.",
        rationale="Try sequential scheduling.",
        tradeoff="Changes original timing requirement.",
        adjustments=[
            MethodTimingAdjustment(
                method_id="update_emb",
                region="embeddings",
                from_step="step_1",
                to_step="step_2",
            )
        ],
    )
    dec_b = adapt_known_method(
        tmp_path,
        "proj-4",
        conflict_id=conflict.conflict_id,
        conflict=conflict,
        adaptation=adaptation,
        group_methods=_group_methods(timing_mandatory_a=True, timing_mandatory_b=False),
        actor="user-1",
        rationale="Test mandatory timing guard.",
        idempotency_key="idem-b-mand",
    )
    assert dec_b["choice"] == "B"
    assert dec_b["status"] == "adaptation_rejected_mandatory_constraint"
    assert dec_b["halted_groups"] == ["grp-blocked-01"]
    assert dec_b["payload"]["auto_escalate_to_c"] is False
    assert dec_b["payload"]["mandatory_violations"]

    # Conflict stays blocked; ledger never created a C entry.
    ledger = load_conflict_ledger(tmp_path, "proj-4")
    assert ledger["conflicts"][conflict.conflict_id]["active_choice"] == "B"
    assert ledger["conflicts"][conflict.conflict_id]["status"] == "adaptation_rejected_mandatory_constraint"
    assert ledger["conflicts"][conflict.conflict_id]["proposal_ref"] is None


def test_mode_c_budget_exhaustion_stops_cleanly(tmp_path: Path):
    conflict = _conflict()
    explore_new_hypothesis(
        tmp_path,
        "proj-5",
        conflict_id=conflict.conflict_id,
        conflict=conflict,
        hypothesis=_hypothesis(),
        actor="user-1",
        rationale="Start bounded DF-140 hypothesis.",
        idempotency_key="idem-c-budget-init",
    )

    u1 = record_hypothesis_usage(
        tmp_path,
        "proj-5",
        conflict_id=conflict.conflict_id,
        actor="runner-1",
        idempotency_key="idem-c-run-1",
        cost_usd=2.0,
        minutes=10.0,
        runs=1,
        peak_vram_gb=12.0,
        outcome_note="Pilot run within budget.",
    )
    assert u1["outcome"] == "within_budget"

    u2 = record_hypothesis_usage(
        tmp_path,
        "proj-5",
        conflict_id=conflict.conflict_id,
        actor="runner-1",
        idempotency_key="idem-c-run-2",
        cost_usd=3.5,
        minutes=12.0,
        runs=1,
        peak_vram_gb=14.0,
        outcome_note="Second run crossed cost and run cap.",
    )
    assert u2["outcome"] == "budget_exhausted"
    assert "cost_usd" in u2["stop_reason"]
    assert "runs" in u2["stop_reason"]

    ledger = load_conflict_ledger(tmp_path, "proj-5")
    assert ledger["conflicts"][conflict.conflict_id]["status"] == "budget_exhausted"

    # Further spend fails closed.
    with pytest.raises(ValueError, match="already exhausted"):
        record_hypothesis_usage(
            tmp_path,
            "proj-5",
            conflict_id=conflict.conflict_id,
            actor="runner-1",
            idempotency_key="idem-c-run-3",
            cost_usd=0.5,
            runs=1,
        )


def test_continue_intent_convention():
    flex_conflict = _conflict(timing_mandatory_a=False, timing_mandatory_b=False)
    valid_adapt = AdaptationProposal(
        summary="Phase update_emb to step_2.",
        rationale="Non-mandatory timing allows sequencing.",
        tradeoff="Longer wall-clock time.",
        adjustments=[
            MethodTimingAdjustment(
                method_id="update_emb",
                region="embeddings",
                from_step="step_1",
                to_step="step_2",
            )
        ],
    )

    # 1. Prefers B when it preserves mandatory constraints and passes DF-153.
    res_b = resolve_continue_intent(
        flex_conflict,
        candidate_adaptation=valid_adapt,
        group_methods=_group_methods(),
    )
    assert res_b["action"] == "propose_b"
    assert res_b["recommended_choice"] == "B"
    assert res_b["needs_user_confirmation"] is False
    assert res_b["escalated_permissions"] is False
    assert res_b["increased_budget"] is False

    # 2. Only C remains and intent unclear -> asks once instead of opening C.
    mand_conflict = _conflict(timing_mandatory_a=True, timing_mandatory_b=True)
    res_ask = resolve_continue_intent(
        mand_conflict,
        candidate_adaptation=valid_adapt,
        group_methods=_group_methods(timing_mandatory_a=True, timing_mandatory_b=True),
    )
    assert res_ask["action"] == "ask_user"
    assert res_ask["recommended_choice"] == "C"
    assert res_ask["needs_user_confirmation"] is True
    assert res_ask["auto_authorized_c"] is False

    # 3. Failed B never auto-authorizes C.
    res_after_b = resolve_continue_intent(
        flex_conflict,
        candidate_adaptation=valid_adapt,
        group_methods=_group_methods(),
        previous_b_failed=True,
    )
    assert res_after_b["action"] == "ask_user"
    assert res_after_b["auto_authorized_c"] is False
    assert res_after_b["reason"] == "failed_b_does_not_authorize_c"

    # 4. Never escalates permissions or increases budget.
    res_perm = resolve_continue_intent(
        flex_conflict,
        candidate_adaptation=valid_adapt,
        requested_permission_escalation=True,
    )
    assert res_perm["action"] == "denied"
    assert res_perm["escalated_permissions"] is False

    res_bud = resolve_continue_intent(
        flex_conflict,
        candidate_adaptation=valid_adapt,
        requested_budget_increase=True,
    )
    assert res_bud["action"] == "denied"
    assert res_bud["increased_budget"] is False

    # 5. Explicit C confirmation succeeds without escalating budget or permissions.
    res_c = resolve_continue_intent(
        mand_conflict,
        user_explicitly_selected_c=True,
    )
    assert res_c["action"] == "proceed_c"
    assert res_c["recommended_choice"] == "C"
    assert res_c["needs_user_confirmation"] is False


def test_idempotent_replay_and_optimistic_concurrency_and_branch_outcomes(tmp_path: Path):
    conflict = _conflict()
    first = resolve_conflict(
        tmp_path,
        "proj-7",
        conflict_id=conflict.conflict_id,
        conflict=conflict,
        choice="A",
        actor="agent-1",
        rationale="Initial halt.",
        idempotency_key="idem-replay-1",
        expected_revision=0,
    )
    # Exact replay with stale expected_revision still returns exact prior record without duplicating.
    replay = resolve_conflict(
        tmp_path,
        "proj-7",
        conflict_id=conflict.conflict_id,
        choice="A",
        actor="agent-1",
        rationale="Initial halt.",
        idempotency_key="idem-replay-1",
        expected_revision=0,
    )
    assert replay == first

    ledger = load_conflict_ledger(tmp_path, "proj-7")
    assert ledger["revision"] == 1
    assert len(ledger["conflicts"][conflict.conflict_id]["history"]) == 1

    # Reusing idempotency key for a different choice fails loudly.
    with pytest.raises(ValueError, match="already used"):
        resolve_conflict(
            tmp_path,
            "proj-7",
            conflict_id=conflict.conflict_id,
            choice="C",
            actor="agent-1",
            rationale="Mismatched reuse.",
            idempotency_key="idem-replay-1",
            hypothesis=_hypothesis(),
        )

    # Stale expected_revision for a new request raises RevisionConflictError.
    with pytest.raises(RevisionConflictError):
        explore_new_hypothesis(
            tmp_path,
            "proj-7",
            conflict_id=conflict.conflict_id,
            hypothesis=_hypothesis(),
            actor="agent-2",
            rationale="Stale write.",
            idempotency_key="idem-stale-2",
            expected_revision=0,
        )

    # Appending branch outcomes preserves full history and original conflict.
    outcome = record_branch_outcome(
        tmp_path,
        "proj-7",
        conflict_id=conflict.conflict_id,
        branch_id="branch-note-1",
        outcome="awaiting_user_decision",
        actor="agent-2",
        rationale="User notified of conflict details.",
        idempotency_key="idem-outcome-1",
        expected_revision=1,
    )
    assert outcome["outcome"] == "awaiting_user_decision"

    ledger_after = load_conflict_ledger(tmp_path, "proj-7")
    assert ledger_after["revision"] == 2
    assert len(ledger_after["conflicts"][conflict.conflict_id]["history"]) == 1
    assert len(ledger_after["conflicts"][conflict.conflict_id]["branches"]) == 2
    assert (
        ledger_after["conflicts"][conflict.conflict_id]["history"][0]["original_conflict"]
        == conflict.original_snapshot
    )
