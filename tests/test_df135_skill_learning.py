from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.research_map.skill_learning import (
    AUTOMATION_RANK,
    SKILL_LEARNING_REL_DIR,
    AutomationKind,
    CapabilityTier,
    ConsentRequiredError,
    DraftLifecycleState,
    EvaluationLeakageError,
    InvalidLifecycleTransitionError,
    PromotionDeniedError,
    SecretDetectedError,
    SkillDraft,
    SkillLearningError,
    SkillLearningStore,
    TaskEvalOutcome,
    WorkflowStep,
    WorkflowTrace,
    choose_automation_kind,
    evaluate_skill_candidate,
    merge_duplicate_drafts,
    mine_skill_drafts,
    sanitize_draft_for_shared_library,
    verify_shared_skill_access,
)
from dataforge_workbench.research_map.skill_retrieval import (
    LibraryGrant,
    SkillIndex,
)
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state import create_project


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


def _positive_eval_outcomes() -> list[TaskEvalOutcome]:
    return [
        TaskEvalOutcome("eval-1", CapabilityTier.BASIC, "baseline", False, 0.50, cost_tokens=1000, latency_ms=500.0),
        TaskEvalOutcome("eval-1", CapabilityTier.BASIC, "with_candidate", True, 0.90, cost_tokens=700, latency_ms=350.0),
        TaskEvalOutcome("eval-2", CapabilityTier.STRONG, "baseline", True, 0.80, cost_tokens=1200, latency_ms=600.0),
        TaskEvalOutcome("eval-2", CapabilityTier.STRONG, "with_candidate", True, 0.95, cost_tokens=900, latency_ms=450.0),
    ]


def _make_trace(
    trace_id: str,
    project_id: str,
    workflow_key: str = "export_dataset",
    *,
    consented: bool = True,
    steps: tuple[WorkflowStep, ...] | None = None,
    summary: str = "Export cleaned dataset",
    tags: tuple[str, ...] = ("export", "dataset"),
    notes: str = "",
) -> WorkflowTrace:
    default_steps = (
        WorkflowStep(action="Validate schema", parameters={"format": "jsonl"}, tool_name="validator"),
        WorkflowStep(action="Write shard", parameters={"format": "jsonl"}, tool_name="writer"),
    )
    return WorkflowTrace(
        trace_id=trace_id,
        project_id=project_id,
        workflow_key=workflow_key,
        steps=steps or default_steps,
        recording_consented=consented,
        summary=summary,
        tags=tags,
        notes=notes,
    )


def test_consent_and_project_gating_rejects_batch_atomically(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-a", "Project Alpha")
    store = SkillLearningStore(ws, project_id=pid)

    traces = [
        _make_trace("t-1", pid, consented=True),
        _make_trace("t-2", pid, consented=False),
    ]
    with pytest.raises(ConsentRequiredError):
        store.ingest_and_mine(traces)
    assert not store.ledger_path.exists()

    wrong_project_traces = [
        _make_trace("t-1", pid, consented=True),
        _make_trace("t-2", "other-project-id", consented=True),
    ]
    with pytest.raises(ConsentRequiredError):
        store.ingest_and_mine(wrong_project_traces)
    assert not store.ledger_path.exists()

    # Single trace below min_occurrences=2 produces no draft.
    assert store.ingest_and_mine([_make_trace("t-1", pid, consented=True)], min_occurrences=2) == ()


def test_secret_rejection_and_stripping_before_persistence(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-sec", "Secret Project")
    store = SkillLearningStore(ws, project_id=pid)
    fake_token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0"
    fake_sk = "sk-proj-" + "synthetic1234567890abcdef"

    secret_traces = [
        _make_trace("t-sec-1", pid, notes=f"use token {fake_token}"),
        _make_trace(
            "t-sec-2",
            pid,
            steps=(
                WorkflowStep(
                    action="Authenticate",
                    parameters={"api_key": fake_sk},
                    tool_name="client",
                ),
            ),
        ),
    ]
    with pytest.raises(SecretDetectedError):
        store.ingest_and_mine(secret_traces, on_secret="reject")
    assert not store.ledger_path.exists()

    drafts = store.ingest_and_mine(secret_traces, on_secret="strip")
    assert len(drafts) == 1
    assert drafts[0].secrets_stripped is True
    assert drafts[0].auto_execute is False
    persisted_text = store.ledger_path.read_text(encoding="utf-8")
    assert fake_token not in persisted_text
    assert fake_sk not in persisted_text


def test_choose_automation_kind_simplest_first() -> None:
    assert (
        AUTOMATION_RANK[AutomationKind.CONFIG]
        < AUTOMATION_RANK[AutomationKind.DETERMINISTIC_CODE]
        < AUTOMATION_RANK[AutomationKind.WORKFLOW]
        < AUTOMATION_RANK[AutomationKind.SKILL]
    )

    pid = "proj-auto"
    config_traces = [
        _make_trace(
            "c1",
            pid,
            steps=(WorkflowStep("Set learning rate", parameters={"lr": "1e-4"}),),
        ),
        _make_trace(
            "c2",
            pid,
            steps=(WorkflowStep("Set learning rate", parameters={"lr": "1e-4"}),),
        ),
    ]
    assert choose_automation_kind(config_traces) is AutomationKind.CONFIG

    code_traces = [
        _make_trace(
            "d1",
            pid,
            steps=(
                WorkflowStep("Read CSV", parameters={"path": "a.csv"}),
                WorkflowStep("Compute digest", parameters={"algo": "sha256"}),
            ),
        ),
        _make_trace(
            "d2",
            pid,
            steps=(
                WorkflowStep("Read CSV", parameters={"path": "b.csv"}),
                WorkflowStep("Compute digest", parameters={"algo": "sha256"}),
            ),
        ),
    ]
    assert choose_automation_kind(code_traces) is AutomationKind.DETERMINISTIC_CODE

    workflow_traces = [
        _make_trace(
            "w1",
            pid,
            steps=(
                WorkflowStep("Inspect file", branch="json"),
                WorkflowStep("Run json validator", tool_name="json_val"),
            ),
        ),
        _make_trace(
            "w2",
            pid,
            steps=(
                WorkflowStep("Inspect file", branch="csv"),
                WorkflowStep("Run csv validator", tool_name="csv_val"),
            ),
        ),
    ]
    assert choose_automation_kind(workflow_traces) is AutomationKind.WORKFLOW

    skill_traces = [
        _make_trace(
            "s1",
            pid,
            steps=(
                WorkflowStep("Read reviewer feedback", requires_judgment=True),
                WorkflowStep("Draft response"),
            ),
        ),
    ]
    assert choose_automation_kind(skill_traces) is AutomationKind.SKILL

    high_variance_traces = [
        _make_trace("v1", pid, steps=(WorkflowStep("Alpha"), WorkflowStep("Beta"))),
        _make_trace("v2", pid, steps=(WorkflowStep("Gamma"), WorkflowStep("Delta"))),
        _make_trace("v3", pid, steps=(WorkflowStep("Epsilon"), WorkflowStep("Zeta"))),
    ]
    assert choose_automation_kind(high_variance_traces) is AutomationKind.SKILL


def test_auto_execute_is_structurally_forbidden() -> None:
    with pytest.raises(InvalidLifecycleTransitionError):
        SkillDraft(
            draft_id="d-bad",
            skill_id="s-bad",
            project_id="proj-a",
            version=1,
            name="Bad Draft",
            summary="Should fail",
            body="print('no')",
            automation_kind=AutomationKind.DETERMINISTIC_CODE,
            workflow_key="bad",
            signature="sig",
            auto_execute=True,
        )


def test_merge_duplicate_drafts_preserves_provenance_and_rejects_cross_project() -> None:
    base_kwargs = {
        "project_id": "proj-merge",
        "version": 1,
        "summary": "Validate JSONL dataset shards and verify checksums",
        "body": "# Validate\n- check schema\n- verify sha256",
        "workflow_key": "validate_shards",
        "tags": ("validation", "jsonl"),
        "triggers": ("validate shards",),
        "step_actions": ("check schema", "verify sha256"),
    }
    d1 = SkillDraft(
        draft_id="draft-1",
        skill_id="skill-val-1",
        name="Validate Shards",
        automation_kind=AutomationKind.CONFIG,
        signature="sig-1",
        source_trace_ids=("t-1", "t-2"),
        **base_kwargs,
    )
    d2 = SkillDraft(
        draft_id="draft-2",
        skill_id="skill-val-2",
        name="Validate Shards Workflow",
        automation_kind=AutomationKind.WORKFLOW,
        signature="sig-2",
        source_trace_ids=("t-2", "t-3"),
        **base_kwargs,
    )
    d3 = SkillDraft(
        draft_id="draft-3",
        skill_id="skill-unrelated",
        project_id="proj-merge",
        version=1,
        name="Plot Loss Curves",
        summary="Generate matplotlib chart for training metrics",
        body="# Plot\n- render png",
        automation_kind=AutomationKind.DETERMINISTIC_CODE,
        workflow_key="plot_loss",
        signature="sig-3",
        tags=("plots",),
        triggers=("plot loss",),
        step_actions=("render png",),
        source_trace_ids=("t-9",),
    )
    merged = merge_duplicate_drafts([d1, d2, d3], similarity_threshold=0.65)
    assert len(merged) == 2
    val_merged = next(d for d in merged if "t-1" in d.source_trace_ids)
    assert val_merged.source_trace_ids == ("t-1", "t-2", "t-3")
    assert set(val_merged.merged_from_draft_ids) == {"draft-1", "draft-2"}
    assert val_merged.automation_kind is AutomationKind.WORKFLOW
    assert val_merged.prior_version_id is not None

    other_proj = SkillDraft(
        draft_id="draft-x",
        skill_id="skill-x",
        project_id="proj-other",
        version=1,
        name="X",
        summary="X",
        body="X",
        automation_kind=AutomationKind.CONFIG,
        workflow_key="x",
        signature="sig-x",
    )
    with pytest.raises(SkillLearningError):
        merge_duplicate_drafts([d1, other_proj])


def test_held_out_evaluation_leakage_tiers_and_regression() -> None:
    draft = mine_skill_drafts(
        [_make_trace("trace-train-1", "proj-e"), _make_trace("trace-train-2", "proj-e")],
        project_id="proj-e",
    )[0]

    # Leakage with source trace ID fails closed.
    leaked = [
        TaskEvalOutcome("trace-train-1", CapabilityTier.BASIC, "baseline", False, 0.5),
        TaskEvalOutcome("trace-train-1", CapabilityTier.BASIC, "with_candidate", True, 1.0),
    ]
    with pytest.raises(EvaluationLeakageError):
        evaluate_skill_candidate(draft, leaked)

    # Leakage with explicit training_task_ids fails closed.
    with pytest.raises(EvaluationLeakageError):
        evaluate_skill_candidate(
            draft,
            _positive_eval_outcomes(),
            training_task_ids=("eval-2",),
        )

    # Missing strong tier -> insufficient_evidence.
    one_tier = _positive_eval_outcomes()[:2]
    res_missing = evaluate_skill_candidate(draft, one_tier)
    assert res_missing.recommendation == "insufficient_evidence"
    assert res_missing.missing_tiers == (CapabilityTier.STRONG,)

    # Missing baseline pairing -> insufficient_evidence.
    no_baseline = [o for o in _positive_eval_outcomes() if o.variant == "with_candidate"]
    res_no_base = evaluate_skill_candidate(draft, no_baseline)
    assert res_no_base.recommendation == "insufficient_evidence"

    # Regression on basic tier exceeds max_accuracy_regression=0.0 -> reject.
    regressed = [
        TaskEvalOutcome("ev-1", CapabilityTier.BASIC, "baseline", True, 0.90, cost_tokens=1000),
        TaskEvalOutcome("ev-1", CapabilityTier.BASIC, "with_candidate", True, 0.85, cost_tokens=500),
        TaskEvalOutcome("ev-2", CapabilityTier.STRONG, "baseline", True, 0.80, cost_tokens=1000),
        TaskEvalOutcome("ev-2", CapabilityTier.STRONG, "with_candidate", True, 0.95, cost_tokens=500),
    ]
    res_reg = evaluate_skill_candidate(draft, regressed, max_accuracy_regression=0.0)
    assert res_reg.recommendation == "reject"
    assert res_reg.tier_summaries[CapabilityTier.BASIC].regression_exceeded is True

    # Zero net gain -> reject.
    flat = [
        TaskEvalOutcome("ev-1", CapabilityTier.BASIC, "baseline", True, 0.80, cost_tokens=500),
        TaskEvalOutcome("ev-1", CapabilityTier.BASIC, "with_candidate", True, 0.80, cost_tokens=500),
        TaskEvalOutcome("ev-2", CapabilityTier.STRONG, "baseline", True, 0.90, cost_tokens=500),
        TaskEvalOutcome("ev-2", CapabilityTier.STRONG, "with_candidate", True, 0.90, cost_tokens=500),
    ]
    assert evaluate_skill_candidate(draft, flat).recommendation == "reject"

    # Equal accuracy with cost savings -> activate.
    cheaper = [
        TaskEvalOutcome("ev-1", CapabilityTier.BASIC, "baseline", True, 0.80, cost_tokens=1000),
        TaskEvalOutcome("ev-1", CapabilityTier.BASIC, "with_candidate", True, 0.80, cost_tokens=600),
        TaskEvalOutcome("ev-2", CapabilityTier.STRONG, "baseline", True, 0.90, cost_tokens=1000),
        TaskEvalOutcome("ev-2", CapabilityTier.STRONG, "with_candidate", True, 0.90, cost_tokens=700),
    ]
    assert evaluate_skill_candidate(draft, cheaper).recommendation == "activate"


def test_lifecycle_promotion_sanitization_and_access_isolation(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-a", "Alpha")
    ws_b, pid_b = _make_project(tmp_path, "proj-b", "Beta")
    store = SkillLearningStore(ws_a, project_id=pid_a)

    fake_token = "hf_" + "syntheticTokenValue123456"
    synthetic_posix = "/Users/" + "example_user/secret_ws/data.jsonl"
    synthetic_linux = "/home/" + "example_dev/notes.md"
    synthetic_win = "C:\\Users\\" + "example_user\\weights.bin"
    traces = [
        _make_trace(
            "trace-priv-1",
            pid_a,
            workflow_key="clean_export",
            summary=f"Export for {pid_a} from {synthetic_posix}",
            tags=(pid_a, "export"),
            steps=(
                WorkflowStep(
                    action=f"Read {synthetic_linux} and {synthetic_win} for {pid_a} trace-priv-1",
                    parameters={"note": fake_token},
                ),
            ),
        ),
        _make_trace("trace-priv-2", pid_a, workflow_key="clean_export"),
    ]
    draft = store.ingest_and_mine(traces, on_secret="strip")[0]

    # Cannot skip directly to ACTIVE_PROJECT.
    with pytest.raises(InvalidLifecycleTransitionError):
        store.activate_draft(draft.draft_id)

    # Evaluate with reject first -> cannot activate.
    rejected_draft, ev = store.evaluate_draft(draft.draft_id, _positive_eval_outcomes()[:2])
    assert ev.recommendation == "insufficient_evidence"
    with pytest.raises(InvalidLifecycleTransitionError):
        store.activate_draft(rejected_draft.draft_id)

    # Mine a fresh v2 draft with positive eval and activate into SkillIndex.
    draft_v2 = store.ingest_and_mine(traces, on_secret="strip")[0]
    assert draft_v2.version == 2
    with SkillIndex(workspace=ws_a, expected_project_id=pid_a) as index:
        store.evaluate_draft(draft_v2.draft_id, _positive_eval_outcomes())
        active = store.activate_draft(draft_v2.draft_id, skill_index=index)
        assert active.state is DraftLifecycleState.ACTIVE_PROJECT
        assert active.is_active is True

        # Auto-promotion or unconfirmed human promotion is hard-denied.
        with pytest.raises(PromotionDeniedError):
            store.promote_draft_to_shared(
                active.draft_id,
                library_id="shared-team",
                actor_kind="agent",
                user_confirmed=True,
                skill_index=index,
            )
        with pytest.raises(PromotionDeniedError):
            store.promote_draft_to_shared(
                active.draft_id,
                library_id="shared-team",
                actor_kind="human",
                user_confirmed=False,
                skill_index=index,
            )

        # Confirmed human promotion sanitizes private paths, project_id, trace IDs, and secrets.
        promoted, shared_record = store.promote_draft_to_shared(
            active.draft_id,
            library_id="shared-team",
            actor_kind="human",
            user_confirmed=True,
            skill_index=index,
        )
        assert promoted.state is DraftLifecycleState.PROMOTED_SHARED
        assert shared_record.scope == "shared_library"
        assert shared_record.owner_project_id is None
        assert shared_record.library_id == "shared-team"
        blob = f"{shared_record.skill_id}\n{shared_record.name}\n{shared_record.summary}\n{shared_record.body}\n{' '.join(shared_record.tags)}"
        for forbidden in (pid_a, synthetic_posix, synthetic_linux, synthetic_win, fake_token, "trace-priv-1"):
            assert forbidden not in blob

        # Bound index rejects cross-project lookup via ProjectGateError.
        with pytest.raises(ProjectGateError):
            verify_shared_skill_access(index, shared_record.skill_id, project_id=pid_b, grants=())

        # Standalone sanitizer sanity check.
        sanitized = sanitize_draft_for_shared_library(active, library_id="shared-check")
        assert pid_a not in sanitized.body

    # Shared index enforces LibraryGrant for cross-project access.
    shared_db = tmp_path / "shared_skills.sqlite3"
    with SkillIndex(db_path=shared_db) as shared_index:
        shared_index.upsert_skill(shared_record)
        assert not verify_shared_skill_access(
            shared_index, shared_record.skill_id, project_id=pid_b, grants=(), workspace=ws_b
        )
        grant = LibraryGrant(library_id="shared-team", project_id=pid_b, permission_version=1, revoked=False)
        assert verify_shared_skill_access(
            shared_index, shared_record.skill_id, project_id=pid_b, grants=(grant,), workspace=ws_b
        )

    # Wrong workspace project check.
    with pytest.raises(ProjectGateError):
        SkillLearningStore(ws_b, project_id=pid_a)


def test_versioned_revocation_rollback_history_and_symlink_guard(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-rb", "Rollback Project")
    store = SkillLearningStore(ws, project_id=pid)
    assert store.ledger_path == ws.resolve(strict=True) / SKILL_LEARNING_REL_DIR / f"{pid}.json"

    with SkillIndex(workspace=ws, expected_project_id=pid) as index:
        # Activate v1.
        t_v1 = [
            _make_trace("rv1-1", pid, workflow_key="build_index", summary="V1 summary"),
            _make_trace("rv1-2", pid, workflow_key="build_index", summary="V1 summary"),
        ]
        d1 = store.ingest_and_mine(t_v1)[0]
        store.evaluate_draft(d1.draft_id, _positive_eval_outcomes())
        active_v1 = store.activate_draft(d1.draft_id, skill_index=index)
        assert index.fetch_skill(active_v1.skill_id, project_id=pid).version == "1.0.0"

        # Activate v2 (supersedes v1).
        t_v2 = [
            _make_trace("rv2-1", pid, workflow_key="build_index", summary="V2 summary"),
            _make_trace("rv2-2", pid, workflow_key="build_index", summary="V2 summary"),
        ]
        d2 = store.ingest_and_mine(t_v2)[0]
        store.evaluate_draft(d2.draft_id, _positive_eval_outcomes())
        active_v2 = store.activate_draft(d2.draft_id, skill_index=index)
        assert index.fetch_skill(active_v2.skill_id, project_id=pid).version == "2.0.0"
        assert store.get_draft(active_v1.draft_id).superseded_by == active_v2.draft_id

        # Roll back v2 -> restores v1 atomically in ledger and SkillIndex.
        rolled_back, restored = store.rollback_skill(active_v2.skill_id, reason="regression in prod", skill_index=index)
        assert rolled_back.state is DraftLifecycleState.ROLLED_BACK
        assert restored is not None and restored.draft_id == active_v1.draft_id
        assert restored.superseded_by is None
        assert index.fetch_skill(active_v1.skill_id, project_id=pid).version == "1.0.0"

        # Revoke v1 immediately removes it from SkillIndex.
        revoked_v1 = store.revoke_skill_version(active_v1.skill_id, version=1, reason="stale", skill_index=index)
        assert revoked_v1.state is DraftLifecycleState.REVOKED
        assert not verify_shared_skill_access(index, active_v1.skill_id, project_id=pid)

        # Activate v3, revoke old (already revoked) has no effect; rolling back v3 revokes fail-closed.
        t_v3 = [
            _make_trace("rv3-1", pid, workflow_key="build_index", summary="V3 summary"),
            _make_trace("rv3-2", pid, workflow_key="build_index", summary="V3 summary"),
        ]
        d3 = store.ingest_and_mine(t_v3)[0]
        store.evaluate_draft(d3.draft_id, _positive_eval_outcomes())
        active_v3 = store.activate_draft(d3.draft_id, skill_index=index)
        assert active_v3.version == 3
        rb_v3, restored_v3 = store.rollback_skill(active_v3.skill_id, reason="no valid prior", skill_index=index)
        assert rb_v3.state is DraftLifecycleState.ROLLED_BACK
        assert restored_v3 is None
        assert not verify_shared_skill_access(index, active_v3.skill_id, project_id=pid)

    # Append-only history contains all lifecycle events in order.
    history = store.get_history()
    event_types = [e.event_type for e in history]
    assert event_types.count("draft_created") == 3
    assert event_types.count("draft_evaluated") == 3
    assert event_types.count("draft_activated") == 3
    assert event_types.count("skill_rolled_back") == 2
    assert event_types.count("draft_revoked") == 1
    persisted = json.loads(store.ledger_path.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == 1
    assert persisted["project_id"] == pid

    # Symlinked ledger file is rejected fail-closed.
    ws_sym, pid_sym = _make_project(tmp_path, "proj-sym", "Symlink Project")
    target = tmp_path / "external.json"
    target.write_text("{}", encoding="utf-8")
    ledger_dir = ws_sym.resolve(strict=True) / SKILL_LEARNING_REL_DIR
    ledger_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(target, ledger_dir / f"{pid_sym}.json")
    with pytest.raises(SkillLearningError):
        SkillLearningStore(ws_sym, project_id=pid_sym)
