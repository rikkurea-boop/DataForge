"""Tests for DF-157 long-term project-scoped research memory and reconsideration matcher."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataforge_workbench.behavior.store import BehaviorStore
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.memory.project import project_memory
from dataforge_workbench.memory.research_memory import (
    RESEARCH_MEMORY_SCHEMA_VERSION,
    ChangeEvent,
    ChangeEventType,
    ErrorClass,
    ExperimentConditions,
    ExperimentOutcome,
    ExperimentRecord,
    ExperimentSource,
    ProposalDecision,
    ReconsiderationProposal,
    get_experiment,
    list_experiments,
    list_reconsideration_proposals,
    propose_reconsiderations,
    query_research_memory,
    record_experiment,
    research_memory_path,
)
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state.project_identity import create_project


def _make_project(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    return create_project(
        root,
        initializer=lambda p: init_workspace(p, persist_identity=False),
    ).project_id


def test_technical_error_and_insufficient_evidence_never_falsify(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    pid = _make_project(proj)

    with pytest.raises(ValueError, match="hypothesis_falsified"):
        ExperimentRecord(
            record_id="exp-oom-bad",
            project_id=pid,
            source=ExperimentSource.STUDIO,
            hypothesis="Long-context LoRA improves recall",
            outcome=ExperimentOutcome.TECHNICAL_ERROR,
            error_class=ErrorClass.OOM,
            hypothesis_falsified=True,
        )

    with pytest.raises(ValueError, match="hypothesis_falsified"):
        ExperimentRecord(
            record_id="exp-insuff-bad",
            project_id=pid,
            source=ExperimentSource.EVAL_LAB,
            hypothesis="Small seed test",
            outcome=ExperimentOutcome.INSUFFICIENT_EVIDENCE,
            hypothesis_falsified=True,
        )

    with pytest.raises(ValueError, match="non-NONE error_class"):
        ExperimentRecord(
            record_id="exp-tech-no-err",
            project_id=pid,
            source=ExperimentSource.MANUAL,
            hypothesis="Needs explicit error class",
            outcome=ExperimentOutcome.TECHNICAL_ERROR,
            error_class=ErrorClass.NONE,
        )

    with pytest.raises(ValueError, match="error_class=NONE"):
        ExperimentRecord(
            record_id="exp-worse-oom",
            project_id=pid,
            source=ExperimentSource.PAPER2EXEC,
            hypothesis="Completed worse run cannot carry OOM class",
            outcome=ExperimentOutcome.WORSE,
            error_class=ErrorClass.OOM,
            hypothesis_falsified=True,
        )


def test_proposal_never_auto_executes() -> None:
    with pytest.raises(ValueError, match="auto_execute"):
        ReconsiderationProposal(
            proposal_id="prop-bad-1",
            project_id="proj-1",
            record_id="exp-1",
            event_id="evt-1",
            event_type=ChangeEventType.NEW_PAPER,
            decision=ProposalDecision.PROPOSED,
            previous_outcome=ExperimentOutcome.TECHNICAL_ERROR,
            previous_error_class=ErrorClass.OOM,
            changed_conditions=("vram reduced",),
            rationale="unsafe auto retry",
            created_at="2026-06-01T00:00:00Z",
            auto_execute=True,
        )

    with pytest.raises(ValueError, match="user approval"):
        ReconsiderationProposal(
            proposal_id="prop-bad-2",
            project_id="proj-1",
            record_id="exp-1",
            event_id="evt-1",
            event_type=ChangeEventType.NEW_PAPER,
            decision=ProposalDecision.PROPOSED,
            previous_outcome=ExperimentOutcome.TECHNICAL_ERROR,
            previous_error_class=ErrorClass.OOM,
            changed_conditions=("vram reduced",),
            rationale="missing approval gate",
            created_at="2026-06-01T00:00:00Z",
            requires_user_approval=False,
        )


def test_all_experiment_sources_and_immutable_followup(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    pid = _make_project(proj)

    for idx, src in enumerate(ExperimentSource):
        rec = ExperimentRecord(
            record_id=f"exp-src-{idx}",
            project_id=pid,
            source=src,
            hypothesis=f"Hypothesis from {src.value}",
            outcome=ExperimentOutcome.NO_IMPROVEMENT,
            method_tags=("baseline", src.value),
            conditions=ExperimentConditions(
                hardware_label="gpu_t4",
                vram_mb=16000,
                dataset_version="ds-v1",
                base_model_id="model-small",
                config_digest="cfg-1",
            ),
            metrics={"f1": 0.70 + idx * 0.01},
            recorded_at=f"2025-0{idx + 1}-15T00:00:00Z",
            agent_id="agent-a",
        )
        record_experiment(proj, pid, rec)

    # Immutable ledger rejects overwriting an existing record_id.
    with pytest.raises(ValueError, match="immutable append-only"):
        record_experiment(
            proj,
            pid,
            ExperimentRecord(
                record_id="exp-src-0",
                project_id=pid,
                source=ExperimentSource.PAPER2EXEC,
                hypothesis="Attempt overwrite",
                outcome=ExperimentOutcome.BETTER,
            ),
        )

    # Follow-up must link to an existing record in the same project.
    with pytest.raises(ValueError, match="not found"):
        record_experiment(
            proj,
            pid,
            ExperimentRecord(
                record_id="exp-orphan-followup",
                project_id=pid,
                source=ExperimentSource.STUDIO,
                hypothesis="Orphan follow-up",
                outcome=ExperimentOutcome.BETTER,
                followup_of="exp-does-not-exist",
            ),
        )

    followup = record_experiment(
        proj,
        pid,
        ExperimentRecord(
            record_id="exp-followup-1",
            project_id=pid,
            source=ExperimentSource.STUDIO,
            hypothesis="Re-run with upgraded GPU and dataset",
            outcome=ExperimentOutcome.BETTER,
            method_tags=("baseline", "paper2exec"),
            conditions=ExperimentConditions(
                hardware_label="gpu_a100",
                vram_mb=40000,
                dataset_version="ds-v2",
                base_model_id="model-small",
                config_digest="cfg-1",
            ),
            metrics={"f1": 0.84},
            recorded_at="2026-03-01T00:00:00Z",
            agent_id="agent-b",
            followup_of="exp-src-0",
        ),
    )
    assert followup.followup_of == "exp-src-0"
    assert any("hardware_label" in note for note in followup.comparability_limits)
    assert any("vram_mb" in note for note in followup.comparability_limits)
    assert any("dataset_version" in note for note in followup.comparability_limits)

    original = get_experiment(proj, pid, "exp-src-0")
    assert original is not None
    assert original.outcome == ExperimentOutcome.NO_IMPROVEMENT
    assert original.conditions.vram_mb == 16000
    assert len(list_experiments(proj, pid)) == len(ExperimentSource) + 1


def test_df157_multi_year_reconsideration_dedup_and_isolation(tmp_path: Path) -> None:
    proj_a = tmp_path / "project_a"
    proj_b = tmp_path / "project_b"
    pid_a = _make_project(proj_a)
    pid_b = _make_project(proj_b)

    # 2024: agent-a hits OOM on 32k context LoRA experiment (hypothesis NOT falsified).
    oom_rec = record_experiment(
        proj_a,
        pid_a,
        ExperimentRecord(
            record_id="exp-2024-oom",
            project_id=pid_a,
            source=ExperimentSource.PAPER2EXEC,
            hypothesis="32k long-context attention improves multi-hop QA",
            outcome=ExperimentOutcome.TECHNICAL_ERROR,
            error_class=ErrorClass.OOM,
            hypothesis_falsified=False,
            method_tags=("long-context", "attention", "lora"),
            conditions=ExperimentConditions(
                hardware_label="rtx_4090",
                vram_mb=24000,
                peak_vram_required_mb=32000,
                dataset_version="qa-v1",
                base_model_id="qwen-7b",
                extra={"api_key": "sentinel-secret-do-not-leak", "raw_transcript": "private chat"},
            ),
            metrics={"train_loss": 0.0, "api_key": 999},
            evidence_refs=("run://ft-2024-001", "holdout://private-split"),
            recorded_at="2024-04-12T10:00:00Z",
            agent_id="agent-a",
        ),
    )

    # 2025: agent-a records a completed quality-regression WORSE run with overlapping tags.
    worse_rec = record_experiment(
        proj_a,
        pid_a,
        ExperimentRecord(
            record_id="exp-2025-worse",
            project_id=pid_a,
            source=ExperimentSource.HYPOTHESIS_LAB,
            hypothesis="Aggressive attention dropout improves multi-hop QA",
            outcome=ExperimentOutcome.WORSE,
            error_class=ErrorClass.NONE,
            hypothesis_falsified=True,
            method_tags=("long-context", "attention"),
            conditions=ExperimentConditions(
                hardware_label="rtx_4090",
                vram_mb=24000,
                peak_vram_required_mb=18000,
                dataset_version="qa-v1",
                base_model_id="qwen-7b",
            ),
            metrics={"f1": 0.42},
            evidence_refs=("eval://ev-2025-009",),
            recorded_at="2025-07-03T15:30:00Z",
            agent_id="agent-a",
        ),
    )

    # 2025: unrelated OOM record without overlapping tags should not match the paper event.
    record_experiment(
        proj_a,
        pid_a,
        ExperimentRecord(
            record_id="exp-2025-unrelated-oom",
            project_id=pid_a,
            source=ExperimentSource.EXTERNAL_IMPORT,
            hypothesis="Large batch vision encoder",
            outcome=ExperimentOutcome.TECHNICAL_ERROR,
            error_class=ErrorClass.OOM,
            method_tags=("vision", "vit"),
            conditions=ExperimentConditions(vram_mb=16000, peak_vram_required_mb=24000),
            recorded_at="2025-11-20T09:00:00Z",
            agent_id="agent-a",
        ),
    )

    # 2026: switch to agent-b and query project A memory — sees agent-a's OOM record cleanly.
    handoff = query_research_memory(
        proj_a,
        pid_a,
        query="oom",
        error_classes=(ErrorClass.OOM,),
        caller_agent_id="agent-b",
        limit=1,
    )
    assert handoff["schema_version"] == RESEARCH_MEMORY_SCHEMA_VERSION
    assert handoff["project_id"] == pid_a
    assert handoff["total_records"] == 2
    assert handoff["truncated"] is True
    serialized_handoff = json.dumps(handoff)
    assert "sentinel-secret-do-not-leak" not in serialized_handoff
    assert "private chat" not in serialized_handoff
    assert "holdout://private-split" not in serialized_handoff
    assert '"api_key"' not in serialized_handoff

    oom_query = query_research_memory(
        proj_a,
        pid_a,
        query="exp-2024-oom",
        caller_agent_id="agent-b",
    )
    assert len(oom_query["records"]) == 1
    assert oom_query["records"][0]["hypothesis_falsified"] is False
    assert oom_query["records"][0]["conditions"]["peak_vram_required_mb"] == 32000

    # Inject a 2026 memory-reducing paper event.
    paper_event = ChangeEvent(
        event_id="paper-2026-paged-attn",
        event_type=ChangeEventType.NEW_PAPER,
        title="PagedSparseAttention: 40% Lower Peak VRAM",
        method_tags=("attention", "long-context"),
        vram_reduction_ratio=0.40,
        summary="Reduces KV/attention activation footprint by 40% with equal accuracy.",
        recorded_at="2026-08-18T12:00:00Z",
        evidence_refs=("paper://arxiv-2026-0001",),
    )

    proposed = propose_reconsiderations(proj_a, pid_a, paper_event)
    assert len(proposed) == 1
    p = proposed[0]
    assert p.record_id == oom_rec.record_id
    assert p.decision == ProposalDecision.PROPOSED
    assert p.auto_execute is False
    assert p.requires_user_approval is True
    assert p.estimated_vram_mb == 19200
    assert p.available_vram_mb == 24000
    assert any("32000 MB" in c and "19200 MB" in c and "24000 MB" in c for c in p.changed_conditions)

    # Completed WORSE run is kept strictly separated (not reopened for memory reduction).
    all_persisted = list_reconsideration_proposals(proj_a, pid_a, include_skipped=True)
    by_rec = {prop.record_id: prop for prop in all_persisted}
    assert set(by_rec) == {oom_rec.record_id, worse_rec.record_id}
    assert by_rec[worse_rec.record_id].decision == ProposalDecision.NOT_REOPENED_QUALITY_REGRESSION
    assert "WORSE" in by_rec[worse_rec.record_id].rationale

    # Re-running the matcher with the same event yields 0 duplicate proposals.
    assert propose_reconsiderations(proj_a, pid_a, paper_event) == []
    assert propose_reconsiderations(proj_a, pid_a, paper_event, include_skipped=True) == []
    assert len(list_reconsideration_proposals(proj_a, pid_a, include_skipped=True)) == 2

    # Historical records remain untouched.
    assert get_experiment(proj_a, pid_a, oom_rec.record_id) == oom_rec
    assert get_experiment(proj_a, pid_a, worse_rec.record_id) == worse_rec

    # Project B sees 0 records and 0 proposals from Project A.
    b_res = query_research_memory(proj_b, pid_b, caller_agent_id="agent-b")
    assert b_res["total_records"] == 0
    assert b_res["total_proposals"] == 0
    assert b_res["records"] == []
    assert propose_reconsiderations(proj_b, pid_b, paper_event) == []

    # Cross-project mismatch fails closed.
    with pytest.raises(ProjectGateError):
        query_research_memory(proj_b, pid_a)

    # DF-129 project_memory remains clean and compatible alongside DF-157.
    with BehaviorStore(proj_a) as store:
        case = store.capture("approved sample prompt", "bad")
        store.approve(case.case_id)
    df129 = project_memory(proj_a, pid_a)
    assert df129["project_id"] == pid_a
    assert df129["reviews"] == [{"case_id": case.case_id, "decision": "approved"}]


def test_hardware_upgrade_dataset_and_model_events(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    pid = _make_project(proj)

    record_experiment(
        proj,
        pid,
        ExperimentRecord(
            record_id="exp-oom-hw",
            project_id=pid,
            source=ExperimentSource.STUDIO,
            hypothesis="Train 14B LoRA adapter",
            outcome=ExperimentOutcome.TECHNICAL_ERROR,
            error_class=ErrorClass.OOM,
            method_tags=("lora",),
            conditions=ExperimentConditions(
                hardware_label="gpu_t4",
                vram_mb=16000,
                peak_vram_required_mb=28000,
                dataset_version="ds-v1",
                base_model_id="model-v1",
            ),
            recorded_at="2025-01-01T00:00:00Z",
        ),
    )

    # Insufficient upgrade (24 GB < 28 GB required) does not propose retry.
    small_hw = ChangeEvent(
        event_id="hw-24gb",
        event_type=ChangeEventType.HARDWARE_UPGRADE,
        title="Upgrade to 24GB GPU",
        new_vram_mb=24000,
    )
    assert propose_reconsiderations(proj, pid, small_hw) == []

    # Sufficient upgrade (40 GB >= 28 GB required) proposes retry.
    big_hw = ChangeEvent(
        event_id="hw-40gb",
        event_type=ChangeEventType.HARDWARE_UPGRADE,
        title="Upgrade to A100 40GB",
        new_vram_mb=40000,
    )
    hw_props = propose_reconsiderations(proj, pid, big_hw)
    assert len(hw_props) == 1
    assert "16000 MB" in hw_props[0].changed_conditions[0]
    assert "40000 MB" in hw_props[0].changed_conditions[0]

    # Same dataset version does not propose; updated version does.
    assert (
        propose_reconsiderations(
            proj,
            pid,
            ChangeEvent(
                event_id="ds-same",
                event_type=ChangeEventType.DATASET_UPDATE,
                title="Unchanged dataset",
                new_dataset_version="ds-v1",
            ),
        )
        == []
    )
    ds_props = propose_reconsiderations(
        proj,
        pid,
        ChangeEvent(
            event_id="ds-v2",
            event_type=ChangeEventType.DATASET_UPDATE,
            title="Cleaned dataset v2",
            new_dataset_version="ds-v2",
        ),
    )
    assert len(ds_props) == 1
    assert "ds-v1" in ds_props[0].changed_conditions[0]
    assert "ds-v2" in ds_props[0].changed_conditions[0]

    # Updated base model proposes once and deduplicates.
    model_evt = ChangeEvent(
        event_id="model-v2",
        event_type=ChangeEventType.MODEL_UPDATE,
        title="New base model checkpoint",
        new_base_model_id="model-v2",
    )
    assert len(propose_reconsiderations(proj, pid, model_evt)) == 1
    assert propose_reconsiderations(proj, pid, model_evt) == []


def test_refuse_symlink_and_wrong_project_ledger(tmp_path: Path) -> None:
    proj_a = tmp_path / "a"
    proj_b = tmp_path / "b"
    pid_a = _make_project(proj_a)
    pid_b = _make_project(proj_b)

    record_experiment(
        proj_b,
        pid_b,
        ExperimentRecord(
            record_id="exp-b-only",
            project_id=pid_b,
            source=ExperimentSource.MANUAL,
            hypothesis="Private project B experiment",
            outcome=ExperimentOutcome.BETTER,
        ),
    )

    # Copy Project B ledger into Project A -> must fail closed with project_mismatch.
    ledger_a = research_memory_path(proj_a)
    ledger_a.parent.mkdir(parents=True, exist_ok=True)
    ledger_a.write_text(research_memory_path(proj_b).read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ProjectGateError) as exc_info:
        list_experiments(proj_a, pid_a)
    assert exc_info.value.code == "project_mismatch"

    # Replace with symlink to Project B ledger -> must fail closed.
    ledger_a.unlink()
    try:
        ledger_a.symlink_to(research_memory_path(proj_b))
    except OSError:
        pytest.skip("Cannot create symlink on this platform")
    with pytest.raises(ValueError, match="[Ss]ymlink"):
        list_experiments(proj_a, pid_a)


def test_reject_secret_values_and_invalid_limit(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    pid = _make_project(proj)

    fake_token = "sk-" + "A" * 24
    with pytest.raises(ValueError, match="secret"):
        ExperimentRecord(
            record_id="exp-secret",
            project_id=pid,
            source=ExperimentSource.MANUAL,
            hypothesis=f"Contains leaked token {fake_token}",
            outcome=ExperimentOutcome.NO_IMPROVEMENT,
        )

    with pytest.raises(ValueError, match="limit"):
        query_research_memory(proj, pid, limit=0)
    with pytest.raises(ValueError, match="limit"):
        query_research_memory(proj, pid, limit=101)
