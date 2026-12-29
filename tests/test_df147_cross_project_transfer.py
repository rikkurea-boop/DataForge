"""Tests for DF-147 opt-in cross-project knowledge transfer governance (Option C)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.memory import cross_project_transfer as cpt
from dataforge_workbench.memory.cross_project_transfer import (
    TransferAuditEventType,
    TransferCategory,
    TransferPermissionDeniedError,
    TransferProposal,
    TransferProposalStatus,
    TransferredKnowledgeRef,
    approve_transfer_proposal,
    discover_transferable_candidates,
    filter_transfer_evidence_refs,
    grant_transfer_permission,
    list_approved_transfers,
    list_transfer_audit_events,
    list_transfer_grants,
    list_transfer_proposals,
    propose_knowledge_transfer,
    redact_transfer_text,
    reject_transfer_proposal,
    revoke_transfer_grant,
    target_transfer_ledger_path,
    transfer_governance_path,
)
from dataforge_workbench.memory.research_memory import (
    ErrorClass,
    ExperimentConditions,
    ExperimentOutcome,
    ExperimentRecord,
    ExperimentSource,
    record_experiment,
)
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state.project_identity import create_project

_SYNTH_MAC_PATH = "/Users/" + "example_user/secret/data.jsonl"
_SYNTH_LINUX_PATH = "/home/" + "example_user/private/holdout.json"
_SYNTH_WIN_PATH = "C:\\" + "Users\\example_user\\secret\\keys.txt"
_SYNTH_BEARER = "Bearer " + "syn_" + "a1b2c3d4e5f6g7h8"
_SYNTH_API_KEY_KV = "api_key=" + "fake_" + "9" * 16
_SYNTH_RAW_ROW = 'raw_row={"input": "private prompt", "output": "private answer"}'
_T0 = "2026-01-10T10:00:00Z"
_T1 = "2026-01-10T11:00:00Z"
_T2 = "2026-01-10T12:00:00Z"
_T_EXP = "2026-01-11T10:00:00Z"
_T_AFTER_EXP = "2026-01-11T10:00:01Z"


def _make_project(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    return create_project(
        root,
        initializer=lambda p: init_workspace(p, persist_identity=False),
    ).project_id


def _seed_source_records(source_dir: Path, source_pid: str) -> None:
    record_experiment(
        source_dir,
        source_pid,
        ExperimentRecord(
            record_id="exp-worse-01",
            project_id=source_pid,
            source=ExperimentSource.STUDIO,
            hypothesis=(
                f"High rank LoRA regressed domain accuracy using {_SYNTH_MAC_PATH} "
                f"({_SYNTH_BEARER}, {_SYNTH_API_KEY_KV}, {_SYNTH_RAW_ROW})"
            ),
            outcome=ExperimentOutcome.WORSE,
            method_tags=("lora", "high-rank"),
            conditions=ExperimentConditions(
                hardware_label="RTX-4090",
                vram_mb=24576,
                base_model_id=f"org/model-7b-from-{_SYNTH_LINUX_PATH}",
                dataset_version="v2",
                extra={
                    "learning_rate": 2e-4,
                    "lora_r": 64,
                    "lora_alpha": 128,
                    "holdout_score": 0.42,
                    "raw_dataset_row": "should-never-transfer",
                    "local_path": _SYNTH_WIN_PATH,
                    "api_key": "synthetic-secret-value",
                },
            ),
            metrics={
                "val_loss": 1.85,
                "epochs": 3,
                "holdout_accuracy": 0.31,
                "raw_row_preview": "never-leak",
                "sample_text": "confidential text",
                "secret_metric": 99.0,
            },
            hypothesis_falsified=True,
            evidence_refs=(
                "eval-0123456789abcdef",
                "paper:arxiv:2401.00001",
                f"holdout:{_SYNTH_LINUX_PATH}",
                _SYNTH_MAC_PATH,
                "raw_data_dump_01",
            ),
            recorded_at=_T0,
            agent_id="research-agent",
            comparability_limits=(f"Compared against baseline at {_SYNTH_MAC_PATH}",),
        ),
    )
    record_experiment(
        source_dir,
        source_pid,
        ExperimentRecord(
            record_id="exp-oom-02",
            project_id=source_pid,
            source=ExperimentSource.PAPER2EXEC,
            hypothesis="Long context 16k hit VRAM ceiling on single card",
            outcome=ExperimentOutcome.TECHNICAL_ERROR,
            error_class=ErrorClass.OOM,
            hypothesis_falsified=False,
            method_tags=("long-context", "lora"),
            conditions=ExperimentConditions(
                hardware_label="RTX-4090",
                vram_mb=24576,
                peak_vram_required_mb=32768,
                extra={"seq_len": 16384, "batch_size": 4, "dropout": 0.05},
            ),
            evidence_refs=("run-oom-02",),
            recorded_at=_T0,
        ),
    )
    record_experiment(
        source_dir,
        source_pid,
        ExperimentRecord(
            record_id="exp-better-03",
            project_id=source_pid,
            source=ExperimentSource.EVAL_LAB,
            hypothesis="Low rank r=16 improved calibration score cleanly",
            outcome=ExperimentOutcome.BETTER,
            method_tags=("lora", "low-rank"),
            conditions=ExperimentConditions(
                hardware_label="RTX-4090",
                vram_mb=24576,
                extra={"lora_r": 16, "learning_rate": 5e-5},
            ),
            metrics={"val_loss": 0.92},
            evidence_refs=("eval-aaaaaaaaaaaaaaaa",),
            recorded_at=_T0,
        ),
    )


def test_zero_read_without_grant_and_denied_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = tmp_path / "registry"
    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    src_pid = _make_project(src_dir)
    tgt_pid = _make_project(tgt_dir)
    _seed_source_records(src_dir, src_pid)

    def _forbid_touch(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Source workspace must NOT be accessed without an active grant")

    monkeypatch.setattr(cpt, "list_experiments", _forbid_touch)
    monkeypatch.setattr(cpt, "get_experiment", _forbid_touch)
    monkeypatch.setattr(cpt, "verify_project_target", _forbid_touch)

    with pytest.raises(TransferPermissionDeniedError) as exc_info:
        discover_transferable_candidates(
            reg,
            source_workspace=src_dir,
            source_project_id=src_pid,
            target_project_id=tgt_pid,
            now=_T0,
        )
    assert exc_info.value.code == "grant_required"

    with pytest.raises(TransferPermissionDeniedError) as prop_exc:
        propose_knowledge_transfer(
            reg,
            source_workspace=src_dir,
            source_project_id=src_pid,
            target_project_id=tgt_pid,
            source_record_id="exp-worse-01",
            category=TransferCategory.LESSON_SUMMARY,
            now=_T0,
        )
    assert prop_exc.value.code == "grant_required"

    events = list_transfer_audit_events(reg, allowed=False)
    assert len(events) == 2
    assert events[0].event_type == TransferAuditEventType.DISCOVERY_DENIED
    assert events[1].event_type == TransferAuditEventType.PROPOSAL_DENIED
    raw_audit = transfer_governance_path(reg).read_text(encoding="utf-8")
    assert "High rank LoRA" not in raw_audit
    assert "should-never-transfer" not in raw_audit
    assert _SYNTH_MAC_PATH not in raw_audit


def test_expired_grant_blocks_with_zero_source_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = tmp_path / "registry"
    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    src_pid = _make_project(src_dir)
    tgt_pid = _make_project(tgt_dir)

    grant_transfer_permission(
        reg,
        grant_id="grant-exp-01",
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        allowed_categories=frozenset({"lesson_summary"}),
        actor="human-owner",
        actor_kind="human",
        expires_at=_T_EXP,
        now=_T0,
    )

    def _forbid_touch(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Source workspace must NOT be accessed after grant expiry")

    monkeypatch.setattr(cpt, "list_experiments", _forbid_touch)
    monkeypatch.setattr(cpt, "get_experiment", _forbid_touch)

    with pytest.raises(TransferPermissionDeniedError) as exc_info:
        discover_transferable_candidates(
            reg,
            source_workspace=src_dir,
            source_project_id=src_pid,
            target_project_id=tgt_pid,
            now=_T_AFTER_EXP,
        )
    assert exc_info.value.code == "grant_expired"

    with pytest.raises(TransferPermissionDeniedError) as prop_exc:
        propose_knowledge_transfer(
            reg,
            source_workspace=src_dir,
            source_project_id=src_pid,
            target_project_id=tgt_pid,
            source_record_id="exp-worse-01",
            category="lesson_summary",
            now=_T_AFTER_EXP,
        )
    assert prop_exc.value.code == "grant_expired"


def test_category_restriction_and_forbidden_categories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = tmp_path / "registry"
    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    src_pid = _make_project(src_dir)
    tgt_pid = _make_project(tgt_dir)

    for forbidden in ("raw_dataset", "holdout", "secrets", "local_paths", "chat_transcript"):
        with pytest.raises(TransferPermissionDeniedError) as exc_info:
            grant_transfer_permission(
                reg,
                grant_id=f"grant-bad-{forbidden}",
                source_project_id=src_pid,
                target_project_id=tgt_pid,
                allowed_categories=frozenset({forbidden}),
                actor="human-owner",
                actor_kind="human",
                now=_T0,
            )
        assert exc_info.value.code == "forbidden_category"

    with pytest.raises(ValueError, match="must differ"):
        grant_transfer_permission(
            reg,
            grant_id="grant-self",
            source_project_id=src_pid,
            target_project_id=src_pid,
            allowed_categories=frozenset({"lesson_summary"}),
            actor="human-owner",
            actor_kind="human",
            now=_T0,
        )

    grant_transfer_permission(
        reg,
        grant_id="grant-lesson-only",
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        allowed_categories=frozenset({"lesson_summary"}),
        actor="human-owner",
        actor_kind="human",
        now=_T0,
    )

    def _forbid_touch(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Source workspace must NOT be accessed for disallowed category")

    monkeypatch.setattr(cpt, "list_experiments", _forbid_touch)
    monkeypatch.setattr(cpt, "get_experiment", _forbid_touch)

    with pytest.raises(TransferPermissionDeniedError) as exc_info:
        discover_transferable_candidates(
            reg,
            source_workspace=src_dir,
            source_project_id=src_pid,
            target_project_id=tgt_pid,
            categories=("hyperparam_range",),
            now=_T1,
        )
    assert exc_info.value.code == "category_not_permitted"

    with pytest.raises(TransferPermissionDeniedError) as prop_exc:
        propose_knowledge_transfer(
            reg,
            source_workspace=src_dir,
            source_project_id=src_pid,
            target_project_id=tgt_pid,
            source_record_id="exp-worse-01",
            category="failure_pattern",
            now=_T1,
        )
    assert prop_exc.value.code == "category_not_permitted"


def test_secret_path_raw_holdout_stripping_and_negative_lessons_preserved(tmp_path: Path) -> None:
    reg = tmp_path / "registry"
    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    src_pid = _make_project(src_dir)
    tgt_pid = _make_project(tgt_dir)
    _seed_source_records(src_dir, src_pid)

    grant_transfer_permission(
        reg,
        grant_id="grant-all-safe",
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        allowed_categories=frozenset({"lesson_summary", "hyperparam_range", "failure_pattern"}),
        actor="human-owner",
        actor_kind="human",
        now=_T0,
    )

    candidates = discover_transferable_candidates(
        reg,
        source_workspace=src_dir,
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        now=_T1,
    )
    serialized = json.dumps(candidates)
    for forbidden_substr in (
        _SYNTH_MAC_PATH,
        _SYNTH_LINUX_PATH,
        _SYNTH_WIN_PATH,
        "syn_a1b2c3d4e5f6g7h8",
        "fake_" + "9" * 16,
        "should-never-transfer",
        "never-leak",
        "confidential text",
        "holdout_score",
        "holdout_accuracy",
        "synthetic-secret-value",
        "private prompt",
        "raw_data_dump_01",
    ):
        assert forbidden_substr not in serialized, f"Leaked forbidden content: {forbidden_substr}"

    worse_lesson = next(
        c for c in candidates if c["source_record_id"] == "exp-worse-01" and c["category"] == "lesson_summary"
    )
    assert worse_lesson["source_outcome"] == "WORSE"
    assert worse_lesson["source_hypothesis_falsified"] is True
    assert worse_lesson["source_error_class"] == "NONE"
    assert worse_lesson["payload"]["negative_lesson"] is True
    assert "[REDACTED_PATH]" in worse_lesson["payload"]["lesson_summary"]
    assert worse_lesson["source_evidence_refs"] == ["eval-0123456789abcdef", "paper:arxiv:2401.00001"]
    assert worse_lesson["payload"]["metrics_summary"] == {"epochs": 3, "val_loss": 1.85}

    worse_hp = next(
        c for c in candidates if c["source_record_id"] == "exp-worse-01" and c["category"] == "hyperparam_range"
    )
    assert worse_hp["payload"]["hyperparameters"] == {
        "epochs": 3,
        "learning_rate": 2e-4,
        "lora_alpha": 128,
        "lora_r": 64,
        "vram_mb": 24576,
    }

    failure_records = [c for c in candidates if c["category"] == "failure_pattern"]
    assert {c["source_record_id"] for c in failure_records} == {"exp-worse-01", "exp-oom-02"}
    worse_fp = next(c for c in failure_records if c["source_record_id"] == "exp-worse-01")
    oom_fp = next(c for c in failure_records if c["source_record_id"] == "exp-oom-02")
    assert worse_fp["payload"]["is_quality_regression"] is True
    assert worse_fp["payload"]["is_technical_failure"] is False
    assert oom_fp["payload"]["is_technical_failure"] is True
    assert oom_fp["payload"]["is_quality_regression"] is False
    assert oom_fp["source_hypothesis_falsified"] is False

    # Direct helper checks (including Windows path and file:// URI)
    redacted = redact_transfer_text(f"see {_SYNTH_WIN_PATH} and file://{_SYNTH_MAC_PATH}")
    assert _SYNTH_WIN_PATH not in redacted
    assert _SYNTH_MAC_PATH not in redacted
    assert filter_transfer_evidence_refs(["ok-ref", "holdout-ref", _SYNTH_MAC_PATH]) == ("ok-ref",)


def test_proposal_only_human_decisions_and_non_human_rejection(tmp_path: Path) -> None:
    reg = tmp_path / "registry"
    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    src_pid = _make_project(src_dir)
    tgt_pid = _make_project(tgt_dir)
    _seed_source_records(src_dir, src_pid)

    with pytest.raises(TransferPermissionDeniedError) as grant_exc:
        grant_transfer_permission(
            reg,
            grant_id="grant-agent",
            source_project_id=src_pid,
            target_project_id=tgt_pid,
            allowed_categories=frozenset({"lesson_summary"}),
            actor="agent-1",
            actor_kind="agent",
            now=_T0,
        )
    assert grant_exc.value.code == "non_human_actor"

    grant = grant_transfer_permission(
        reg,
        grant_id="grant-human-01",
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        allowed_categories=frozenset({"lesson_summary", "failure_pattern"}),
        actor="human-owner",
        actor_kind="human",
        now=_T0,
    )
    assert grant.version == 1

    prop = propose_knowledge_transfer(
        reg,
        source_workspace=src_dir,
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        source_record_id="exp-worse-01",
        category="failure_pattern",
        actor="agent-1",
        actor_kind="agent",
        now=_T1,
    )
    assert prop.auto_copy is False
    assert prop.requires_user_approval is True
    assert prop.status == TransferProposalStatus.PENDING
    assert prop.grant_version == 1
    assert not target_transfer_ledger_path(tgt_dir).exists()

    # Dataclass invariants cannot be bypassed.
    with pytest.raises(ValueError, match="auto_copy"):
        TransferProposal(
            **{**prop.to_dict(), "auto_copy": True},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="requires_user_approval"):
        TransferProposal(
            **{**prop.to_dict(), "requires_user_approval": False},  # type: ignore[arg-type]
        )

    # Idempotent re-proposal
    prop_again = propose_knowledge_transfer(
        reg,
        source_workspace=src_dir,
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        source_record_id="exp-worse-01",
        category="failure_pattern",
        now=_T1,
    )
    assert prop_again.proposal_id == prop.proposal_id
    assert len(list_transfer_proposals(reg)) == 1

    # Non-human approval / rejection / revocation denied
    with pytest.raises(TransferPermissionDeniedError) as app_exc:
        approve_transfer_proposal(
            reg,
            target_workspace=tgt_dir,
            proposal_id=prop.proposal_id,
            actor="agent-1",
            actor_kind="agent",
            now=_T1,
        )
    assert app_exc.value.code == "non_human_actor"
    assert not target_transfer_ledger_path(tgt_dir).exists()

    with pytest.raises(TransferPermissionDeniedError):
        reject_transfer_proposal(
            reg,
            proposal_id=prop.proposal_id,
            actor="agent-1",
            actor_kind="system",
            now=_T1,
        )

    with pytest.raises(TransferPermissionDeniedError):
        revoke_transfer_grant(
            reg,
            grant_id=grant.grant_id,
            actor="agent-1",
            actor_kind="agent",
            now=_T1,
        )

    # Human approval writes reference-only entry and is idempotent
    approved, ref = approve_transfer_proposal(
        reg,
        target_workspace=tgt_dir,
        proposal_id=prop.proposal_id,
        actor="human-owner",
        actor_kind="human",
        reason=f"Keep negative lesson; ignore {_SYNTH_MAC_PATH}",
        now=_T2,
    )
    assert approved.status == TransferProposalStatus.APPROVED
    assert ref.reference_only is True
    assert ref.source_outcome == ExperimentOutcome.WORSE
    assert ref.source_hypothesis_falsified is True
    assert _SYNTH_MAC_PATH not in ref.reason
    with pytest.raises(ValueError, match="reference_only"):
        TransferredKnowledgeRef(**{**ref.to_dict(), "reference_only": False})  # type: ignore[arg-type]

    approved_2, ref_2 = approve_transfer_proposal(
        reg,
        target_workspace=tgt_dir,
        proposal_id=prop.proposal_id,
        actor="human-owner",
        actor_kind="human",
        now=_T2,
    )
    assert approved_2.proposal_id == approved.proposal_id
    assert ref_2.transfer_id == ref.transfer_id
    persisted = list_approved_transfers(tgt_dir, tgt_pid)
    assert len(persisted) == 1
    assert persisted[0].source_record_id == "exp-worse-01"

    # Human rejection performs zero copy
    prop_reject = propose_knowledge_transfer(
        reg,
        source_workspace=src_dir,
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        source_record_id="exp-better-03",
        category="lesson_summary",
        now=_T2,
    )
    rejected = reject_transfer_proposal(
        reg,
        proposal_id=prop_reject.proposal_id,
        actor="human-owner",
        actor_kind="human",
        reason="Not applicable to target domain",
        now=_T2,
    )
    assert rejected.status == TransferProposalStatus.REJECTED
    assert reject_transfer_proposal(
        reg,
        proposal_id=prop_reject.proposal_id,
        actor="human-owner",
        actor_kind="human",
        now=_T2,
    ).status == TransferProposalStatus.REJECTED
    assert len(list_approved_transfers(tgt_dir, tgt_pid)) == 1
    with pytest.raises(ValueError, match="rejected"):
        approve_transfer_proposal(
            reg,
            target_workspace=tgt_dir,
            proposal_id=prop_reject.proposal_id,
            actor="human-owner",
            actor_kind="human",
            now=_T2,
        )


def test_revocation_invalidates_pending_and_blocks_approval_and_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = tmp_path / "registry"
    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    src_pid = _make_project(src_dir)
    tgt_pid = _make_project(tgt_dir)
    _seed_source_records(src_dir, src_pid)

    g1 = grant_transfer_permission(
        reg,
        grant_id="grant-rev-01",
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        allowed_categories=frozenset({"lesson_summary", "failure_pattern"}),
        actor="human-owner",
        actor_kind="human",
        now=_T0,
    )
    p_pending = propose_knowledge_transfer(
        reg,
        source_workspace=src_dir,
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        source_record_id="exp-oom-02",
        category="failure_pattern",
        now=_T1,
    )
    p_approved = propose_knowledge_transfer(
        reg,
        source_workspace=src_dir,
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        source_record_id="exp-worse-01",
        category="lesson_summary",
        now=_T1,
    )
    approve_transfer_proposal(
        reg,
        target_workspace=tgt_dir,
        proposal_id=p_approved.proposal_id,
        actor="human-owner",
        actor_kind="human",
        now=_T1,
    )

    revoked, invalidated = revoke_transfer_grant(
        reg,
        grant_id=g1.grant_id,
        actor="human-owner",
        actor_kind="human",
        reason="Rotating cross-project access",
        now=_T2,
    )
    assert revoked.version > g1.version
    assert revoked.revoked_at == _T2
    assert invalidated == 1

    # Duplicate revoke is idempotent and does not bump version again.
    revoked_again, invalidated_again = revoke_transfer_grant(
        reg,
        grant_id=g1.grant_id,
        actor="human-owner",
        actor_kind="human",
        now=_T2,
    )
    assert revoked_again.version == revoked.version
    assert invalidated_again == 0

    reloaded_pending = next(p for p in list_transfer_proposals(reg) if p.proposal_id == p_pending.proposal_id)
    assert reloaded_pending.status == TransferProposalStatus.REVOKED_INVALIDATED

    with pytest.raises(TransferPermissionDeniedError) as app_exc:
        approve_transfer_proposal(
            reg,
            target_workspace=tgt_dir,
            proposal_id=p_pending.proposal_id,
            actor="human-owner",
            actor_kind="human",
            now=_T2,
        )
    assert app_exc.value.code == "proposal_invalidated"

    # Zero source reads allowed after revocation
    def _forbid_touch(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Source workspace must NOT be accessed after grant revocation")

    monkeypatch.setattr(cpt, "list_experiments", _forbid_touch)
    with pytest.raises(TransferPermissionDeniedError) as disc_exc:
        discover_transferable_candidates(
            reg,
            source_workspace=src_dir,
            source_project_id=src_pid,
            target_project_id=tgt_pid,
            now=_T2,
        )
    assert disc_exc.value.code == "grant_revoked"

    # Active grants list excludes revoked; new grant gets strictly higher monotonic version.
    assert list_transfer_grants(reg, active_only=True, now=_T2) == []
    g2 = grant_transfer_permission(
        reg,
        grant_id="grant-rev-02",
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        allowed_categories=frozenset({"lesson_summary"}),
        actor="human-owner",
        actor_kind="human",
        now=_T2,
    )
    assert g2.version > revoked.version
    # Prior approved entry remains historically auditable.
    assert len(list_approved_transfers(tgt_dir, tgt_pid)) == 1


def test_approval_rechecks_expiry_and_target_identity(tmp_path: Path) -> None:
    reg = tmp_path / "registry"
    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    other_dir = tmp_path / "other"
    src_pid = _make_project(src_dir)
    tgt_pid = _make_project(tgt_dir)
    _make_project(other_dir)
    _seed_source_records(src_dir, src_pid)

    grant_transfer_permission(
        reg,
        grant_id="grant-short",
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        allowed_categories=frozenset({"lesson_summary"}),
        actor="human-owner",
        actor_kind="human",
        expires_at=_T_EXP,
        now=_T0,
    )
    prop_wrong_tgt = propose_knowledge_transfer(
        reg,
        source_workspace=src_dir,
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        source_record_id="exp-oom-02",
        category="lesson_summary",
        now=_T1,
    )
    with pytest.raises(ProjectGateError) as gate_exc:
        approve_transfer_proposal(
            reg,
            target_workspace=other_dir,
            proposal_id=prop_wrong_tgt.proposal_id,
            actor="human-owner",
            actor_kind="human",
            now=_T2,
        )
    assert gate_exc.value.code == "project_mismatch"

    # Now try after expiry -> marks REVOKED_INVALIDATED and refuses approval.
    with pytest.raises(TransferPermissionDeniedError) as exp_exc:
        approve_transfer_proposal(
            reg,
            target_workspace=tgt_dir,
            proposal_id=prop_wrong_tgt.proposal_id,
            actor="human-owner",
            actor_kind="human",
            now=_T_AFTER_EXP,
        )
    assert exp_exc.value.code == "grant_expired"
    reloaded = next(p for p in list_transfer_proposals(reg) if p.proposal_id == prop_wrong_tgt.proposal_id)
    assert reloaded.status == TransferProposalStatus.REVOKED_INVALIDATED
    assert not target_transfer_ledger_path(tgt_dir).exists()


def test_audit_trail_persistence_and_symlink_refusal(tmp_path: Path) -> None:
    reg = tmp_path / "registry"
    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    src_pid = _make_project(src_dir)
    tgt_pid = _make_project(tgt_dir)
    _seed_source_records(src_dir, src_pid)

    grant_transfer_permission(
        reg,
        grant_id="grant-audit-01",
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        allowed_categories=frozenset({"lesson_summary"}),
        actor="human-owner",
        actor_kind="human",
        now=_T0,
    )
    discover_transferable_candidates(
        reg,
        source_workspace=src_dir,
        source_project_id=src_pid,
        target_project_id=tgt_pid,
        now=_T1,
    )
    events = list_transfer_audit_events(reg, grant_id="grant-audit-01")
    assert [e.event_type for e in events] == [
        TransferAuditEventType.GRANT_CREATED,
        TransferAuditEventType.DISCOVERY_ALLOWED,
    ]
    assert events[0].event_id.startswith("xaud-000001-")
    assert events[1].event_id.startswith("xaud-000002-")

    # Symlink registry file must be refused fail-closed.
    sym_reg = tmp_path / "sym_reg"
    sym_reg.mkdir()
    target_file = tmp_path / "external.json"
    target_file.write_text("{}", encoding="utf-8")
    (sym_reg / "transfer_governance.json").symlink_to(target_file)
    with pytest.raises(ValueError, match="symlink"):
        list_transfer_grants(sym_reg)
