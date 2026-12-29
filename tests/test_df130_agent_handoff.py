from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from dataforge_workbench.behavior.store import BehaviorStore
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.security.agent_handoff import (
    LEDGER_RELATIVE_PATH,
    AgentHandoffManager,
    AgentSession,
    AuthExpiredError,
    HandoffAuthError,
    HandoffError,
    HandoffState,
    IdempotencyConflictError,
    InvalidHandoffStateError,
    ReadOnlySessionError,
    StaleFencingTokenError,
    dispatch_command,
    get_handoff_summary,
    handoff_run,
    start_run,
)
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state.project_identity import create_project
from dataforge_workbench.studio.models import StudioRunRecord
from dataforge_workbench.studio.service import StudioService


def _make_project(base: Path, name: str) -> tuple[Path, str]:
    root = base / name
    root.mkdir(parents=True, exist_ok=True)
    identity = create_project(
        root,
        display_name=name,
        initializer=lambda path: init_workspace(path, persist_identity=False),
    )
    assert identity.project_id is not None
    return root, identity.project_id


class _AllowListVerifier:
    def __init__(self, allowed_agents: set[str], *, raise_for: set[str] | None = None) -> None:
        self.allowed_agents = allowed_agents
        self.raise_for = raise_for or set()
        self.calls: list[tuple[str, str, str]] = []

    def verify(self, session: AgentSession, *, expected_project_id: str) -> bool:
        self.calls.append((session.agent_id, session.account_id, expected_project_id))
        if session.agent_id in self.raise_for:
            raise RuntimeError("verifier unavailable")
        return session.agent_id in self.allowed_agents and session.project_id == expected_project_id


def _ledger_bytes(workspace: Path) -> bytes:
    return (workspace / LEDGER_RELATIVE_PATH).read_bytes()


def test_handoff_lifecycle_fencing_and_idempotent_replay(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-a")
    agent_a = AgentSession(agent_id="agent-a", account_id="acct-1", project_id=pid, permission_version=1)
    agent_b = AgentSession(agent_id="agent-b", account_id="acct-2", project_id=pid, permission_version=2)

    mgr = AgentHandoffManager(ws)
    started = mgr.start_run(run_id="run-001", session=agent_a, checkpoint_ref="ckpt-0")
    assert started.state is HandoffState.ACTIVE
    assert started.fencing_token == 1
    assert started.permission_version == 1
    assert started.truncated is False
    assert started.truncation_reason is None
    assert started.skipped_items == 0
    assert (ws / LEDGER_RELATIVE_PATH).is_file()

    # Monotonic fencing tokens are scoped independently per (project_id, run_id).
    other_run = mgr.start_run(run_id="run-002", session=agent_a)
    assert other_run.fencing_token == 1

    calls_a: list[str] = []
    outcome_a = mgr.dispatch_command(
        run_id="run-001",
        session=agent_a,
        idempotency_key="cmd-train-1",
        command_name="train_step",
        fencing_token=started.fencing_token,
        cost_units=1.5,
        checkpoint_ref="ckpt-1",
        executor=lambda: (calls_a.append("a") or {"artifact_id": "art-1", "status": "ok"}),
    )
    assert outcome_a.replayed is False
    assert outcome_a.total_cost_units == 1.5
    assert outcome_a.original_fencing_token == 1
    assert calls_a == ["a"]

    # Simulate drop right after commit: explicit handoff to B issues strictly higher token.
    verifier = _AllowListVerifier({"agent-b"})
    handoff_mgr = AgentHandoffManager(ws, auth_verifier=verifier)
    transferred = handoff_mgr.handoff_run(
        run_id="run-001",
        to_session=agent_b,
        expected_project_id=pid,
        expected_fencing_token=1,
        reason="connection_drop_recovery",
    )
    assert transferred.state is HandoffState.TRANSFERRED
    assert transferred.fencing_token == 2
    assert transferred.active_agent_id == "agent-b"
    assert transferred.active_account_id == "acct-2"
    assert transferred.permission_version == 2
    assert transferred.checkpoint_ref == "ckpt-1"
    assert transferred.total_cost_units == 1.5
    assert [e["to_state"] for e in transferred.history] == [
        HandoffState.ACTIVE.value,
        HandoffState.HANDING_OFF.value,
        HandoffState.TRANSFERRED.value,
    ]
    assert verifier.calls == [("agent-b", "acct-2", pid)]

    # Replaying (run-001, cmd-train-1) from B returns recorded outcome without re-running or double-charging.
    calls_b: list[str] = []
    replayed = handoff_mgr.dispatch_command(
        run_id="run-001",
        session=agent_b,
        idempotency_key="cmd-train-1",
        command_name="train_step",
        fencing_token=transferred.fencing_token,
        cost_units=99,
        executor=lambda: (calls_b.append("b") or {"status": "should_not_run"}),
    )
    assert replayed.replayed is True
    assert replayed.cost_units == 1.5
    assert replayed.total_cost_units == 1.5
    assert replayed.original_fencing_token == 1
    assert replayed.fencing_token == 2
    assert replayed.executed_by_agent_id == "agent-a"
    assert calls_b == []

    # Reusing idempotency key for a different command fails closed.
    with pytest.raises(IdempotencyConflictError):
        handoff_mgr.dispatch_command(
            run_id="run-001",
            session=agent_b,
            idempotency_key="cmd-train-1",
            command_name="export_model",
            fencing_token=2,
            cost_units=2,
        )

    # New command from B advances exact Decimal cost arithmetic across reload.
    next_outcome = AgentHandoffManager(ws).dispatch_command(
        run_id="run-001",
        session=agent_b,
        idempotency_key="cmd-train-2",
        command_name="train_step",
        fencing_token=2,
        cost_units=0.1,
    )
    assert next_outcome.replayed is False
    assert next_outcome.total_cost_units == 1.6

    # run-002 keeps its own fencing token unaffected by run-001 handoff.
    other_outcome = mgr.dispatch_command(
        run_id="run-002",
        session=agent_a,
        idempotency_key="cmd-other-1",
        command_name="eval",
        fencing_token=1,
        cost_units=3,
    )
    assert other_outcome.total_cost_units == 3


def test_stale_commands_and_failed_reauth_never_mutate_ledger(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-stale")
    agent_a = AgentSession(agent_id="agent-a", account_id="acct-1", project_id=pid, permission_version=2)
    agent_b = AgentSession(agent_id="agent-b", account_id="acct-2", project_id=pid, permission_version=3)
    mgr = AgentHandoffManager(ws)

    mgr.start_run(run_id="run-10", session=agent_a, checkpoint_ref="ckpt-a")
    before_handoff = _ledger_bytes(ws)

    # Failed re-auth attempts leave ownership and ledger bytes completely unchanged.
    unauth_b = AgentSession(agent_id="agent-b", account_id="acct-2", project_id=pid, permission_version=3, authenticated=False)
    with pytest.raises(HandoffAuthError):
        mgr.handoff_run(run_id="run-10", to_session=unauth_b, expected_project_id=pid)
    assert _ledger_bytes(ws) == before_handoff

    expired_b = AgentSession(agent_id="agent-b", account_id="acct-2", project_id=pid, permission_version=3, account_expired=True)
    with pytest.raises(AuthExpiredError):
        mgr.handoff_run(run_id="run-10", to_session=expired_b, expected_project_id=pid)
    assert _ledger_bytes(ws) == before_handoff

    older_perm_b = AgentSession(agent_id="agent-b", account_id="acct-2", project_id=pid, permission_version=1)
    with pytest.raises(StaleFencingTokenError):
        mgr.handoff_run(run_id="run-10", to_session=older_perm_b, expected_project_id=pid)
    assert _ledger_bytes(ws) == before_handoff

    with pytest.raises(StaleFencingTokenError):
        mgr.handoff_run(
            run_id="run-10",
            to_session=agent_b,
            expected_project_id=pid,
            expected_fencing_token=99,
        )
    assert _ledger_bytes(ws) == before_handoff

    raising_mgr = AgentHandoffManager(ws, auth_verifier=_AllowListVerifier(set(), raise_for={"agent-b"}))
    with pytest.raises(HandoffAuthError):
        raising_mgr.handoff_run(run_id="run-10", to_session=agent_b, expected_project_id=pid)
    assert _ledger_bytes(ws) == before_handoff

    # Valid handoff succeeds.
    transferred = mgr.handoff_run(run_id="run-10", to_session=agent_b, expected_project_id=pid)
    assert transferred.fencing_token == 2
    after_handoff = _ledger_bytes(ws)

    # Late command from A with old token -> rejected, zero ledger mutation.
    with pytest.raises(StaleFencingTokenError):
        mgr.dispatch_command(
            run_id="run-10",
            session=agent_a,
            idempotency_key="stale-1",
            command_name="train",
            fencing_token=1,
            cost_units=10,
        )
    assert _ledger_bytes(ws) == after_handoff

    # Revoked agent A trying to use B's new token -> rejected, zero ledger mutation.
    with pytest.raises(StaleFencingTokenError):
        mgr.dispatch_command(
            run_id="run-10",
            session=agent_a,
            idempotency_key="stale-2",
            command_name="train",
            fencing_token=2,
            cost_units=10,
        )
    assert _ledger_bytes(ws) == after_handoff

    # Older permission version from B -> rejected, zero ledger mutation.
    downgraded_b = AgentSession(agent_id="agent-b", account_id="acct-2", project_id=pid, permission_version=2)
    with pytest.raises(StaleFencingTokenError):
        mgr.dispatch_command(
            run_id="run-10",
            session=downgraded_b,
            idempotency_key="stale-3",
            command_name="train",
            fencing_token=2,
            cost_units=10,
        )
    assert _ledger_bytes(ws) == after_handoff

    # Stale expired agent A cannot pause B's active run.
    expired_a = AgentSession(
        agent_id="agent-a",
        account_id="acct-1",
        project_id=pid,
        permission_version=2,
        account_expired=True,
    )
    with pytest.raises(StaleFencingTokenError):
        mgr.dispatch_command(
            run_id="run-10",
            session=expired_a,
            idempotency_key="stale-expire",
            command_name="train",
            fencing_token=1,
            cost_units=1,
        )
    assert _ledger_bytes(ws) == after_handoff

    # Executor failure does not commit command or charge cost.
    def _boom() -> str:
        raise RuntimeError("transient worker error")

    with pytest.raises(RuntimeError, match="transient worker error"):
        mgr.dispatch_command(
            run_id="run-10",
            session=agent_b,
            idempotency_key="cmd-fail-1",
            command_name="train",
            fencing_token=2,
            cost_units=5,
            executor=_boom,
        )
    assert _ledger_bytes(ws) == after_handoff


def test_account_expiration_pauses_and_preserves_state_until_reauth(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-exp")
    owner = AgentSession(agent_id="agent-a", account_id="cloud-1", project_id=pid, permission_version=1)
    mgr = AgentHandoffManager(ws)

    mgr.start_run(run_id="run-exp", session=owner, checkpoint_ref="ckpt-start")
    mgr.dispatch_command(
        run_id="run-exp",
        session=owner,
        idempotency_key="step-1",
        command_name="finetune",
        fencing_token=1,
        cost_units=7,
        checkpoint_ref="ckpt-step-1",
    )

    expired_owner = AgentSession(
        agent_id="agent-a",
        account_id="cloud-1",
        project_id=pid,
        permission_version=1,
        account_expired=True,
    )
    with pytest.raises(AuthExpiredError):
        mgr.dispatch_command(
            run_id="run-exp",
            session=expired_owner,
            idempotency_key="step-2",
            command_name="finetune",
            fencing_token=1,
            cost_units=3,
        )

    # Active owner can inspect via a fresh read-only session while run is paused.
    observer = AgentSession(
        agent_id="observer",
        account_id="acct-ro",
        project_id=pid,
        capability_scope="read_only",
        permission_version=1,
    )
    paused = mgr.get_handoff_summary(run_id="run-exp", session=observer)
    assert paused.state is HandoffState.PAUSED_AUTH_EXPIRED
    assert paused.checkpoint_ref == "ckpt-step-1"
    assert paused.total_cost_units == 7
    assert paused.command_count == 1

    # Fresh non-expired session with old token still cannot dispatch before explicit re-auth handoff.
    with pytest.raises(AuthExpiredError):
        mgr.dispatch_command(
            run_id="run-exp",
            session=owner,
            idempotency_key="step-2",
            command_name="finetune",
            fencing_token=1,
            cost_units=3,
        )

    # Re-authenticated same agent resumes with strictly higher fencing token.
    reauthed = AgentSession(
        agent_id="agent-a",
        account_id="cloud-1",
        project_id=pid,
        permission_version=2,
        authenticated=True,
        account_expired=False,
    )
    resumed = mgr.handoff_run(
        run_id="run-exp",
        to_session=reauthed,
        expected_project_id=pid,
        reason="reauthenticated",
    )
    assert resumed.state is HandoffState.TRANSFERRED
    assert resumed.fencing_token == 2
    assert resumed.permission_version == 2
    assert resumed.total_cost_units == 7

    # Old token is permanently invalidated after resume.
    with pytest.raises(StaleFencingTokenError):
        mgr.dispatch_command(
            run_id="run-exp",
            session=reauthed,
            idempotency_key="step-2",
            command_name="finetune",
            fencing_token=1,
            cost_units=3,
        )

    after = mgr.dispatch_command(
        run_id="run-exp",
        session=reauthed,
        idempotency_key="step-2",
        command_name="finetune",
        fencing_token=2,
        cost_units=3,
    )
    assert after.total_cost_units == 10


def test_read_only_enforcement_and_cancel_state(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-ro")
    writer = AgentSession(agent_id="writer", account_id="acct-w", project_id=pid, capability_scope="read_write")
    reader = AgentSession(agent_id="reader", account_id="acct-r", project_id=pid, capability_scope="read_only")
    mgr = AgentHandoffManager(ws)

    with pytest.raises(ReadOnlySessionError):
        mgr.start_run(run_id="run-ro", session=reader)

    mgr.start_run(run_id="run-ro", session=writer)
    transferred = mgr.handoff_run(run_id="run-ro", to_session=reader, expected_project_id=pid)
    assert transferred.fencing_token == 2

    with pytest.raises(ReadOnlySessionError):
        mgr.dispatch_command(
            run_id="run-ro",
            session=reader,
            idempotency_key="mut-1",
            command_name="train",
            fencing_token=2,
            cost_units=1,
        )

    with pytest.raises(ReadOnlySessionError):
        mgr.pause_for_auth_expired(run_id="run-ro", session=reader, fencing_token=2)

    with pytest.raises(ReadOnlySessionError):
        mgr.cancel_run(run_id="run-ro", session=reader, fencing_token=2)

    summary = mgr.get_handoff_summary(run_id="run-ro", session=reader)
    assert summary.run_id == "run-ro"
    assert summary.active_agent_id == "reader"

    # Transfer back to writer and cancel; subsequent actions fail closed.
    back = mgr.handoff_run(run_id="run-ro", to_session=writer, expected_project_id=pid)
    cancelled = mgr.cancel_run(run_id="run-ro", session=writer, fencing_token=back.fencing_token)
    assert cancelled.state is HandoffState.CANCELLED

    with pytest.raises(InvalidHandoffStateError):
        mgr.dispatch_command(
            run_id="run-ro",
            session=writer,
            idempotency_key="after-cancel",
            command_name="train",
            fencing_token=cancelled.fencing_token,
        )
    with pytest.raises(InvalidHandoffStateError):
        mgr.handoff_run(run_id="run-ro", to_session=reader, expected_project_id=pid)


def test_truncation_memory_refs_and_zero_secret_leakage(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-mem")
    with BehaviorStore(ws) as store:
        case1 = store.capture("sensitive user prompt text", "bad")
        store.approve(case1.case_id, "private correction text")
        case2 = store.capture("another prompt", "bad")
        store.approve(case2.case_id)
        holdout = store.capture("secret holdout prompt", "bad", split="holdout")
        store.approve(holdout.case_id)

    svc = StudioService(ws)
    svc.runs_dir.mkdir(parents=True, exist_ok=True)
    rid = "ft-" + uuid4().hex
    stamp = "2026-12-06T00:00:00Z"
    svc._save_run(
        StudioRunRecord(
            rid,
            "finetune",
            "completed",
            "local",
            "private-base-model",
            "cpu",
            stamp,
            stamp,
            {"api_key": "PLACEHOLDER_NOT_REAL_SECRET"},
        )
    )
    (svc.runs_dir / "broken.json").write_text("not-json", encoding="utf-8")

    writer = AgentSession(agent_id="writer", account_id="acct-1", project_id=pid, permission_version=4)
    started = start_run(ws, run_id="run-mem", session=writer, memory_limit=1, max_items=1)
    assert started.permission_version == 4
    assert started.truncated is True
    assert started.truncation_reason is not None
    assert "project_memory_truncated" in started.truncation_reason
    assert started.skipped_items >= 1

    dispatch_command(
        ws,
        run_id="run-mem",
        session=writer,
        idempotency_key="cmd-1",
        command_name="step",
        fencing_token=1,
        cost_units=1,
        executor=lambda: {
            "artifact_id": "art-1",
            "api_key": "PLACEHOLDER_NOT_REAL_SECRET",
            "prompt": "raw chat transcript leak",
        },
    )
    dispatch_command(
        ws,
        run_id="run-mem",
        session=writer,
        idempotency_key="cmd-2",
        command_name="step",
        fencing_token=1,
        cost_units=2,
        checkpoint_ref="Authorization: Bearer fake-placeholder-token-value",
    )

    reader = AgentSession(agent_id="reader", account_id="acct-ro", project_id=pid, capability_scope="read_only")
    summary = get_handoff_summary(ws, run_id="run-mem", session=reader, memory_limit=1, max_items=1)
    dumped = json.dumps(summary.to_dict())
    ledger_raw = (ws / LEDGER_RELATIVE_PATH).read_text(encoding="utf-8")

    assert summary.command_count == 2
    assert len(summary.commands) == 1
    assert len(summary.history) == 1
    assert summary.truncated is True
    assert "commands_limit_exceeded" in (summary.truncation_reason or "")
    assert "project_memory_truncated" in (summary.truncation_reason or "")
    assert summary.skipped_items >= 2
    assert summary.memory_refs["runs"][0]["run_id"] == rid

    for forbidden in (
        "sensitive user prompt text",
        "private correction text",
        "secret holdout prompt",
        holdout.case_id,
        "PLACEHOLDER_NOT_REAL_SECRET",
        "raw chat transcript leak",
        "fake-placeholder-token-value",
        "private-base-model",
        str(tmp_path),
    ):
        assert forbidden not in dumped
        assert forbidden not in ledger_raw


def test_cross_project_isolation_and_symlink_rejection(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-x")
    ws_b, pid_b = _make_project(tmp_path, "proj-y")

    session_a = AgentSession(agent_id="agent-a", account_id="acct-a", project_id=pid_a)
    session_b = AgentSession(agent_id="agent-b", account_id="acct-b", project_id=pid_b)

    start_run(ws_a, run_id="run-iso", session=session_a)

    # Project A session cannot target project B workspace or vice versa.
    with pytest.raises(ProjectGateError) as exc:
        handoff_run(
            ws_a,
            run_id="run-iso",
            to_session=session_b,
            expected_project_id=pid_a,
        )
    assert exc.value.code == "project_mismatch"

    with pytest.raises(ProjectGateError) as exc:
        get_handoff_summary(ws_b, run_id="run-iso", session=session_a)
    assert exc.value.code == "project_mismatch"

    # Copying project A's ledger into project B fails closed on project_id mismatch.
    (ws_b / LEDGER_RELATIVE_PATH).parent.mkdir(parents=True, exist_ok=True)
    (ws_b / LEDGER_RELATIVE_PATH).write_bytes(_ledger_bytes(ws_a))
    with pytest.raises(ProjectGateError) as exc:
        get_handoff_summary(ws_b, run_id="run-iso", session=session_b)
    assert exc.value.code == "project_mismatch"

    # Symlinked security directory is rejected.
    ws_c, pid_c = _make_project(tmp_path, "proj-link")
    session_c = AgentSession(agent_id="agent-c", account_id="acct-c", project_id=pid_c)
    try:
        (ws_c / "security").symlink_to(ws_a / "security", target_is_directory=True)
    except OSError:
        pytest.skip("Cannot create directory symlink on this platform")
    with pytest.raises(HandoffError) as exc_link:
        start_run(ws_c, run_id="run-link", session=session_c)
    assert exc_link.value.code == "unsafe_path"

    # Symlinked ledger file is also rejected.
    ws_d, pid_d = _make_project(tmp_path, "proj-file-link")
    session_d = AgentSession(agent_id="agent-d", account_id="acct-d", project_id=pid_d)
    (ws_d / "security").mkdir(parents=True, exist_ok=True)
    (ws_d / LEDGER_RELATIVE_PATH).symlink_to(ws_a / LEDGER_RELATIVE_PATH)
    with pytest.raises(HandoffError) as exc_file_link:
        start_run(ws_d, run_id="run-file-link", session=session_d)
    assert exc_file_link.value.code == "unsafe_path"
