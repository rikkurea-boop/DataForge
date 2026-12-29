from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state import create_project
from dataforge_workbench.studio.idle_research import (
    IDLE_RESEARCH_CONFIG_VERSION,
    IDLE_RESEARCH_DIR_PARTS,
    IDLE_RESEARCH_SCHEMA_VERSION,
    HumanOptInApproval,
    IdleJobNotAllowedError,
    IdleJobSpec,
    IdleResearchConfig,
    IdleResearchScheduler,
    InvalidSchedulerTransitionError,
    OptInRequiredError,
    SchedulerState,
    SystemTelemetry,
    YieldReason,
    YieldTimeoutError,
    evaluate_telemetry_eligibility,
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


def _human_approval(approver_id: str = "operator-1", *, confirm: bool = True) -> HumanOptInApproval:
    return HumanOptInApproval(
        actor_kind="human",
        approver_id=approver_id,
        require_confirm=confirm,
        reason="approved idle research test",
    )


def _now_iso(now: datetime | None = None) -> str:
    dt = now or datetime.now(UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _healthy_telemetry(**overrides: object) -> SystemTelemetry:
    params: dict[str, object] = {
        "user_idle_seconds": 600.0,
        "gpu_utilization_pct": 5.0,
        "gpu_vram_free_mb": 8192,
        "on_ac_power": True,
        "battery_pct": 95.0,
        "observed_at": _now_iso(),
        "supports_preemption": True,
    }
    params.update(overrides)
    return SystemTelemetry(**params)  # type: ignore[arg-type]


def _job_spec(job_id: str = "job-1", job_kind: str = "eval_sweep", **overrides: object) -> IdleJobSpec:
    params: dict[str, object] = {
        "job_id": job_id,
        "job_kind": job_kind,
        "supports_preemption": True,
    }
    params.update(overrides)
    return IdleJobSpec(**params)  # type: ignore[arg-type]


def test_default_off_fresh_install_and_restart_create_zero_jobs(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-fresh", "Fresh Project")

    assert IdleResearchConfig().enabled is False

    # Uninitialized load returns disabled with zero jobs.
    uninit = IdleResearchScheduler.load(ws, project_id=pid)
    assert uninit.enabled is False
    assert uninit.state == SchedulerState.DISABLED
    assert uninit.jobs_created == 0
    assert uninit.jobs_completed == 0

    # Explicit create defaults to OFF.
    sched = IdleResearchScheduler.create(ws, project_id=pid)
    assert sched.enabled is False
    assert sched.state == SchedulerState.DISABLED
    assert sched.jobs_created == 0
    assert sched.state_path.exists()

    # Refuses job dispatch even with healthy telemetry.
    res = sched.try_start_job(_job_spec(), _healthy_telemetry())
    assert res.started is False
    assert res.reason == YieldReason.DISABLED_MID_SESSION
    assert res.manual_jobs_unaffected is True
    assert sched.jobs_created == 0

    # Restart sees exact disabled state and zero jobs.
    reloaded = IdleResearchScheduler.load(ws, project_id=pid)
    assert reloaded.enabled is False
    assert reloaded.state == SchedulerState.DISABLED
    assert reloaded.jobs_created == 0
    assert reloaded.jobs_completed == 0
    assert reloaded.check_manual_job_allowed("manual-01")["allowed"] is True


def test_legacy_config_migration_never_flips_enabled_to_true(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-migrate", "Legacy Project")
    state_dir = ws.joinpath(*IDLE_RESEARCH_DIR_PARTS)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / f"{pid}.json"

    # Legacy payload missing enabled and config_version, plus stale active state.
    legacy_payload = {
        "schema_version": IDLE_RESEARCH_SCHEMA_VERSION,
        "project_id": pid,
        "state": "IDLE_WAITING",
        "config": {
            "min_idle_seconds": 180.0,
        },
        "jobs_created": 0,
        "jobs_completed": 0,
    }
    state_file.write_text(json.dumps(legacy_payload), encoding="utf-8")

    loaded = IdleResearchScheduler.load(ws, project_id=pid)
    assert loaded.enabled is False
    assert loaded.state == SchedulerState.DISABLED
    assert loaded.config.config_version == IDLE_RESEARCH_CONFIG_VERSION
    assert loaded.config.min_idle_seconds == 180.0
    assert loaded.jobs_created == 0
    assert len(loaded.migration_history) == 1
    assert loaded.migration_history[0].action == "migrated_config"
    assert "enabled=False" in loaded.migration_history[0].reason

    # Non-bool truthy enabled value must also coerce fail-closed to False.
    legacy_payload["config"] = {"enabled": "true"}
    state_file.write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded2 = IdleResearchScheduler.load(ws, project_id=pid)
    assert loaded2.enabled is False
    assert loaded2.state == SchedulerState.DISABLED
    assert loaded2.jobs_created == 0


@pytest.mark.parametrize(
    "bad_content",
    [
        "{not-valid-json",
        "",
        "[]",
        '{"project_id": "placeholder", "config": {"min_idle_seconds": NaN}}',
        '{"schema_version": "dataforge.studio.idle_research.v1", "config": {"min_idle_seconds": -5}}',
        '{"schema_version": "dataforge.studio.idle_research.v1", "yield_timed_out": "yes"}',
    ],
)
def test_corrupted_config_fails_closed_to_off(tmp_path: Path, bad_content: str) -> None:
    ws, pid = _make_project(tmp_path, "proj-corrupt", "Corrupt Project")
    state_dir = ws.joinpath(*IDLE_RESEARCH_DIR_PARTS)
    state_dir.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / f"{pid}.json"
    state_file.write_text(bad_content.replace("placeholder", pid), encoding="utf-8")

    loaded = IdleResearchScheduler.load(ws, project_id=pid)
    assert loaded.enabled is False
    assert loaded.state == SchedulerState.DISABLED
    assert loaded.corrupted_config_detected is True
    assert loaded.jobs_created == 0
    assert loaded.migration_history[0].action == "corrupted_config_failed_closed"

    res = loaded.try_start_job(_job_spec(), _healthy_telemetry())
    assert res.started is False
    assert loaded.jobs_created == 0
    assert loaded.check_manual_job_allowed("manual-safe")["allowed"] is True


@pytest.mark.parametrize(
    "actor_kind,approver_id,require_confirm",
    [
        ("mcp", "mcp-client", True),
        ("agent", "agent-01", True),
        ("subagent", "sub-01", True),
        ("bot", "bot-01", True),
        ("auto", "auto-01", True),
        ("system", "sys-01", True),
        ("scheduler", "sched-01", True),
        ("", "operator-1", True),
        ("human", "", True),
        ("human", "   ", True),
        ("human", "operator-1", False),
    ],
)
def test_enabling_requires_explicit_confirmed_human_opt_in(
    tmp_path: Path,
    actor_kind: str,
    approver_id: str,
    require_confirm: bool,
) -> None:
    ws, pid = _make_project(tmp_path, "proj-optin", "OptIn Project")
    sched = IdleResearchScheduler.create(ws, project_id=pid)

    bad_approval = HumanOptInApproval(
        actor_kind=actor_kind,
        approver_id=approver_id,
        require_confirm=require_confirm,
        reason="attempt",
    )
    with pytest.raises(OptInRequiredError):
        sched.enable(bad_approval)

    assert sched.enabled is False
    assert sched.state == SchedulerState.DISABLED
    assert sched.jobs_created == 0


def test_create_enabled_without_approval_fails_closed(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-create-on", "Create Enabled")
    with pytest.raises(OptInRequiredError):
        IdleResearchScheduler.create(
            ws,
            project_id=pid,
            config=IdleResearchConfig(enabled=True),
        )
    assert not ws.joinpath(*IDLE_RESEARCH_DIR_PARTS, f"{pid}.json").exists()

    sched = IdleResearchScheduler.create(
        ws,
        project_id=pid,
        config=IdleResearchConfig(enabled=True),
        approval=_human_approval(),
    )
    assert sched.enabled is True
    assert sched.state == SchedulerState.IDLE_WAITING
    assert sched.jobs_created == 0


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("user_idle_seconds", None),
        ("user_idle_seconds", math.nan),
        ("user_idle_seconds", math.inf),
        ("user_idle_seconds", -1.0),
        ("user_idle_seconds", True),
        ("gpu_utilization_pct", None),
        ("gpu_utilization_pct", math.nan),
        ("gpu_utilization_pct", 101.0),
        ("gpu_utilization_pct", -0.5),
        ("gpu_vram_free_mb", None),
        ("gpu_vram_free_mb", -1),
        ("gpu_vram_free_mb", True),
        ("on_ac_power", None),
        ("battery_pct", None),
        ("battery_pct", math.nan),
        ("battery_pct", 150.0),
        ("observed_at", None),
        ("observed_at", "not-a-timestamp"),
        ("observed_at", "2026-01-01T00:00:00"),  # naive timestamp
    ],
)
def test_preflight_rejects_missing_or_invalid_telemetry(
    field_name: str,
    bad_value: object,
) -> None:
    cfg = IdleResearchConfig(enabled=True)
    telemetry = _healthy_telemetry(**{field_name: bad_value})
    res = evaluate_telemetry_eligibility(cfg, telemetry)
    assert res.eligible is False
    assert res.reason == YieldReason.MISSING_TELEMETRY
    assert res.manual_jobs_unaffected is True


def test_preflight_rejects_stale_future_non_preemptible_power_idle_and_gpu() -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    cfg = IdleResearchConfig(
        enabled=True,
        min_idle_seconds=300.0,
        max_gpu_utilization_pct=15.0,
        min_gpu_vram_free_mb=2048,
        require_ac_power=True,
        min_battery_pct=30.0,
        max_telemetry_age_seconds=30.0,
    )

    # Stale telemetry
    stale = _healthy_telemetry(observed_at=_now_iso(now - timedelta(seconds=31)))
    assert evaluate_telemetry_eligibility(cfg, stale, now=now).reason == YieldReason.MISSING_TELEMETRY

    # Future skew beyond tolerance
    future = _healthy_telemetry(observed_at=_now_iso(now + timedelta(seconds=10)))
    assert evaluate_telemetry_eligibility(cfg, future, now=now).reason == YieldReason.MISSING_TELEMETRY

    # Non-preemptible job/telemetry
    non_pre = _healthy_telemetry(observed_at=_now_iso(now), supports_preemption=False)
    assert evaluate_telemetry_eligibility(cfg, non_pre, now=now).reason == YieldReason.NON_PREEMPTIBLE_JOB
    assert (
        evaluate_telemetry_eligibility(
            cfg,
            _healthy_telemetry(observed_at=_now_iso(now)),
            job_supports_preemption=False,
            now=now,
        ).reason
        == YieldReason.NON_PREEMPTIBLE_JOB
    )

    # Low battery (even on AC and off AC)
    low_batt = _healthy_telemetry(observed_at=_now_iso(now), battery_pct=20.0, on_ac_power=False)
    assert evaluate_telemetry_eligibility(cfg, low_batt, now=now).reason == YieldReason.LOW_BATTERY
    low_batt_ac = _healthy_telemetry(observed_at=_now_iso(now), battery_pct=10.0, on_ac_power=True)
    assert evaluate_telemetry_eligibility(cfg, low_batt_ac, now=now).reason == YieldReason.LOW_BATTERY

    # On battery when AC required
    on_batt = _healthy_telemetry(observed_at=_now_iso(now), battery_pct=80.0, on_ac_power=False)
    assert evaluate_telemetry_eligibility(cfg, on_batt, now=now).reason == YieldReason.ON_BATTERY

    # Allowed on battery when AC not required and battery sufficient
    cfg_batt_ok = IdleResearchConfig(enabled=True, require_ac_power=False, min_battery_pct=30.0)
    assert evaluate_telemetry_eligibility(cfg_batt_ok, on_batt, now=now).eligible is True

    # User active vs returned
    user_active = _healthy_telemetry(observed_at=_now_iso(now), user_idle_seconds=60.0)
    assert evaluate_telemetry_eligibility(cfg, user_active, now=now).reason == YieldReason.USER_ACTIVE
    assert (
        evaluate_telemetry_eligibility(cfg, user_active, for_active_job=True, now=now).reason
        == YieldReason.USER_RETURNED
    )

    # GPU busy by utilization and by free VRAM
    gpu_util = _healthy_telemetry(observed_at=_now_iso(now), gpu_utilization_pct=40.0)
    assert evaluate_telemetry_eligibility(cfg, gpu_util, now=now).reason == YieldReason.GPU_BUSY
    gpu_vram = _healthy_telemetry(observed_at=_now_iso(now), gpu_vram_free_mb=1024)
    assert evaluate_telemetry_eligibility(cfg, gpu_vram, now=now).reason == YieldReason.GPU_BUSY


@pytest.mark.parametrize(
    "case,telemetry_override,expected_reason,expected_state,disable_requested,elapsed_seconds",
    [
        ("user_returned", {"user_idle_seconds": 5.0}, YieldReason.USER_RETURNED, SchedulerState.PAUSED_YIELDED, False, None),
        ("disabled_mid_session", {}, YieldReason.DISABLED_MID_SESSION, SchedulerState.STOPPED_BY_USER, True, None),
        ("low_battery", {"battery_pct": 12.0, "on_ac_power": False}, YieldReason.LOW_BATTERY, SchedulerState.PAUSED_YIELDED, False, None),
        ("on_battery", {"battery_pct": 85.0, "on_ac_power": False}, YieldReason.ON_BATTERY, SchedulerState.PAUSED_YIELDED, False, None),
        ("missing_telemetry", {"gpu_utilization_pct": None}, YieldReason.MISSING_TELEMETRY, SchedulerState.PAUSED_YIELDED, False, None),
        ("gpu_busy", {"gpu_utilization_pct": 75.0}, YieldReason.GPU_BUSY, SchedulerState.PAUSED_YIELDED, False, None),
        ("wall_time", {}, YieldReason.WALL_TIME_EXCEEDED, SchedulerState.PAUSED_YIELDED, False, 300.0),
    ],
)
def test_measured_gpu_yield_for_all_reasons(
    tmp_path: Path,
    case: str,
    telemetry_override: dict[str, object],
    expected_reason: YieldReason,
    expected_state: SchedulerState,
    disable_requested: bool,
    elapsed_seconds: float | None,
) -> None:
    ws, pid = _make_project(tmp_path, f"proj-yield-{case}", f"Yield {case}")
    sched = IdleResearchScheduler.create(
        ws,
        project_id=pid,
        config=IdleResearchConfig(enabled=True, max_job_wall_seconds=120.0),
        approval=_human_approval(),
    )
    started = sched.try_start_job(_job_spec(f"job-{case}"), _healthy_telemetry())
    assert started.started is True
    assert sched.state == SchedulerState.RUNNING_PREEMPTIBLE
    assert sched.jobs_created == 1

    # Manual jobs are never blocked while an idle job runs.
    manual = sched.check_manual_job_allowed("manual-urgent")
    assert manual["allowed"] is True
    assert manual["delayed"] is False
    assert manual["manual_jobs_unaffected"] is True

    preempt_calls = 0

    def _preempt() -> None:
        nonlocal preempt_calls
        preempt_calls += 1
        time.sleep(0.005)

    result = sched.check_and_yield(
        _healthy_telemetry(**telemetry_override),
        preempt_callback=_preempt,
        disable_requested=disable_requested,
        elapsed_seconds=elapsed_seconds,
    )
    assert result.yielded is True
    assert result.reason == expected_reason
    assert result.state == expected_state
    assert result.yield_timed_out is False
    assert preempt_calls == 1
    assert result.yield_event is not None
    assert result.yield_event.yield_latency_ms >= 4.0
    assert result.yield_event.preempt_succeeded is True
    assert result.yield_event.previous_state == SchedulerState.RUNNING_PREEMPTIBLE
    assert result.yield_event.next_state == expected_state
    assert result.manual_jobs_unaffected is True

    reloaded = IdleResearchScheduler.load(ws, project_id=pid)
    assert reloaded.state == expected_state
    assert reloaded.active_job is None
    assert len(reloaded.yield_events) == 1
    assert reloaded.yield_events[0].reason == expected_reason
    if disable_requested:
        assert reloaded.enabled is False


def test_disable_method_preempts_active_job_and_blocks_restart(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-disable", "Disable Project")
    sched = IdleResearchScheduler.create(
        ws,
        project_id=pid,
        config=IdleResearchConfig(enabled=True),
        approval=_human_approval(),
    )
    assert sched.try_start_job(_job_spec(), _healthy_telemetry()).started is True

    preempted = False

    def _cb() -> None:
        nonlocal preempted
        preempted = True

    res = sched.disable(preempt_callback=_cb, reason="user toggled off")
    assert preempted is True
    assert res.yielded is True
    assert res.reason == YieldReason.DISABLED_MID_SESSION
    assert sched.state == SchedulerState.STOPPED_BY_USER
    assert sched.enabled is False

    # Cannot start new job after disable.
    blocked = sched.try_start_job(_job_spec("job-2"), _healthy_telemetry())
    assert blocked.started is False
    assert sched.jobs_created == 1


def test_yield_timeout_and_callback_error_lock_scheduler_until_human_reset(tmp_path: Path) -> None:
    ws, pid = _make_project(tmp_path, "proj-timeout", "Timeout Project")
    sched = IdleResearchScheduler.create(
        ws,
        project_id=pid,
        config=IdleResearchConfig(enabled=True, preempt_budget_ms=5.0),
        approval=_human_approval(),
    )
    assert sched.try_start_job(_job_spec("job-slow"), _healthy_telemetry()).started is True

    def _slow_preempt() -> None:
        time.sleep(0.025)

    res = sched.check_and_yield(
        _healthy_telemetry(user_idle_seconds=1.0),
        preempt_callback=_slow_preempt,
    )
    assert res.yielded is True
    assert res.yield_timed_out is True
    assert sched.yield_timed_out is True
    assert res.yield_event is not None
    assert res.yield_event.error is not None

    # Refuses further scheduling and persists lock across reload.
    reloaded = IdleResearchScheduler.load(ws, project_id=pid)
    assert reloaded.yield_timed_out is True
    blocked = reloaded.try_start_job(_job_spec("job-after"), _healthy_telemetry())
    assert blocked.started is False
    assert reloaded.jobs_created == 1

    # Enabling without clearing timeout fails closed.
    with pytest.raises(YieldTimeoutError):
        reloaded.enable(_human_approval())

    # Non-human reset rejected.
    with pytest.raises(OptInRequiredError):
        reloaded.reset_yield_timeout(
            HumanOptInApproval(actor_kind="agent", approver_id="bot", require_confirm=True)
        )

    # Human reset unlocks scheduling.
    assert reloaded.reset_yield_timeout(_human_approval()) == SchedulerState.IDLE_WAITING
    assert reloaded.yield_timed_out is False
    assert reloaded.try_start_job(_job_spec("job-recovered"), _healthy_telemetry()).started is True

    # Callback exception also locks scheduler.
    def _boom() -> None:
        raise RuntimeError("cuda teardown failure")

    err_res = reloaded.check_and_yield(
        _healthy_telemetry(gpu_utilization_pct=99.0),
        preempt_callback=_boom,
    )
    assert err_res.yield_timed_out is True
    assert err_res.yield_event is not None
    assert err_res.yield_event.preempt_succeeded is False
    assert "cuda teardown failure" in (err_res.yield_event.error or "")


def test_allowlist_completion_transitions_isolation_and_symlink_rejection(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-a", "Project A")
    ws_b, pid_b = _make_project(tmp_path, "proj-b", "Project B")

    sched = IdleResearchScheduler.create(
        ws_a,
        project_id=pid_a,
        config=IdleResearchConfig(enabled=True),
        approval=_human_approval(),
    )

    # Disallowed job kind rejected without incrementing jobs_created.
    with pytest.raises(IdleJobNotAllowedError):
        sched.try_start_job(_job_spec("job-bad", job_kind="arbitrary_shell"), _healthy_telemetry())
    assert sched.jobs_created == 0

    # Normal start and complete lifecycle.
    assert sched.try_start_job(_job_spec("job-ok", job_kind="eval_sweep"), _healthy_telemetry()).started is True
    with pytest.raises(InvalidSchedulerTransitionError):
        sched.try_start_job(_job_spec("job-dup", job_kind="eval_sweep"), _healthy_telemetry())

    assert sched.complete_active_job("job-ok") == SchedulerState.IDLE_WAITING
    assert sched.jobs_created == 1
    assert sched.jobs_completed == 1
    assert sched.job_history[0]["status"] == "completed"

    with pytest.raises(InvalidSchedulerTransitionError):
        sched.complete_active_job("job-ok")

    # Cross-project access fails closed.
    with pytest.raises(ProjectGateError):
        IdleResearchScheduler.load(ws_a, project_id=pid_b)
    with pytest.raises(ProjectGateError):
        IdleResearchScheduler.load(ws_b, project_id=pid_a)

    # Tampered project_id in JSON fails closed with ProjectGateError.
    tampered_path = ws_b.joinpath(*IDLE_RESEARCH_DIR_PARTS, f"{pid_b}.json")
    tampered_path.parent.mkdir(parents=True, exist_ok=True)
    tampered_path.write_text(json.dumps({"project_id": pid_a, "config": {}}), encoding="utf-8")
    with pytest.raises(ProjectGateError):
        IdleResearchScheduler.load(ws_b, project_id=pid_b)

    # Symlink at state path is rejected.
    target_file = tmp_path / "external.json"
    target_file.write_text("{}", encoding="utf-8")
    tampered_path.unlink()
    tampered_path.symlink_to(target_file)
    with pytest.raises(ValueError, match="Symlinks"):
        IdleResearchScheduler.load(ws_b, project_id=pid_b)
