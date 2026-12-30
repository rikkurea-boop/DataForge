"""Tests for DF-150: Full History & Fork operations with revert-vs-serve separation."""

from __future__ import annotations

from pathlib import Path

import pytest

from dataforge_workbench.labs import ModelGitStore
from dataforge_workbench.security.project_gate import ProjectGateError
from dataforge_workbench.state import create_project
from dataforge_workbench.studio.fork_history_ops import (
    ForkHistoryError,
    get_fencing_token,
    list_all_milestones,
    preview_milestone_diff,
    request_serve_milestone,
    resolve_model_git_db_path,
    revert_and_fork_branch,
)
from dataforge_workbench.studio.model_swap import compare_candidate_artifacts
from dataforge_workbench.studio.swap_evidence import SwapErrorCode


def _init_project(tmp_path: Path, name: str = "proj-a") -> tuple[Path, str]:
    ws = tmp_path / name
    ws.mkdir(parents=True, exist_ok=True)
    identity = create_project(ws, display_name=name)
    assert identity.project_id is not None
    return ws, identity.project_id


def _write_artifacts(root: Path) -> dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    base = root / "base.safetensors"
    base.write_bytes(b"BASE-WEIGHTS" * 64)
    dataset = root / "train.jsonl"
    dataset.write_bytes(b'{"prompt":"hi","completion":"xin chao"}\n')
    adapters: dict[str, Path] = {}
    for idx in range(1, 15):
        ad = root / f"adapter_m{idx}.safetensors"
        ad.write_bytes(f"ADAPTER-V{idx}".encode())
        adapters[f"m{idx}"] = ad
    return {"base": base, "dataset": dataset, **adapters}


def _save_milestone(
    store: ModelGitStore,
    project_id: str,
    branch_name: str,
    *,
    name: str,
    base: Path,
    dataset: Path,
    adapter: Path,
    config: dict,
    run_id: str,
    ds_version: str = "v1",
    eval_value: float | None = None,
    auto_create_branch: bool = False,
) -> dict:
    eval_ref = (
        {"metric_name": "bleu_general", "metric_value": eval_value, "split_name": "held_out"}
        if eval_value is not None
        else None
    )
    return store.save_checkpoint(
        project_id,
        branch_name,
        name=name,
        dataset={"name": "vi-legal", "version": ds_version, "split": "train", "path": str(dataset), "row_count": 50},
        base_model={"model_id": "qwen3-2b", "path": str(base)},
        adapter_path=adapter,
        config=config,
        run_id=run_id,
        environment={"device": "cpu", "python": "3.11"},
        eval_evidence_ref=eval_ref,
        auto_create_branch=auto_create_branch,
    )


def test_list_all_milestones_never_capped_at_eight_and_searchable(tmp_path: Path) -> None:
    ws, pid = _init_project(tmp_path, "proj-history")
    files = _write_artifacts(tmp_path / "files")
    db_path = resolve_model_git_db_path(ws)

    saved_ids: dict[str, str] = {}
    with ModelGitStore(db_path) as store:
        for i in range(1, 13):
            res = _save_milestone(
                store,
                pid,
                "main",
                name=f"M{i}",
                base=files["base"],
                dataset=files["dataset"],
                adapter=files[f"m{i}"],
                config={"lr": 1e-4 * i, "note": "best general checkpoint" if i == 2 else f"iter-{i}"},
                run_id=f"run-{i}",
                ds_version="v1" if i < 6 else "v2",
                eval_value=round(0.7 + i * 0.01, 3),
                auto_create_branch=(i == 1),
            )
            saved_ids[f"M{i}"] = res["checkpoint_id"]

    listing = list_all_milestones(ws, pid)
    assert listing["total"] == 12
    assert listing["returned"] == 12
    assert listing["truncated"] is False
    ids = {m["checkpoint_id"] for m in listing["milestones"]}
    assert saved_ids["M2"] in ids
    assert saved_ids["M12"] in ids

    by_note = list_all_milestones(ws, pid, query="best general")
    assert by_note["total"] == 1
    assert by_note["milestones"][0]["checkpoint_id"] == saved_ids["M2"]
    assert by_note["milestones"][0]["parent_checkpoint_id"] == saved_ids["M1"]
    assert "vi-legal@v1" in by_note["milestones"][0]["source_label"]

    by_name = list_all_milestones(ws, pid, query="M2")
    assert by_name["total"] == 1
    assert by_name["milestones"][0]["name"] == "M2"

    limited = list_all_milestones(ws, pid, limit=5)
    assert limited["total"] == 12
    assert limited["returned"] == 5
    assert limited["truncated"] is True


def test_fork_from_m2_preserves_main_at_m3_and_survives_reopen(tmp_path: Path) -> None:
    ws, pid = _init_project(tmp_path, "proj-fork")
    files = _write_artifacts(tmp_path / "files")
    db_path = resolve_model_git_db_path(ws)

    with ModelGitStore(db_path) as store:
        m1 = _save_milestone(
            store, pid, "main", name="M1", base=files["base"], dataset=files["dataset"],
            adapter=files["m1"], config={"lr": 1e-4}, run_id="run-1", eval_value=0.72,
            auto_create_branch=True,
        )
        m2 = _save_milestone(
            store, pid, "main", name="M2", base=files["base"], dataset=files["dataset"],
            adapter=files["m2"], config={"lr": 2e-4, "note": "stable baseline"}, run_id="run-2", eval_value=0.79,
        )
        m3 = _save_milestone(
            store, pid, "main", name="M3", base=files["base"], dataset=files["dataset"],
            adapter=files["m3"], config={"lr": 5e-4, "lora_r": 32}, run_id="run-3", ds_version="v2", eval_value=0.74,
        )

    # Preview read-only diff before acting
    diff = preview_milestone_diff(ws, pid, m2["checkpoint_id"], m3["checkpoint_id"])
    assert diff["read_only"] is True
    assert diff["serving_model_changed"] is False
    assert diff["dataset_changed"] is True
    assert diff["adapter_changed"] is True
    assert diff["ancestry_relation"] == "to_descends_from_from"
    assert diff["eval_delta"]["delta"] == pytest.approx(-0.05)
    assert "lora_r" in diff["config_added"]
    assert "lr" in diff["config_changed"]

    # Record M3 as currently serving via explicit serve action
    served_calls: list[str] = []
    serve_res = request_serve_milestone(
        ws,
        pid,
        m3["checkpoint_id"],
        confirmed=True,
        evidence_present=True,
        model_swap_callback=lambda ckpt: served_calls.append(ckpt["checkpoint_id"]),
    )
    assert serve_res["status"] == "served"
    assert serve_res["serving_model_changed"] is True
    assert served_calls == [m3["checkpoint_id"]]
    assert serve_res["weight_merge_triggered"] is False
    assert serve_res["github_push_triggered"] is False
    assert serve_res["cross_project_transfer"] is False

    token_before_fork = get_fencing_token(ws, pid)

    # Fork from M2 onto a side branch (never touches serving model!)
    fork_res = revert_and_fork_branch(
        ws,
        pid,
        m2["checkpoint_id"],
        "exp/from-m2",
        expected_fencing_token=token_before_fork,
        idempotency_key="fork-m2-key-1",
    )
    assert fork_res["status"] == "forked"
    assert fork_res["serving_model_changed"] is False
    assert fork_res["serving_checkpoint_id"] == m3["checkpoint_id"]
    assert fork_res["forked_from_checkpoint_id"] == m2["checkpoint_id"]
    assert fork_res["fencing_token"] == token_before_fork + 1

    # Idempotent replay with same key & original token succeeds without advancing token
    replay = revert_and_fork_branch(
        ws,
        pid,
        m2["checkpoint_id"],
        "exp/from-m2",
        expected_fencing_token=token_before_fork,
        idempotency_key="fork-m2-key-1",
    )
    assert replay["idempotent_replay"] is True
    assert replay["branch_id"] == fork_res["branch_id"]
    assert replay["serving_model_changed"] is False
    assert get_fencing_token(ws, pid) == token_before_fork + 1

    # Stale fencing token on a different mutation fails closed
    with pytest.raises(ForkHistoryError) as exc_info:
        revert_and_fork_branch(
            ws,
            pid,
            m1["checkpoint_id"],
            "exp/stale-late",
            expected_fencing_token=token_before_fork,
        )
    assert exc_info.value.reason == "stale_fencing_token"

    # Reused idempotency key with a different payload fails closed
    with pytest.raises(ForkHistoryError) as conflict_info:
        revert_and_fork_branch(
            ws,
            pid,
            m1["checkpoint_id"],
            "exp/different",
            idempotency_key="fork-m2-key-1",
        )
    assert conflict_info.value.reason == "idempotency_conflict"

    # Advance side branch M2 -> M4
    with ModelGitStore(db_path) as store:
        m4 = _save_milestone(
            store, pid, "exp/from-m2", name="M4", base=files["base"], dataset=files["dataset"],
            adapter=files["m4"], config={"lr": 1.5e-4, "note": "contract tuning"}, run_id="run-4", eval_value=0.84,
        )

    # Reopen store & re-query history: main stays at M3, fork at M4, M4 traces back to M2
    with ModelGitStore(db_path) as reopened:
        assert reopened.get_branch(pid, "main")["head_checkpoint_id"] == m3["checkpoint_id"]
        assert reopened.get_branch(pid, "exp/from-m2")["head_checkpoint_id"] == m4["checkpoint_id"]
        ancestry = [c["checkpoint_id"] for c in reopened.trace_checkpoint_ancestry(pid, m4["checkpoint_id"])]
        assert ancestry == [m4["checkpoint_id"], m2["checkpoint_id"], m1["checkpoint_id"]]

    after_listing = list_all_milestones(ws, pid, branch="exp/from-m2")
    assert [m["name"] for m in after_listing["milestones"]] == ["M4", "M2", "M1"]
    assert after_listing["serving_checkpoint_id"] == m3["checkpoint_id"]


def test_request_serve_milestone_cancel_and_missing_evidence_fail_closed(tmp_path: Path) -> None:
    ws, pid = _init_project(tmp_path, "proj-serve")
    files = _write_artifacts(tmp_path / "files")
    db_path = resolve_model_git_db_path(ws)

    with ModelGitStore(db_path) as store:
        m1 = _save_milestone(
            store, pid, "main", name="M1", base=files["base"], dataset=files["dataset"],
            adapter=files["m1"], config={"lr": 1e-4}, run_id="run-1", auto_create_branch=True,
        )
        m2 = _save_milestone(
            store, pid, "main", name="M2", base=files["base"], dataset=files["dataset"],
            adapter=files["m2"], config={"lr": 2e-4}, run_id="run-2",
        )

    calls: list[str] = []

    # Cancel -> zero swap
    cancelled = request_serve_milestone(
        ws,
        pid,
        m2["checkpoint_id"],
        confirmed=False,
        evidence_present=True,
        model_swap_callback=lambda ckpt: calls.append(ckpt["checkpoint_id"]),
    )
    assert cancelled["status"] == "cancelled"
    assert cancelled["serving_model_changed"] is False
    assert cancelled["reason"] == SwapErrorCode.CONFIRMATION_REQUIRED.value
    assert calls == []

    # Confirmed but missing evidence -> blocked, zero swap
    blocked = request_serve_milestone(
        ws,
        pid,
        m2["checkpoint_id"],
        confirmed=True,
        evidence_present=False,
        model_swap_callback=lambda ckpt: calls.append(ckpt["checkpoint_id"]),
    )
    assert blocked["status"] == "blocked"
    assert blocked["serving_model_changed"] is False
    assert blocked["reason"] == SwapErrorCode.EVIDENCE_MISSING.value
    assert calls == []

    # Regressed comparison evidence -> blocked via DF-127 _validate_swap_evidence
    sha_a = "a" * 64
    sha_b = "b" * 64
    eval_cfg = {"temp": 0.0}
    cases = [
        {
            "case_id": "c1",
            "split": "holdout",
            "prompt": "Say ok",
            "rubric": {
                "rubric_id": "holdout-1",
                "name": "holdout-1",
                "pass_threshold": 100,
                "rules": [{"rule_id": "0", "kind": "contains", "target": "ok"}],
            },
        },
        {
            "case_id": "c2",
            "split": "regression",
            "prompt": "Say hi",
            "rubric": {
                "rubric_id": "reg-1",
                "name": "reg-1",
                "pass_threshold": 100,
                "rules": [{"rule_id": "0", "kind": "contains", "target": "hi"}],
            },
        },
    ]
    regressed = compare_candidate_artifacts(
        {"sha256": sha_a, "eval_config": eval_cfg, "score_source": "live_eval", "outputs": {"c1": "ok", "c2": "hi"}},
        {"sha256": sha_b, "eval_config": eval_cfg, "score_source": "live_eval", "outputs": {"c1": "bad", "c2": "hi"}},
        cases,
        eval_cfg,
    )
    blocked_reg = request_serve_milestone(
        ws,
        pid,
        m2["checkpoint_id"],
        confirmed=True,
        evidence_present=True,
        active_sha256=sha_a,
        candidate_sha256=sha_b,
        comparison=regressed,
        model_swap_callback=lambda ckpt: calls.append(ckpt["checkpoint_id"]),
    )
    assert blocked_reg["status"] == "blocked"
    assert blocked_reg["serving_model_changed"] is False
    assert blocked_reg["reason"] == SwapErrorCode.COMPARISON_REJECTED.value
    assert calls == []

    # Also ensure serving checkpoint stays unset and no phantom change happened
    assert list_all_milestones(ws, pid)["serving_checkpoint_id"] is None

    # Callback crash -> fail closed
    failed = request_serve_milestone(
        ws,
        pid,
        m1["checkpoint_id"],
        confirmed=True,
        evidence_present=True,
        model_swap_callback=lambda _ckpt: (_ for _ in ()).throw(RuntimeError("load boom")),
    )
    assert failed["status"] == "failed"
    assert failed["reason"] == SwapErrorCode.LOAD_FAILED.value
    assert failed["serving_model_changed"] is False
    assert list_all_milestones(ws, pid)["serving_checkpoint_id"] is None


def test_cross_project_isolation_blocks_fork_diff_and_serve(tmp_path: Path) -> None:
    ws_a, pid_a = _init_project(tmp_path, "proj-alpha")
    ws_b, pid_b = _init_project(tmp_path, "proj-beta")
    files = _write_artifacts(tmp_path / "files")

    with ModelGitStore(resolve_model_git_db_path(ws_a)) as store_a:
        ckpt_a = _save_milestone(
            store_a, pid_a, "main", name="A1", base=files["base"], dataset=files["dataset"],
            adapter=files["m1"], config={"lr": 1e-4}, run_id="run-a1", auto_create_branch=True,
        )
    with ModelGitStore(resolve_model_git_db_path(ws_b)) as store_b:
        _save_milestone(
            store_b, pid_b, "main", name="B1", base=files["base"], dataset=files["dataset"],
            adapter=files["m2"], config={"lr": 2e-4}, run_id="run-b1", auto_create_branch=True,
        )

    # Wrong project_id against workspace A fails closed
    with pytest.raises(ProjectGateError):
        list_all_milestones(ws_a, pid_b)

    # Attempting to fork project A's checkpoint inside project B fails closed
    with pytest.raises(ForkHistoryError) as fork_exc:
        revert_and_fork_branch(ws_b, pid_b, ckpt_a["checkpoint_id"], "exp/sneaky")
    assert fork_exc.value.reason == "checkpoint_not_found"

    with pytest.raises(ForkHistoryError) as diff_exc:
        preview_milestone_diff(ws_b, pid_b, ckpt_a["checkpoint_id"], ckpt_a["checkpoint_id"])
    assert diff_exc.value.reason == "checkpoint_not_found"

    with pytest.raises(ForkHistoryError) as serve_exc:
        request_serve_milestone(
            ws_b, pid_b, ckpt_a["checkpoint_id"], confirmed=True, evidence_present=True
        )
    assert serve_exc.value.reason == "checkpoint_not_found"


def test_cli_fork_creates_visible_draft_and_rejects_stale_or_wrong_project(tmp_path, capsys):
    import json

    from dataforge_workbench.cli.main import main

    ws, pid = _init_project(tmp_path)
    files = _write_artifacts(tmp_path / "files")
    with ModelGitStore(resolve_model_git_db_path(ws)) as store:
        checkpoint = _save_milestone(
            store, pid, "main", name="M1", base=files["base"], dataset=files["dataset"],
            adapter=files["m1"], config={}, run_id="run-1", auto_create_branch=True,
        )["checkpoint_id"]

    def cli(operation, *args, project_id=pid, error=False):
        rc = main(["studio", operation, "--workspace", str(ws), "--project-id", project_id, "--json", *args])
        report = json.loads(capsys.readouterr().out)
        assert bool(rc) == error, report
        if not error:
            return report["data"]

    first = cli("fork-history")
    params = ["--checkpoint-id", checkpoint, "--fencing-token", str(first["fencing_token"]), "--new-branch-name"]
    cli("fork-branch", *params, "wrong", project_id="other", error=True)
    fork = cli("fork-branch", *params, "exp/from-m1")
    assert fork["serving_model_changed"] is False
    cli("fork-branch", *params, "stale", error=True)
    refreshed = cli("fork-history")
    assert refreshed["fencing_token"] == first["fencing_token"] + 1
    assert len(refreshed["milestones"]) == 2
    draft = next(item for item in refreshed["milestones"] if item["is_draft"])
    assert draft["checkpoint_id"] == fork["draft_checkpoint_id"]
    assert draft["parent_checkpoint_id"] == checkpoint
    assert draft["name"] == "exp/from-m1"


def test_history_rejects_linked_database(tmp_path):
    ws, pid = _init_project(tmp_path)
    target = tmp_path / "other.sqlite"
    target.touch()
    try:
        resolve_model_git_db_path(ws).symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ForkHistoryError, match="regular file"):
        list_all_milestones(ws, pid)
    assert target.read_bytes() == b""


def test_promotion_binds_report_to_model_and_session(tmp_path: Path) -> None:
    import hashlib
    import json
    import runpy

    from dataforge_workbench.studio.fork_history_ops import check_fork_promotion

    helpers = runpy.run_path(str(Path(__file__).with_name("test_df127_swap_evidence_binding.py")))
    ws, pid = _init_project(tmp_path)
    files = _write_artifacts(ws / "training")
    art = helpers["_make_artifacts"](ws)
    report = helpers["_make_comparison"](art["base_sha"], art["cand_sha"])
    raw = json.dumps(report).encode()
    art["ev_path"].write_bytes(raw)
    art["ev_sha"] = hashlib.sha256(raw).hexdigest()
    scope = helpers["_make_scope"](art, sample_count=report["summary"]["holdout_total"])
    with ModelGitStore(resolve_model_git_db_path(ws)) as store:
        item = store.save_checkpoint(
            pid, "main", dataset={"name": "test", "split":"train", "version": "v1", "path": str(files["dataset"])},
            base_model=art["cand_path"], config={}, auto_create_branch=True,
            eval_evidence_ref={"verification_scope": scope, "snapshot_id": "e" * 64},
        )
    key = item["checkpoint_id"]
    args = {"active_sha256": art["base_sha"], "fencing_token": 0, "confirmed": True}
    checked = check_fork_promotion(ws, pid, key, **args)
    assert checked["candidate_sha256"] == art["cand_sha"]
    assert list_all_milestones(ws, pid)["serving_checkpoint_id"] is None
    for invalid in [{"confirmed": False}, {"fencing_token": 1}, {"active_sha256": art["cand_sha"]}]:
        with pytest.raises(ForkHistoryError):
            check_fork_promotion(ws, pid, key, **(args | invalid))
    art["ev_path"].write_text("{}")
    with pytest.raises(ForkHistoryError, match="Report changed"):
        check_fork_promotion(ws, pid, key, **args)
