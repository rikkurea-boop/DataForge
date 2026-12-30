from __future__ import annotations

import hashlib
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.protocol import parse_request
from dataforge_workbench.security.project_gate import (
    ProjectGateError,
    SessionToken,
    assert_session_current,
    link_project_model_ref,
    list_project_model_refs,
    project_private_output_dir,
    unlink_project_model_ref,
    verify_project_target,
)
from dataforge_workbench.state import create_project, inspect_project_identity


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


def _req(method: str, payload: dict[str, Any]):
    raw = json.dumps(
        {
            "protocol": "dataforge.desktop.v1",
            "type": "request",
            "id": str(uuid.uuid4()),
            "method": method,
            "payload": payload,
        }
    ).encode("utf-8")
    return parse_request(raw)


def _snapshot_sqlite_bytes(ws: Path) -> bytes:
    return (ws / "state" / "dataforge.sqlite").read_bytes()


def test_verify_project_target_fail_closed_codes(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-a", "Project Alpha")
    ws_b, pid_b = _make_project(tmp_path, "proj-b", "Project Beta")

    # Missing / empty workspace -> project_required
    for bad in (None, "", "   ", tmp_path / "does-not-exist"):
        with pytest.raises(ProjectGateError) as exc:
            verify_project_target(bad, expected_project_id=pid_a, require_expected=True)
        assert exc.value.code == "project_required"

    # Symlink workspace -> project_required
    link_ws = tmp_path / "link-ws"
    link_ws.symlink_to(ws_a, target_is_directory=True)
    with pytest.raises(ProjectGateError) as exc:
        verify_project_target(link_ws, expected_project_id=pid_a, require_expected=True)
    assert exc.value.code == "project_required"

    # Missing expected_project_id when required -> project_required
    with pytest.raises(ProjectGateError) as exc:
        verify_project_target(ws_a, expected_project_id=None, require_expected=True)
    assert exc.value.code == "project_required"

    # Unpersisted legacy workspace -> project_required (when no expected id) / project_mismatch (when expected id)
    legacy = tmp_path / "legacy-ws"
    legacy.mkdir()
    init_workspace(legacy, persist_identity=False)
    with pytest.raises(ProjectGateError) as exc:
        verify_project_target(legacy, require_persisted_identity=True)
    assert exc.value.code == "project_required"
    with pytest.raises(ProjectGateError) as exc:
        verify_project_target(legacy, expected_project_id=pid_a)
    assert exc.value.code == "project_mismatch"

    # Mismatched project_id (authorized A, target B) -> project_mismatch
    with pytest.raises(ProjectGateError) as exc:
        verify_project_target(ws_b, expected_project_id=pid_a, require_expected=True)
    assert exc.value.code == "project_mismatch"
    wire = exc.value.to_wire_dict()
    assert wire["code"] == "project_mismatch"
    assert wire["expected_project_id"] == pid_a
    assert wire["actual_project_id"] == pid_b
    assert str(tmp_path) not in json.dumps(wire)

    # Stale session generation -> stale_session
    with pytest.raises(ProjectGateError) as exc:
        verify_project_target(
            ws_a,
            expected_project_id=pid_a,
            expected_generation=1,
            actual_generation=2,
        )
    assert exc.value.code == "stale_session"

    # Matching target and generation succeeds
    ident = verify_project_target(
        ws_a,
        expected_project_id=pid_a,
        require_expected=True,
        expected_generation=2,
        actual_generation=2,
        require_persisted_identity=True,
    )
    assert ident.project_id == pid_a
    assert ident.display_name == "Project Alpha"


def test_desktop_adapter_dispatch_for_project_enforces_target_at_write_boundary(
    tmp_path: Path,
) -> None:
    ws_a, pid_a = _make_project(tmp_path, "ws-a", "Alpha")
    ws_b, _pid_b = _make_project(tmp_path, "ws-b", "Beta")
    source_file = tmp_path / "sample.txt"
    source_file.write_text("hello world from alpha\n", encoding="utf-8")

    adapter = DesktopAdapter(start_workers=False)
    adapter.bind_project_session(pid_a, generation=1)

    # Global methods still work without any project selected.
    assert adapter.dispatch_for_project(_req("health.ping", {}), expected_project_id=None)["state"] == "healthy"

    before_b = _snapshot_sqlite_bytes(ws_b)

    # Missing expected_project_id on write fails closed with project_required.
    with pytest.raises(ProjectGateError) as exc:
        adapter.dispatch_for_project(
            _req("source.ingest_file", {"workspace": str(ws_b), "source": str(source_file)}),
            expected_project_id=None,
        )
    assert exc.value.code == "project_required"
    assert _snapshot_sqlite_bytes(ws_b) == before_b

    # Mismatched expected_project_id (A claiming B) fails closed before touching B's SQLite/artifacts.
    with pytest.raises(ProjectGateError) as exc:
        adapter.dispatch_for_project(
            _req("source.ingest_file", {"workspace": str(ws_b), "source": str(source_file)}),
            expected_project_id=pid_a,
            expected_generation=1,
        )
    assert exc.value.code == "project_mismatch"
    assert _snapshot_sqlite_bytes(ws_b) == before_b

    # Stale generation fails closed even when project_id matches A.
    adapter.bind_project_session(pid_a, generation=3)
    with pytest.raises(ProjectGateError) as exc:
        adapter.dispatch_for_project(
            _req("source.ingest_file", {"workspace": str(ws_a), "source": str(source_file)}),
            expected_project_id=pid_a,
            expected_generation=1,
        )
    assert exc.value.code == "stale_session"

    # Matching target and generation succeeds and writes only to A.
    res = adapter.dispatch_for_project(
        _req("source.ingest_file", {"workspace": str(ws_a), "source": str(source_file)}),
        expected_project_id=pid_a,
        expected_generation=3,
    )
    assert res["materialization_id"]
    assert _snapshot_sqlite_bytes(ws_b) == before_b


def test_shared_base_model_readonly_refs_private_outputs_and_safe_unlink(
    tmp_path: Path,
) -> None:
    ws_a, pid_a = _make_project(tmp_path, "proj-model-a", "Model A")
    ws_b, pid_b = _make_project(tmp_path, "proj-model-b", "Model B")
    shared_dir = tmp_path / "shared-models"
    shared_dir.mkdir()
    base_model = shared_dir / "qwen-base.gguf"
    original_bytes = b"GGUF-READONLY-BASE-WEIGHTS"
    base_model.write_bytes(original_bytes)
    original_hash = hashlib.sha256(original_bytes).hexdigest()

    # Both projects link the same base model read-only (no duplicate copy or mutation).
    ref_a = link_project_model_ref(ws_a, base_model, expected_project_id=pid_a, ref_id="base-qwen")
    ref_b = link_project_model_ref(ws_b, base_model, expected_project_id=pid_b, ref_id="base-qwen")
    assert ref_a.access == "read_only" and ref_a.shared is True
    assert ref_b.access == "read_only" and ref_b.shared is True
    assert ref_a.model_path == ref_b.model_path

    # Wrong project_id cannot link/list/unlink B's refs.
    with pytest.raises(ProjectGateError) as exc:
        list_project_model_refs(ws_b, expected_project_id=pid_a)
    assert exc.value.code == "project_mismatch"

    # Project-private fine-tuned output dirs stay isolated.
    out_a = project_private_output_dir(ws_a, expected_project_id=pid_a, run_id="run-1", create=True)
    out_b = project_private_output_dir(ws_b, expected_project_id=pid_b, run_id="run-1", create=True)
    assert out_a != out_b
    assert pid_a in out_a.parts and ws_a.resolve() in out_a.parents
    assert pid_b in out_b.parts and ws_b.resolve() in out_b.parents
    (out_a / "adapter.safetensors").write_bytes(b"alpha-adapter")
    assert not (out_b / "adapter.safetensors").exists()

    # Unlinking in A removes A's ref only; B's ref and shared base model remain intact!
    assert unlink_project_model_ref(ws_a, expected_project_id=pid_a, ref_id="base-qwen") is True
    assert list_project_model_refs(ws_a, expected_project_id=pid_a) == []
    b_refs = list_project_model_refs(ws_b, expected_project_id=pid_b)
    assert len(b_refs) == 1 and b_refs[0]["ref_id"] == "base-qwen"
    assert base_model.exists()
    assert hashlib.sha256(base_model.read_bytes()).hexdigest() == original_hash
    # Unlinking again is idempotent and returns False.
    assert unlink_project_model_ref(ws_a, expected_project_id=pid_a, ref_id="base-qwen") is False


def test_mandatory_a_to_b_to_a_isolation_python(tmp_path: Path) -> None:
    ws_a, pid_a = _make_project(tmp_path, "iso-a", "Project A")
    ws_b, pid_b = _make_project(tmp_path, "iso-b", "Project B")
    src_a = tmp_path / "alpha.txt"
    src_b = tmp_path / "beta.txt"
    src_a.write_text("alpha-only payload\n", encoding="utf-8")
    src_b.write_text("beta-only payload\n", encoding="utf-8")

    # Shared UI/session state model simulating active screen state.
    state_lock = threading.Lock()
    active_state: dict[str, Any] = {
        "project_id": pid_a,
        "generation": 1,
        "items": [],
        "error": None,
    }
    project_logs: dict[str, list[str]] = {pid_a: [], pid_b: []}
    adapter = DesktopAdapter(start_workers=False)

    def _switch(project_id: str) -> int:
        with state_lock:
            active_state["generation"] += 1
            active_state["project_id"] = project_id
            active_state["items"] = []
            active_state["error"] = None
            return int(active_state["generation"])

    def _commit_if_current(token: SessionToken, *, item: str | None = None, err: str | None = None) -> bool:
        with state_lock:
            try:
                assert_session_current(
                    token,
                    current_project_id=active_state["project_id"],
                    current_generation=active_state["generation"],
                )
            except ProjectGateError:
                return False
            if item is not None:
                active_state["items"].append(item)
            if err is not None:
                active_state["error"] = err
            return True

    # 1. Start A's request under (pid_a, gen=1), switch to B (gen=2) while A is in flight.
    tok_a1 = SessionToken(project_id=pid_a, generation=1)
    a_started = threading.Event()
    release_a = threading.Event()

    def _run_a_import() -> dict[str, Any]:
        a_started.set()
        release_a.wait(timeout=5)
        # Task A executes strictly against A's workspace (never B).
        res = adapter.dispatch_for_project(
            _req("source.ingest_file", {"workspace": str(ws_a), "source": str(src_a)}),
            expected_project_id=tok_a1.project_id,
            expected_generation=tok_a1.generation,
            current_generation=tok_a1.generation,
        )
        project_logs[tok_a1.project_id].append(res["materialization_id"])
        # Attempting to push A's late response into B's active UI state MUST be rejected.
        committed = _commit_if_current(tok_a1, item=res["materialization_id"])
        return {"res": res, "committed_to_active": committed}

    def _run_a_error() -> bool:
        # Late error for A must NOT taint B's error state.
        return _commit_if_current(tok_a1, err="alpha failed late")

    def _run_a_cancelled() -> bool:
        # Cancelled token A cannot commit into B.
        cancel_ev = threading.Event()
        cancel_ev.set()
        if cancel_ev.is_set():
            return _commit_if_current(tok_a1, item="cancelled-alpha")
        return False

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_a = pool.submit(_run_a_import)
        assert a_started.wait(timeout=5)

        # Switch active project to B while A is in flight!
        gen_b = _switch(pid_b)
        assert gen_b == 2
        tok_b = SessionToken(project_id=pid_b, generation=gen_b)

        # Run B's concurrent request.
        res_b = adapter.dispatch_for_project(
            _req("source.ingest_file", {"workspace": str(ws_b), "source": str(src_b)}),
            expected_project_id=tok_b.project_id,
            expected_generation=tok_b.generation,
            current_generation=gen_b,
        )
        project_logs[pid_b].append(res_b["materialization_id"])
        assert _commit_if_current(tok_b, item=res_b["materialization_id"]) is True

        # Now release A's late success, late error, and cancel case.
        release_a.set()
        out_a = fut_a.result(timeout=5)
        err_committed = pool.submit(_run_a_error).result(timeout=5)
        cancel_committed = pool.submit(_run_a_cancelled).result(timeout=5)

    assert out_a["committed_to_active"] is False
    assert err_committed is False
    assert cancel_committed is False
    # B's active state contains ONLY B's item and NO error from A!
    assert active_state["project_id"] == pid_b
    assert active_state["items"] == [res_b["materialization_id"]]
    assert active_state["error"] is None
    assert len(project_logs[pid_a]) == 1
    assert len(project_logs[pid_b]) == 1
    assert project_logs[pid_a][0] != project_logs[pid_b][0]

    # Attempt to cross-write A's late request into B's workspace MUST fail closed.
    before_b = _snapshot_sqlite_bytes(ws_b)
    with pytest.raises(ProjectGateError) as exc:
        adapter.dispatch_for_project(
            _req("source.ingest_file", {"workspace": str(ws_b), "source": str(src_a)}),
            expected_project_id=pid_a,
            expected_generation=1,
            current_generation=gen_b,
        )
    assert exc.value.code == "stale_session"
    assert _snapshot_sqlite_bytes(ws_b) == before_b

    # 2. Switch back to A (gen=3). Old gen=1 token is STILL rejected as stale_session!
    gen_a2 = _switch(pid_a)
    assert gen_a2 == 3
    with pytest.raises(ProjectGateError) as exc:
        assert_session_current(tok_a1, current_project_id=pid_a, current_generation=gen_a2)
    assert exc.value.code == "stale_session"

    # A and B both retain valid independent identities on disk.
    assert inspect_project_identity(ws_a).project_id == pid_a
    assert inspect_project_identity(ws_b).project_id == pid_b


@pytest.mark.parametrize("command", [["behavior", "list"], ["studio", "overview"]])
def test_cli_empty_workspace_rejected_before_service_start(tmp_path, capsys, command):
    from dataforge_workbench.cli.main import main

    assert main([*command, "--workspace", str(tmp_path), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["code"] == "project_required"
    assert not list(tmp_path.iterdir())


def test_bound_dispatch_and_retries_are_project_scoped(tmp_path):
    a, pid_a = _make_project(tmp_path, "a", "Alpha")
    b, pid_b = _make_project(tmp_path, "b", "Beta")
    adapter = DesktopAdapter(start_workers=False)
    try:
        adapter.bind_project_session(pid_a, 3)
        source = tmp_path / "example.txt"
        source.write_text("Alpha text", encoding="utf-8")
        req_a = _req("source.ingest_file", {"workspace": str(a), "source": str(source)})
        req_b = _req("source.ingest_file", {"workspace": str(b), "source": str(source)})
        with pytest.raises(ProjectGateError, match="Authorized|authorized"):
            adapter.dispatch(req_b)
        with pytest.raises(ProjectGateError) as exc:
            adapter.dispatch_for_project(
                req_a, expected_project_id=pid_a, expected_generation=1, current_generation=1,
            )
        assert exc.value.code == "stale_session"
        result_a = adapter.dispatch_idempotent(req_a, idempotency_key="retry")
        source.write_text("Beta text", encoding="utf-8")
        adapter.bind_project_session(pid_b, 4)
        result_b = adapter.dispatch_idempotent(req_b, idempotency_key="retry")
        assert result_a["materialization_id"] != result_b["materialization_id"]
        assert adapter.dispatch_idempotent(req_b, idempotency_key="retry") == result_b
    finally:
        adapter.close()


def test_research_tool_and_paper_pipeline_project_gating(tmp_path: Path) -> None:
    from dataforge_workbench.cli.research_tools import research_tool
    from dataforge_workbench.research_map.paper_pipeline import (
        PaperPipelineError,
        extract_method_stage,
        get_paper_pipeline,
        list_paper_pipelines,
    )

    ws_a, pid_a = _make_project(tmp_path, "rt-a", "Alpha")
    ws_b, pid_b = _make_project(tmp_path, "rt-b", "Beta")

    # Invalid / empty / traversal research project IDs fail closed.
    for bad_pid in ("", "   ", " proj", "../b", "a/b", r"a\b", "-flag"):
        with pytest.raises(ProjectGateError) as exc:
            research_tool(ws_a, bad_pid, {"operation": "catalog"})
        assert exc.value.code == "project_required"

    # Mismatched expected_project_id (active A vs target B) fails closed before writing.
    with pytest.raises(ProjectGateError) as exc:
        research_tool(
            ws_b,
            "study-1",
            {
                "operation": "paper-extract",
                "inputs": {
                    "pipeline_id": "p1",
                    "paper_id": "paper-1",
                    "paper_title": "Test Paper",
                    "claims": [{"id": "c1", "statement": "s"}],
                    "target_metric": "acc",
                    "script_text": 'print("ok")',
                },
            },
            expected_project_id=pid_a,
        )
    assert exc.value.code == "project_mismatch"
    assert not (ws_b / "research_map" / "paper_pipelines").exists()

    # Empty / None / symlink workspace_root fails closed on Paper2Exec read & write paths.
    link_ws = tmp_path / "rt-link"
    link_ws.symlink_to(ws_b, target_is_directory=True)
    for bad_ws in (None, "", "   ", link_ws):
        with pytest.raises(PaperPipelineError) as exc:
            extract_method_stage(
                bad_ws,  # type: ignore[arg-type]
                "study-1",
                "p1",
                paper_id="paper-1",
                paper_title="Test Paper",
                claims=[{"id": "c1", "statement": "s"}],
                target_metric="acc",
                script_text='print("ok")',
            )
        assert exc.value.code == "project_required"
        with pytest.raises(PaperPipelineError) as exc:
            list_paper_pipelines(bad_ws, "study-1")  # type: ignore[arg-type]
        assert exc.value.code == "project_required"

    # Valid expected_project_id succeeds and writes strictly inside A.
    extracted = research_tool(
        ws_a,
        "study-1",
        {
            "operation": "paper-extract",
            "inputs": {
                "pipeline_id": "p1",
                "paper_id": "paper-1",
                "paper_title": "Test Paper",
                "claims": [{"id": "c1", "statement": "s"}],
                "target_metric": "acc",
                "script_text": 'print("ok")',
            },
        },
        expected_project_id=pid_a,
    )
    assert extracted["state"] == "awaiting_approval"
    assert (ws_a / "research_map" / "paper_pipelines" / "study-1" / "p1.json").is_file()
    assert not (ws_b / "research_map" / "paper_pipelines").exists()

    # Tampered project_id metadata inside a pipeline file fails closed with project_mismatch.
    pfile = ws_a / "research_map" / "paper_pipelines" / "study-1" / "p1.json"
    tampered = json.loads(pfile.read_text(encoding="utf-8"))
    tampered["project_id"] = "study-other"
    pfile.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(PaperPipelineError) as exc:
        get_paper_pipeline(ws_a, "study-1", "p1")
    assert exc.value.code == "project_mismatch"

    # Verify B's identity and database were never touched.
    assert inspect_project_identity(ws_b).project_id == pid_b


def test_live_a_to_b_to_a_with_real_cli_subprocesses(tmp_path: Path) -> None:
    import subprocess
    import sys

    from dataforge_workbench.cli.research_tools import research_tool

    ws_a, pid_a = _make_project(tmp_path, "live-a", "Live Alpha")
    ws_b, pid_b = _make_project(tmp_path, "live-b", "Live Beta")
    src_a = tmp_path / "live_alpha.txt"
    src_b = tmp_path / "live_beta.txt"
    src_a.write_text("alpha-live-payload\n", encoding="utf-8")
    src_b.write_text("beta-live-payload\n", encoding="utf-8")

    before_a_db = _snapshot_sqlite_bytes(ws_a)
    before_b_db = _snapshot_sqlite_bytes(ws_b)

    def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "dataforge_workbench.cli.main", *args, "--json"],
            capture_output=True,
            text=True,
            check=False,
        )

    adapter = DesktopAdapter(start_workers=False)
    try:
        # Phase A (gen=1): launch real CLI commands for A while ingesting into A.
        adapter.bind_project_session(pid_a, generation=1)
        proc_a_ok = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dataforge_workbench.cli.main",
                "studio",
                "fork-history",
                "--workspace",
                str(ws_a),
                "--project-id",
                pid_a,
                "--json",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Switch active session to B (gen=2) while A's CLI process is in flight!
        adapter.bind_project_session(pid_b, generation=2)
        res_b = adapter.dispatch_for_project(
            _req("source.ingest_file", {"workspace": str(ws_b), "source": str(src_b)}),
            expected_project_id=pid_b,
            expected_generation=2,
        )
        assert res_b["materialization_id"]
        # Real CLI command claiming A's project_id against B MUST fail closed.
        cross_cli = _run_cli("studio", "fork-history", "--workspace", str(ws_b), "--project-id", pid_a)
        assert cross_cli.returncode == 1
        assert json.loads(cross_cli.stdout)["code"] == "project_mismatch"

        # A's original in-flight CLI command completes cleanly on A only.
        out_a, _err_a = proc_a_ok.communicate(timeout=15)
        assert proc_a_ok.returncode == 0, out_a
        # A's SQLite is untouched by B's ingest.
        assert _snapshot_sqlite_bytes(ws_a) == before_a_db
        after_b_db = _snapshot_sqlite_bytes(ws_b)
        assert after_b_db != before_b_db

        # Stale A (gen=1) write rejected after switching to B (gen=2).
        with pytest.raises(ProjectGateError) as exc:
            adapter.dispatch_for_project(
                _req("source.ingest_file", {"workspace": str(ws_a), "source": str(src_a)}),
                expected_project_id=pid_a,
                expected_generation=1,
            )
        assert exc.value.code == "stale_session"
        assert _snapshot_sqlite_bytes(ws_a) == before_a_db

        # Switch back to A (gen=3): old gen=1 still stale; gen=3 succeeds on A without touching B.
        adapter.bind_project_session(pid_a, generation=3)
        with pytest.raises(ProjectGateError) as exc:
            adapter.dispatch_for_project(
                _req("source.ingest_file", {"workspace": str(ws_a), "source": str(src_a)}),
                expected_project_id=pid_a,
                expected_generation=1,
            )
        assert exc.value.code == "stale_session"

        res_a = adapter.dispatch_for_project(
            _req("source.ingest_file", {"workspace": str(ws_a), "source": str(src_a)}),
            expected_project_id=pid_a,
            expected_generation=3,
        )
        assert res_a["materialization_id"] != res_b["materialization_id"]
        assert _snapshot_sqlite_bytes(ws_b) == after_b_db

        # Paper2Exec research_tool write gated to active A rejects B.
        with pytest.raises(ProjectGateError) as exc:
            research_tool(
                ws_b,
                "study-live",
                {"operation": "experiment-list"},
                expected_project_id=pid_a,
            )
        assert exc.value.code == "project_mismatch"

        # Missing workspace fails closed via real CLI subprocess.
        empty_dir = tmp_path / "live-empty"
        empty_dir.mkdir()
        empty_cli = _run_cli("behavior", "list", "--workspace", str(empty_dir))
        assert empty_cli.returncode == 1
        assert json.loads(empty_cli.stdout)["code"] == "project_required"
        assert not list(empty_dir.iterdir())
    finally:
        adapter.close()
