"""Tests for DataForge CLI live sync client (`dataforge.live.v1`) and subcommands."""

from __future__ import annotations

import json
import queue
import re
import socketserver
import threading
from pathlib import Path

import pytest

from dataforge_workbench.cli.live_client import (
    LIVE_PROTOCOL,
    LiveClient,
    LiveSyncError,
    discover_live_endpoint,
    notify_live_best_effort,
)
from dataforge_workbench.cli.main import main as cli_main
from dataforge_workbench.desktop import protocol


class _MockLiveServer:
    def __init__(self, token: str):
        self.token = token
        self.requests: list[dict[str, object]] = []
        self.subscriber_queues: list[queue.Queue[str]] = []
        self.rpc_handler = None
        self.error_handler = None
        self._lock = threading.Lock()
        server_ref = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while True:
                    line = self.rfile.readline(1024 * 1024)
                    if not line:
                        return
                    if line.startswith((b"GET ", b"POST ")):
                        return
                    req = json.loads(line.decode("utf-8"))
                    if req.get("protocol") != LIVE_PROTOCOL or req.get("token") != server_ref.token:
                        reply = {"ok": False, "error": "unauthorized"}
                        self.wfile.write(json.dumps(reply).encode("utf-8") + b"\n")
                        self.wfile.flush()
                        return
                    op = req.get("op")
                    payload = req.get("payload") or {}
                    with server_ref._lock:
                        server_ref.requests.append({"op": op, "payload": payload})
                    if server_ref.error_handler is not None:
                        custom_err = server_ref.error_handler(op, payload)
                        if custom_err is not None:
                            err_reply = {"protocol": LIVE_PROTOCOL, "id": req.get("id"), **custom_err}
                            self.wfile.write(json.dumps(err_reply).encode("utf-8") + b"\n")
                            self.wfile.flush()
                            continue
                    if op == "live.subscribe":
                        q: queue.Queue[str] = queue.Queue()
                        with server_ref._lock:
                            server_ref.subscriber_queues.append(q)
                        self.wfile.write(
                            json.dumps({"protocol": LIVE_PROTOCOL, "ok": True, "type": "subscribed"}).encode("utf-8")
                            + b"\n"
                        )
                        self.wfile.flush()
                        while True:
                            item = q.get()
                            if item == "__STOP__":
                                return
                            self.wfile.write(item.encode("utf-8") + b"\n")
                            self.wfile.flush()
                    if op == "live.status":
                        result = {"protocol": LIVE_PROTOCOL, "activeRoute": "studio", "autoFollow": True}
                    elif op == "live.schema":
                        result = {"protocol": LIVE_PROTOCOL, "routes": ["home", "studio"], "methods": [], "filter": payload.get("filter")}
                    elif op == "live.batch":
                        ops = payload.get("ops") or []
                        result = {"allOk": True, "count": len(ops), "results": [{"ok": True}] * len(ops)}
                    elif op == "live.rpc" and server_ref.rpc_handler is not None:
                        result = server_ref.rpc_handler(payload.get("method"), payload.get("payload") or {})
                    else:
                        result = {"synced": True, "op": op, "payload": payload}
                    self.wfile.write(
                        json.dumps({"protocol": LIVE_PROTOCOL, "id": req.get("id"), "ok": True, "result": result}).encode("utf-8")
                        + b"\n"
                    )
                    self.wfile.flush()

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = Server(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def push_event(self, event: dict[str, object]) -> None:
        raw = json.dumps(event)
        with self._lock:
            for q in self.subscriber_queues:
                q.put(raw)

    def stop(self) -> None:
        with self._lock:
            for q in self.subscriber_queues:
                q.put("__STOP__")
        self._httpd.shutdown()
        self._httpd.server_close()


def test_offline_discover_and_notify_are_silent_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "missing-live.json"
    monkeypatch.setenv("DATAFORGE_LIVE_FILE", str(missing))
    assert discover_live_endpoint() is None
    assert notify_live_best_effort("studio.overview", route="studio") is False
    with pytest.raises(LiveSyncError):
        LiveClient()


def test_live_client_and_cli_commands_sync_over_tcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    srv = _MockLiveServer("tok-secret-999")
    srv.start()
    try:
        live_file = tmp_path / "live.json"
        live_file.write_text(
            json.dumps(
                {
                    "protocol": LIVE_PROTOCOL,
                    "pid": 1234,
                    "host": "127.0.0.1",
                    "port": srv.port,
                    "token": "tok-secret-999",
                    "appVersion": "0.1.0",
                    "startedAtMs": 1,
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("DATAFORGE_LIVE_FILE", str(live_file))

        endpoint = discover_live_endpoint()
        assert endpoint is not None and endpoint["port"] == srv.port

        # Client ops
        client = LiveClient(endpoint)
        assert client.status()["activeRoute"] == "studio"
        client.navigate("review", query="item=rev-9", split="datasets", actor="codex")
        client.gpu("off", target="local:mps", actor="codex")
        client.rpc("review.accept", {"review_id": "rev-9", "expected_version": 1}, actor="codex")
        batch_file = tmp_path / "ops.json"
        batch_file.write_text(
            json.dumps([{"op": "live.ui.navigate", "route": "eval"}, {"op": "live.ui.gpu", "power": "on"}]),
            encoding="utf-8",
        )

        # CLI `dataforge live ...`
        assert cli_main(["live", "status", "--compact"]) == 0
        out = json.loads(capsys.readouterr().out.strip())
        assert out["activeRoute"] == "studio"

        assert cli_main(["live", "go", "datasets", "--split", "eval", "--compact"]) == 0
        out = json.loads(capsys.readouterr().out.strip())
        assert out["payload"]["route"] == "datasets"
        assert out["payload"]["split"] == "eval"

        assert cli_main(["live", "gpu", "off", "--target", "local:mps", "--compact"]) == 0
        out = json.loads(capsys.readouterr().out.strip())
        assert out["payload"]["power"] == "off"

        assert cli_main(["live", "batch", "--file", str(batch_file), "--compact"]) == 0
        out = json.loads(capsys.readouterr().out.strip())
        assert out["allOk"] is True and out["count"] == 2

        assert cli_main(["live", "schema", "--compact"]) == 0
        out = json.loads(capsys.readouterr().out.strip())
        assert out["protocol"] == LIVE_PROTOCOL

        assert cli_main(["live", "completions", "zsh"]) == 0
        assert "_arguments" in capsys.readouterr().out

        assert notify_live_best_effort("cli.run", route="jobs", scopes=["jobs"], summary="CLI run") is True

        # Streaming subscribe check
        events_seen: list[dict[str, object]] = []

        def _reader() -> None:
            for ev in client.watch():
                events_seen.append(ev)
                if len(events_seen) >= 2:
                    break

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        for _ in range(50):
            if srv.subscriber_queues:
                break
            threading.Event().wait(0.01)
        srv.push_event({"opId": "e1", "phase": "ui", "method": "live.ui.gpu"})
        t.join(timeout=2.0)
        assert len(events_seen) >= 2
        assert events_seen[0]["type"] == "subscribed"
        assert events_seen[1]["opId"] == "e1"

        ops_recorded = [r["op"] for r in srv.requests]
        assert "live.ui.navigate" in ops_recorded
        assert "live.ui.gpu" in ops_recorded
        assert "live.rpc" in ops_recorded
        assert "live.batch" in ops_recorded
        assert "live.notify" in ops_recorded
    finally:
        srv.stop()


def test_live_client_structured_error_schema_filter_and_guardrails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    srv = _MockLiveServer("tok-secret-v2")
    srv.start()
    try:
        live_file = tmp_path / "live.json"
        live_file.write_text(
            json.dumps(
                {
                    "protocol": LIVE_PROTOCOL,
                    "pid": 2222,
                    "host": "127.0.0.1",
                    "port": srv.port,
                    "token": "tok-secret-v2",
                    "appVersion": "0.1.0",
                    "startedAtMs": 1,
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("DATAFORGE_LIVE_FILE", str(live_file))
        client = LiveClient()

        # Filtered schema forwarding via Python API and CLI
        res_schema = client.schema(filter="studio.finetune.launch", include_params=True)
        assert res_schema["filter"] == "studio.finetune.launch"
        assert cli_main(["live", "schema", "studio.finetune.launch", "--full", "--compact"]) == 0
        cli_schema = json.loads(capsys.readouterr().out.strip())
        assert cli_schema["filter"] == "studio.finetune.launch"

        # Guardrail flags forwarding via rpc() and batch()
        client.rpc("plugin.remove", {"plugin_id": "demo"}, dry_run=True, confirm=True, enforce_confirm=True)
        client.batch(
            [{"op": "live.rpc", "method": "plugin.remove", "payload": {"plugin_id": "demo"}}],
            stop_on_error=True,
            dry_run=True,
            confirm=True,
            enforce_confirm=True,
        )
        rpc_req = next(r for r in srv.requests if r["op"] == "live.rpc")
        assert rpc_req["payload"]["dryRun"] is True
        assert rpc_req["payload"]["confirm"] is True
        assert rpc_req["payload"]["enforceConfirm"] is True
        batch_req = next(r for r in srv.requests if r["op"] == "live.batch")
        assert batch_req["payload"]["dryRun"] is True
        assert batch_req["payload"]["confirm"] is True
        assert batch_req["payload"]["enforceConfirm"] is True

        # Structured error propagation & semantic CLI exit code 10
        def _deny(op: str, payload: dict[str, object]) -> dict[str, object] | None:
            if op == "live.rpc" and not payload.get("confirm"):
                return {
                    "ok": False,
                    "error": "DF_CONFIRM_REQUIRED: destructive method requires confirmation",
                    "errorDetail": {
                        "code": "DF_CONFIRM_REQUIRED",
                        "category": "policy",
                        "message": "DF_CONFIRM_REQUIRED: destructive method requires confirmation",
                        "hint": "Re-run with --yes",
                        "retryable": False,
                        "exitCode": 10,
                    },
                }
            return None

        srv.error_handler = _deny
        with pytest.raises(LiveSyncError) as exc_info:
            client.rpc("plugin.remove", {"plugin_id": "demo"}, enforce_confirm=True)
        assert exc_info.value.code == "DF_CONFIRM_REQUIRED"
        assert exc_info.value.category == "policy"
        assert exc_info.value.hint == "Re-run with --yes"
        assert exc_info.value.retryable is False
        assert exc_info.value.exit_code == 10

        assert cli_main(["live", "rpc", "plugin.remove", '{"plugin_id":"demo"}', "--compact"]) == 10
        err_out = json.loads(capsys.readouterr().out.strip())
        assert err_out["ok"] is False
        assert err_out["errorDetail"]["code"] == "DF_CONFIRM_REQUIRED"
        assert err_out["errorDetail"]["exitCode"] == 10
    finally:
        srv.stop()


def test_live_client_wait_helpers_poll_and_handle_terminal_missing_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv = _MockLiveServer("tok-wait-v2")
    job_states = iter(["QUEUED", "RUNNING", "COMPLETE"])
    run_states = iter(["running", "completed"])
    install_states = iter(["PREPARING", "READY"])

    def _rpc(method: str, payload: dict[str, object]) -> dict[str, object]:
        if method == "job.status":
            jid = payload["job_id"]
            if jid == "job-stuck":
                return {"job_id": jid, "state": "RUNNING"}
            return {"job_id": jid, "state": next(job_states)}
        if method == "studio.runs.list":
            return {
                "runs": [
                    {"run_id": "run-1", "status": next(run_states, "completed")},
                    {"run_id": "run-nb", "status": "ready_for_colab_notebook"},
                    {"run_id": "run-bad", "status": "failed"},
                ]
            }
        if method == "plugin.install.status":
            return {"install_id": payload["install_id"], "state": next(install_states)}
        return {}

    srv.rpc_handler = _rpc
    srv.start()
    try:
        live_file = tmp_path / "live.json"
        live_file.write_text(
            json.dumps(
                {
                    "protocol": LIVE_PROTOCOL,
                    "pid": 3333,
                    "host": "127.0.0.1",
                    "port": srv.port,
                    "token": "tok-wait-v2",
                    "appVersion": "0.1.0",
                    "startedAtMs": 1,
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("DATAFORGE_LIVE_FILE", str(live_file))
        client = LiveClient()

        job_ticks: list[str] = []
        done_job = client.wait_job(
            "job-1",
            workspace="/tmp/ws",
            interval_s=0.01,
            timeout_s=2.0,
            on_tick=lambda item: job_ticks.append(str(item["state"])),
        )
        assert done_job["state"] == "COMPLETE"
        assert job_ticks == ["QUEUED", "RUNNING"]

        done_run = client.wait_run("run-1", interval_s=0.01, timeout_s=2.0)
        assert done_run["status"] == "completed"

        nb_run = client.wait_run("run-nb", interval_s=0.01, timeout_s=2.0)
        assert nb_run["status"] == "ready_for_colab_notebook"

        with pytest.raises(LiveSyncError) as missing_exc:
            client.wait_run("run-unknown", interval_s=0.01, timeout_s=1.0)
        assert missing_exc.value.code == "DF_NOT_FOUND"
        assert missing_exc.value.exit_code == 3

        with pytest.raises(LiveSyncError) as failed_exc:
            client.wait_run("run-bad", interval_s=0.01, timeout_s=1.0, raise_on_failure=True)
        assert failed_exc.value.code == "DF_JOB_FAILED"
        assert failed_exc.value.exit_code == 1

        done_install = client.wait_plugin_install("inst-1", interval_s=0.01, timeout_s=2.0)
        assert done_install["state"] == "READY"

        with pytest.raises(LiveSyncError) as timeout_exc:
            client.wait_job("job-stuck", interval_s=0.01, timeout_s=0.03)
        assert timeout_exc.value.code == "DF_WAIT_TIMEOUT"
        assert timeout_exc.value.exit_code == 5
    finally:
        srv.stop()


def test_rust_live_ipc_schema_and_defaults_match_desktop_protocol() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    live_rs = (repo_root / "apps/desktop/src-tauri/src/live_ipc.rs").read_text(
        encoding="utf-8"
    )

    # 1. Extract all RPC_METHODS specs
    idx = live_rs.index("const RPC_METHODS")
    end = live_rs.index("\n];", idx)
    raw_specs = live_rs[idx:end].split("spec(")[1:]
    parsed: dict[str, tuple[bool, str]] = {}
    for entry in raw_specs:
        m = re.match(
            r'\s*"([^"]+)"\s*,\s*(true|false)\s*,\s*"[^"]*"\s*,\s*&\[[^\]]*\]\s*,\s*(?:true|false)\s*,\s*(?:true|false)\s*,\s*(?:true|false)\s*,\s*"[^"]*"\s*,\s*([A-Z0-9_]+)\s*,',
            entry,
            re.DOTALL,
        )
        assert m is not None, f"Could not parse RPC_METHODS entry: {entry[:120]}"
        parsed[m.group(1)] = (m.group(2) == "true", m.group(3))

    expected_methods = set(protocol._REQUEST_METHODS) - {"shutdown"}
    assert set(parsed) == expected_methods

    # 2. Extract ParamSpec tables
    const_params: dict[str, list[tuple[str, bool]]] = {"NO_PARAMS": []}
    for m in re.finditer(
        r"const\s+(P_[A-Z0-9_]+)\s*:\s*&\[ParamSpec\]\s*=\s*&\[(.*?)\];",
        live_rs,
        re.DOTALL,
    ):
        items = [
            (pm.group(2), pm.group(1) == "req")
            for pm in re.finditer(r'p_(req|opt)\(\s*"([^"]+)"', m.group(2))
        ]
        const_params[m.group(1)] = items

    # 3. Extract normalize_rpc_payload match arms with balanced brace tracking
    norm_idx = live_rs.index("pub fn normalize_rpc_payload")
    norm_end = live_rs.index("\nfn derive_target_query", norm_idx)
    norm_src = live_rs[norm_idx:norm_end]
    norm_defaults: dict[str, set[str]] = {}
    norm_confirmations: dict[str, str] = {}
    for arm in re.finditer(r'"([a-z0-9_.]+)"\s*=>\s*\{', norm_src):
        pos = arm.end()
        depth = 1
        while pos < len(norm_src) and depth > 0:
            if norm_src[pos] == "{":
                depth += 1
            elif norm_src[pos] == "}":
                depth -= 1
            pos += 1
        body = norm_src[arm.end() : pos - 1]
        norm_defaults[arm.group(1)] = set(re.findall(r'map\.entry\("([^"]+)"\)', body))
        cm = re.search(
            r'map\.entry\("confirmation"\)\s*\.or_insert_with\(\|\|\s*Value::String\("([^"]+)"',
            body,
        )
        if cm:
            norm_confirmations[arm.group(1)] = cm.group(1)

    # 4. Assert every method's ParamSpec + defaults satisfies strict protocol.py validation
    for method, (needs_ws, pconst) in parsed.items():
        spec_items = const_params[pconst]
        spec_all = {k for k, _ in spec_items}
        spec_req = {k for k, req in spec_items if req}
        defaults = set(norm_defaults.get(method, set()))
        if needs_ws:
            defaults.add("workspace")

        proto_req = set(protocol._PAYLOAD_KEYS[method])
        proto_allowed = proto_req | set(
            protocol._OPTIONAL_PAYLOAD_KEYS.get(method, frozenset())
        )

        assert not (proto_req - spec_req - defaults), (
            f"{method}: missing protocol-required keys in (ParamSpec-req | normalize defaults): "
            f"{sorted(proto_req - spec_req - defaults)}"
        )
        assert not (spec_all - proto_allowed), (
            f"{method}: ParamSpec exposes keys rejected by protocol.py: "
            f"{sorted(spec_all - proto_allowed)}"
        )

    for method, phrase in protocol._CONFIRMATIONS.items():
        if method == "diagnostics.fix_safe":
            continue
        assert norm_confirmations.get(method) == phrase, (
            f"{method}: expected normalize_rpc_payload confirmation {phrase!r}, "
            f"got {norm_confirmations.get(method)!r}"
        )


def test_python_live_rpc_and_batch_workspace_and_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    srv = _MockLiveServer("tok-py-ws")
    srv.start()
    try:
        live_file = tmp_path / "live.json"
        live_file.write_text(
            json.dumps(
                {
                    "protocol": LIVE_PROTOCOL,
                    "pid": 4444,
                    "host": "127.0.0.1",
                    "port": srv.port,
                    "token": "tok-py-ws",
                    "appVersion": "0.1.0",
                    "startedAtMs": 1,
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("DATAFORGE_LIVE_FILE", str(live_file))

        ws_dir = tmp_path / "ws"
        ws_dir.mkdir()
        assert cli_main(["live", "rpc", "plugin.list", "{}", "--ws", str(ws_dir), "--compact"]) == 0
        capsys.readouterr()
        rpc_req = next(r for r in srv.requests if r["op"] == "live.rpc")
        assert rpc_req["payload"]["workspace"] == str(ws_dir.resolve())
        assert "workspace" not in rpc_req["payload"]["payload"]

        batch_file = tmp_path / "batch_fail.json"
        batch_file.write_text(
            json.dumps([{"method": "plugin.remove", "payload": {"plugin_id": "demo"}}]),
            encoding="utf-8",
        )

        # Fail semantic exitCode=10 when allOk is False
        def _fail_batch(op: str, payload: dict[str, object]) -> dict[str, object] | None:
            if op == "live.batch" and payload.get("workspace") == str(ws_dir.resolve()):
                return {
                    "ok": True,
                    "result": {
                        "allOk": False,
                        "count": 1,
                        "results": [
                            {
                                "id": 0,
                                "ok": False,
                                "error": "DF_CONFIRM_REQUIRED",
                                "errorDetail": {
                                    "code": "DF_CONFIRM_REQUIRED",
                                    "category": "policy",
                                    "message": "DF_CONFIRM_REQUIRED",
                                    "retryable": False,
                                    "exitCode": 10,
                                },
                            }
                        ],
                    },
                }
            return None

        srv.error_handler = _fail_batch
        assert cli_main(["live", "batch", "--file", str(batch_file), "--ws", str(ws_dir), "--compact"]) == 10
        err_batch = json.loads(capsys.readouterr().out.strip())
        assert err_batch["allOk"] is False
    finally:
        srv.stop()


@pytest.mark.parametrize("kind", ["job", "run", "plugin_install"])
def test_wait_deadline_bounds_blocking_rpc(kind, monkeypatch):
    from dataforge_workbench.cli import live_client

    clock = [10.0]
    timeouts = []

    class StalledSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, timeout):
            timeouts.append(timeout)

        def sendall(self, data):
            pass

        def recv(self, size):
            clock[0] += timeouts[-1]
            raise TimeoutError("socket timed out")

    def connect(address, timeout):
        timeouts.append(timeout)
        return StalledSocket()

    monkeypatch.setattr(live_client.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(live_client.socket, "create_connection", connect)
    client = LiveClient({"host": "127.0.0.1", "port": 1, "token": "test"}, timeout=30)
    wait = {"job": client.wait_job, "run": client.wait_run, "plugin_install": client.wait_plugin_install}[kind]
    with pytest.raises(LiveSyncError) as error:
        wait("target", timeout_s=0.25)
    assert error.value.code == "DF_WAIT_TIMEOUT"
    assert error.value.exit_code == 5
    assert all(0 < timeout <= 0.25 for timeout in timeouts)
    assert clock[0] == 10.25


def test_wait_request_deadline_includes_partial_replies(monkeypatch):
    from dataforge_workbench.cli import live_client

    clock = [0.0]
    timeouts = []

    class DrippingSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, timeout):
            timeouts.append(timeout)

        def sendall(self, data):
            pass

        def recv(self, size):
            clock[0] += 0.125
            return b" "

    monkeypatch.setattr(live_client.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(live_client.socket, "create_connection", lambda *args, **kwargs: DrippingSocket())
    client = LiveClient({"host": "127.0.0.1", "port": 1, "token": "test"})
    with pytest.raises(LiveSyncError) as error:
        client.wait_job("target", timeout_s=0.25)
    assert error.value.code == "DF_WAIT_TIMEOUT"
    assert timeouts == [0.25, 0.25, 0.125]


@pytest.mark.parametrize("kind", ["job", "run", "plugin_install"])
def test_wait_reads_fragmented_terminal_rpc_reply(kind, monkeypatch):
    from dataforge_workbench.cli import live_client

    item = {"job": {"state": "COMPLETE"}, "run": {"run_id": "target", "status": "completed"}, "plugin_install": {"state": "READY"}}[kind]
    result = {"runs": [item]} if kind == "run" else item
    raw = json.dumps({"ok": True, "result": result}).encode() + b"\n"
    chunks = iter([raw[:7], raw[7:]])

    class ReplySocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, timeout):
            assert 0 < timeout <= 0.25

        def sendall(self, data):
            assert json.loads(data)["op"] == "live.rpc"

        def recv(self, size):
            return next(chunks)

    monkeypatch.setattr(live_client.socket, "create_connection", lambda *args, **kwargs: ReplySocket())
    client = LiveClient({"host": "127.0.0.1", "port": 1, "token": "test"})
    wait = {"job": client.wait_job, "run": client.wait_run, "plugin_install": client.wait_plugin_install}[kind]
    assert wait("target", timeout_s=0.25) == item
