"""Runtime lane, model policy, and durable SSH regression tests."""

from __future__ import annotations

import ast
import base64
import contextlib
import errno
import io
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop import __main__ as sidecar
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.commit_state import CommitState
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import (
    PROTOCOL_VERSION,
    encode_frame,
    read_frame,
)
from dataforge_workbench.desktop.scheduler import BackpressureError
from dataforge_workbench.studio import StudioService, service_multimodal, ssh
from dataforge_workbench.studio.models import (
    SshHostConfig,
    StudioError,
    StudioRunRecord,
    utc_now_iso,
)

_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _frame(message_type, **fields):
    return encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": message_type, **fields}).encode())


def _request(method, *, request_id=None, **payload):
    return _frame("request", method=method, id=request_id or str(uuid4()), payload=payload)


def _responses(output):
    output.seek(0)
    return [json.loads(frame) for frame in iter(lambda: read_frame(output), None)]


class _ResponseQueue(io.BytesIO):
    def __init__(self):
        super().__init__()
        self.messages = queue.Queue()

    def write(self, data):
        self.messages.put(json.loads(read_frame(io.BytesIO(data))))
        return super().write(data)


def test_sidecar_control_and_read_overtake_write_then_shutdown_drains(monkeypatch, tmp_path):
    adapter = DesktopAdapter(start_workers=False)
    write_started = threading.Event()
    finish_write = threading.Event()
    calls = []
    write_id, read_id, cancel_id, ping_id, shutdown_id = (str(uuid4()) for _ in range(5))

    def dispatch(request):
        calls.append(request.method)
        if request.method == "workspace.init":
            write_started.set()
            assert finish_write.wait(3)
        return {"method": request.method}

    monkeypatch.setattr(adapter, "_dispatch_untracked", dispatch)
    monkeypatch.setattr(sidecar, "DesktopAdapter", lambda: adapter)
    trailing = _request("health.ping")
    incoming = io.BytesIO(
        _frame("hello")
        + _request("workspace.init", request_id=write_id, workspace=str(tmp_path))
        + _request("studio.runs.list", request_id=read_id, workspace=str(tmp_path))
        + _request("job.cancel", request_id=cancel_id, workspace=str(tmp_path), job_id="job-1")
        + _request("health.ping", request_id=ping_id)
        + _request("shutdown", request_id=shutdown_id)
        + trailing
    )
    output = _ResponseQueue()
    result = []
    server = threading.Thread(target=lambda: result.append(sidecar.serve(incoming, output)))
    server.start()
    try:
        assert output.messages.get(timeout=2)["type"] == "ready"
        assert write_started.wait(2)
        fast = [output.messages.get(timeout=2) for _ in range(3)]
        assert {response["id"] for response in fast} == {read_id, cancel_id, ping_id}
        assert all(response["ok"] for response in fast)
        assert output.messages.empty()
    finally:
        finish_write.set()
        server.join(4)
    assert result == [0]
    assert incoming.read() == trailing
    assert [output.messages.get_nowait()["id"] for _ in range(2)] == [write_id, shutdown_id]
    assert calls.count("health.ping") == 1


def test_sidecar_replays_committed_writes_and_retries_failed_writes(monkeypatch, tmp_path):
    adapter = DesktopAdapter(start_workers=False)
    attempts = 0

    def dispatch(request):
        nonlocal attempts
        if request.method == "workspace.init":
            attempts += 1
            if attempts == 1:
                raise ProtocolFault("DF618")
        return {"attempt": attempts}

    monkeypatch.setattr(adapter, "_dispatch_untracked", dispatch)
    monkeypatch.setattr(sidecar, "DesktopAdapter", lambda: adapter)
    request_id = str(uuid4())
    frame = _request("workspace.init", request_id=request_id, workspace=str(tmp_path))
    output = io.BytesIO()
    assert sidecar.serve(io.BytesIO(_frame("hello") + frame * 3), output) == 0

    _, failed, committed, replay = _responses(output)
    assert failed["diagnostics"][0]["code"] == "DF618"
    assert committed == replay
    assert committed["result"] == {"attempt": 2}
    assert attempts == 2
    assert adapter.commit_ledger.lookup(request_id=request_id).state == CommitState.COMMITTED


def test_sidecar_recovers_from_backpressure_and_inflight_conflict(monkeypatch):
    adapter = DesktopAdapter(start_workers=False)
    release = threading.Event()
    conflict_id, pressure_id, shutdown_id = (str(uuid4()) for _ in range(3))
    submit = adapter.submit_scheduled

    def limited_submit(request, **kwargs):
        if request.request_id == pressure_id:
            raise BackpressureError("private detail")
        return submit(request, **kwargs)

    def dispatch(request):
        if request.request_id == conflict_id:
            assert release.wait(3)
        return {"method": request.method}

    monkeypatch.setattr(adapter, "submit_scheduled", limited_submit)
    monkeypatch.setattr(adapter, "_dispatch_untracked", dispatch)
    monkeypatch.setattr(sidecar, "DesktopAdapter", lambda: adapter)
    conflict = _request("health.ping", request_id=conflict_id)
    incoming = io.BytesIO(
        _frame("hello") + conflict * 2 + _request("health.ping", request_id=pressure_id)
        + _request("shutdown", request_id=shutdown_id)
    )
    output = _ResponseQueue()
    server = threading.Thread(target=sidecar.serve, args=(incoming, output))
    server.start()
    try:
        assert output.messages.get(timeout=2)["type"] == "ready"
        errors = [output.messages.get(timeout=2) for _ in range(2)]
        assert {response["id"] for response in errors} == {pressure_id, conflict_id}
        assert all(response["diagnostics"][0]["code"] == "DF618" for response in errors)
    finally:
        release.set()
        server.join(4)
    assert not server.is_alive()
    assert [output.messages.get_nowait()["id"] for _ in range(2)] == [conflict_id, shutdown_id]


def test_sidecar_shutdown_times_out_and_suppresses_late_responses(monkeypatch, tmp_path):
    adapter = DesktopAdapter(start_workers=False)
    release = threading.Event()
    started = threading.Event()
    finished = threading.Event()
    shutdown_id = str(uuid4())
    dispatch = adapter._dispatch_untracked

    def stalled_dispatch(request):
        if request.method != "workspace.init":
            return dispatch(request)
        started.set()
        try:
            assert release.wait(3)
            return {"state": "done"}
        finally:
            finished.set()

    monkeypatch.setattr(adapter, "_dispatch_untracked", stalled_dispatch)
    monkeypatch.setattr(sidecar, "DesktopAdapter", lambda: adapter)
    monkeypatch.setattr(sidecar, "_DRAIN_TIMEOUT_S", 0.01)
    incoming = io.BytesIO(
        _frame("hello") + _request("workspace.init", workspace=str(tmp_path))
        + _request("shutdown", request_id=shutdown_id)
    )
    output = io.BytesIO()
    try:
        assert sidecar.serve(incoming, output) == 0
        assert started.is_set() and not finished.is_set()
    finally:
        release.set()
        assert finished.wait(2)
    _, shutdown = _responses(output)
    assert shutdown["id"] == shutdown_id and shutdown["ok"]


def _bundle(service, tmp_path, family):
    if family == "vlm":
        path = tmp_path / "pixel.png"
        path.write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jM1sAAAAASUVORK5CYII="
        ))
        media, kind = "image/png", "image"
    else:
        path = tmp_path / "sample.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 1600)
        media, kind = "audio/wav", "audio"
    digest = service.bundles_register_asset(source_path=path, media_type=media)["asset"]["asset_digest"]
    return service.bundles_build(modality="vlm" if family == "vlm" else "audio_stt", samples=[{
        "sample_id": "row", "split": "train", "split_group": "group",
        "messages": [
            {"role": "user", "content": [{"type": kind, "rel_path": path.name, "asset_digest": digest}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
        ],
    }])["bundle"]["bundle_id"]


@pytest.mark.parametrize("family", ["vlm", "whisper"])
def test_service_pinning_policy_is_validated_and_persisted(family, monkeypatch, tmp_path):
    monkeypatch.delenv("DATAFORGE_REQUIRE_PINNED_REVISION", raising=False)
    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    service = StudioService(workspace)
    launch = getattr(service, f"{family}_finetune_launch")
    options = {
        "bundle_id": _bundle(service, tmp_path, family),
        "base_model": "example/model", "execution_mode": "notebook_fallback",
    }
    for invalid in ("main", "z" * 40, _REVISION + "\n", " "):
        with pytest.raises(StudioError, match="model_revision") as error:
            launch(**options, model_revision=invalid)
        assert error.value.code == "DF618"

    for revision, policy, explicit in (("", "advisory", False), (_REVISION, "advisory", False),
                                      (_REVISION, "strict", True)):
        run = launch(**options, model_revision=revision, require_pinned_revision=explicit)["run"]
        summary = service._load_run(run["run_id"]).config_summary
        assert summary["revision_pinned"] is bool(revision)
        assert summary["pinning_policy"] == policy
    with pytest.raises(StudioError, match="revision is required") as error:
        launch(**options, require_pinned_revision=True)
    assert error.value.code == "DF618"

    monkeypatch.setenv("DATAFORGE_REQUIRE_PINNED_REVISION", "1")
    with pytest.raises(StudioError, match="revision is required") as error:
        launch(**options, require_pinned_revision=False)
    assert error.value.code == "DF618"
    run = launch(**options, model_revision=_REVISION.upper())["run"]
    assert run["config_summary"]["pinning_policy"] == "strict"
    assert run["config_summary"]["revision_pinned"] is True


@pytest.mark.parametrize("installed", [False, True])
def test_local_unsloth_uses_stdlib_package_probe(installed, monkeypatch, tmp_path):
    def find_spec(name):
        if name == "peft":
            raise ValueError("missing spec")
        if name == "unsloth":
            return object() if installed else None
        return object() if name in ("torch", "faster_whisper") else None

    def version(name):
        if name == "faster_whisper":
            raise service_multimodal.importlib.metadata.PackageNotFoundError(name)
        return "1.2.3"

    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    service = StudioService(workspace)
    bundle_id = _bundle(service, tmp_path, "vlm")
    monkeypatch.setattr(service_multimodal.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(service_multimodal.importlib.metadata, "version", version)
    packages = service_multimodal._probe_installed_training_packages()
    assert packages["peft"] is None and packages["torch"] == "1.2.3"
    assert packages["faster_whisper"] == "present"
    assert packages["unsloth"] == ("1.2.3" if installed else None)

    def stop_at_runtime(**_kwargs):
        raise StudioError("DF099", "Stopped before running external training")

    monkeypatch.setattr(service, "_launch_compute", stop_at_runtime)
    with pytest.raises(StudioError, match="Stopped before"):
        service.vlm_finetune_launch(
            bundle_id=bundle_id, base_model="example/model", execution_mode="local",
            allow_unsloth_lgpl=True, async_mode=False,
        )
    script, = service.scripts_dir.glob("*.py")
    config_source = next(line for line in script.read_text().splitlines() if line.startswith("CONFIG = "))
    payload = ast.parse(config_source).body[0].value.args[0]
    assert json.loads(ast.literal_eval(payload))["use_unsloth"] is installed


@pytest.fixture
def ssh_host(monkeypatch, tmp_path):
    @contextlib.contextmanager
    def fake_key(_vault, _host_id):
        yield tmp_path / "placeholder-key"

    monkeypatch.setattr(ssh, "materialize_ephemeral_ssh_key", fake_key)
    remote_dir = "/runs/work" if sys.platform == "win32" else str(tmp_path)
    return SshHostConfig(
        hostname="example.test", username="runner", remote_work_dir=remote_dir, remote_python="python3",
    )


@pytest.mark.parametrize("remote_os,command_prefix", [("Linux", "cd "), ("Windows", 'cd /d "C:\\runs\\job"')])
def test_ssh_detached_launch_command_and_status_on_each_platform(ssh_host, remote_os, command_prefix):
    runner_source = []
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if Path(command[0]).name == "scp":
            if command[-1].endswith("/.df_runner.py"):
                runner_source.append(Path(command[-2]).read_text())
            return subprocess.CompletedProcess(command, 0, "", "")
        if "p.mkdir" in kwargs.get("input", ""):
            metadata = {"cwd": "C:/runs/job", "os": remote_os, "claimed": True}
            return subprocess.CompletedProcess(command, 0, json.dumps(metadata), "")
        return subprocess.CompletedProcess(command, 0, '{"pid": 123}\n', "")

    result = ssh.run_ssh_script(
        host=ssh_host, vault=None, script="print('durable')", uploads=(), job_tag="job",
        detach=True, ssh_bin="ssh", scp_bin="scp", run_cmd=fake_run,
    )
    assert result["state"] == "running" and result["pid"] == 123
    assert commands[-1][-1].startswith(command_prefix)
    assert ".df_runner.py detach job.py" in commands[-1][-1]
    source, = runner_source
    assert "CREATE_BREAKAWAY_FROM_JOB" in source and '"start_new_session": True' in source
    assert 'stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT' in source
    assert all(f".df_{part}" in source for part in ("job_meta.json", "pid", "stdout.log", "exit_code"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX remote shell test")
@pytest.mark.parametrize("exit_code", [0, 7])
def test_posix_detached_process_survives_launcher_and_reattaches(ssh_host, tmp_path, exit_code):
    job = tmp_path / f"durable-{exit_code}"
    gate = job / "continue"
    job_tag = job.name

    def local_transport(command, *, check, **kwargs):
        if Path(command[0]).name == "scp":
            shutil.copyfile(command[-2], Path(command[-1].split(":", 1)[1]))
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[-1] == "python3 -":
            return subprocess.run([sys.executable, "-"], check=check, **kwargs)
        args = shlex.split(command[-1])
        assert args[:1] == ["cd"] and args[2:4] == ["&&", "python3"]
        return subprocess.run([sys.executable, *args[4:]], cwd=args[1], check=check, **kwargs)

    def drop_ssh_monitor(command, **kwargs):
        args = shlex.split(command[-1])
        monitor = subprocess.Popen([sys.executable, *args[4:]], cwd=args[1], **kwargs)
        try:
            deadline = time.monotonic() + 3
            while not (job / ".df_pid").exists():
                assert monitor.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
        finally:
            monitor.terminate()
            monitor.communicate(timeout=2)
        return subprocess.Popen([sys.executable, "-c", "raise SystemExit(255)"], **kwargs)

    script = f"""import time
from pathlib import Path
while not Path('continue').is_file():
    time.sleep(0.01)
Path('adapter').mkdir()
print('ä' * 9000)
print('DATAFORGE_EVENT:{{"stage":"training_completed","adapter_dir":"adapter"}}')
raise SystemExit({exit_code})
"""
    backend = ssh.SshComputeBackend(get_host_config=lambda: ssh_host, secret_vault=None)
    transport = {"ssh_bin": "ssh", "run_cmd": local_transport}
    launch_options = {
        "host": ssh_host, "vault": None, "script": script, "uploads": (), "job_tag": job_tag,
        "scp_bin": "scp", "timeout_s": 10, **transport,
    }
    try:
        if exit_code == 0:
            pid = ssh.run_ssh_script(**launch_options, detach=True)["pid"]
        else:
            with pytest.raises(StudioError, match="connection lost"):
                ssh.run_ssh_script(**launch_options, durable=True, popen_factory=drop_ssh_monitor)
            pid = int((job / ".df_pid").read_text())
        metadata = json.loads((job / ".df_job_meta.json").read_text())
        assert metadata["script"] == f"{job_tag}.py"
        assert backend.poll_remote_run("missing", **transport)["state"] == "unknown"
        deadline = time.monotonic() + 3
        while (running := backend.poll_remote_run(job_tag, **transport))["state"] == "unknown":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert running["state"] == "running" and running["pid"] == pid
        assert running["exit_code"] is None and running["artifacts_present"] is False
        with pytest.raises(StudioError, match="already exists"):
            ssh.run_ssh_script(
                host=ssh_host, vault=None, script="raise AssertionError('duplicate launch')", uploads=(),
                job_tag=job_tag, detach=True, scp_bin="scp", timeout_s=10, **transport,
            )
    finally:
        gate.touch(exist_ok=True)
    deadline = time.monotonic() + 3
    while (final := backend.reattach_remote_run(job_tag, **transport))["state"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert final["state"] == ("completed" if exit_code == 0 else "failed")
    assert final["exit_code"] == exit_code and final["artifacts_present"] is True
    assert final["pid"] == pid
    assert len(final["log_tail"].encode("utf-8")) <= 16 * 1024
    assert "training_completed" in final["log_tail"]


def test_windows_remote_status_uses_job_lock_until_exit(monkeypatch, tmp_path):
    namespace = {"__name__": "remote_windows_probe"}
    exec(compile(ssh._DURABLE_STATUS_SOURCE, "<remote-status>", "exec"), namespace)  # noqa: S102
    monkeypatch.setitem(namespace, "os", SimpleNamespace(name="nt", SEEK_END=os.SEEK_END))
    running = True

    def lock(_fileno, mode, length):
        assert (mode, length) == (2, 1)
        if running:
            raise OSError(errno.EACCES, "Windows byte lock held")

    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(locking=lock, LK_NBLCK=2))
    status = namespace["remote_status"]
    (tmp_path / ".df_job_meta.json").write_text("{}")
    (tmp_path / ".df_pid").write_text("123")
    assert status(tmp_path, 16384)["state"] == "running"
    running = False
    assert status(tmp_path, 16384)["state"] == "unknown"
    for exit_code, state in ((0, "completed"), (7, "failed")):
        (tmp_path / ".df_exit_code").write_text(str(exit_code))
        result = status(tmp_path, 16384)
        assert (result["state"], result["pid"], result["exit_code"]) == (state, 123, exit_code)


def test_service_remote_reattach_checks_run_host(monkeypatch, tmp_path):
    init_workspace(tmp_path)
    service = StudioService(tmp_path)
    service.ssh_configure(hostname="example.test")
    now = utc_now_iso()
    service._save_run(StudioRunRecord(
        run_id="ft-01", kind="finetune", status="failed", execution_mode="ssh_remote",
        base_model="example/model", runtime_spec="ssh:root@example.test:22", created_at=now, updated_at=now,
    ))
    monkeypatch.setattr(service._ssh_backend, "poll_remote_run", lambda job_tag: {"polled": job_tag})
    monkeypatch.setattr(service._ssh_backend, "reattach_remote_run", lambda job_tag: {"reattached": job_tag})
    assert service.ssh_poll_remote_run(run_id="ft-01") == {"polled": "ft-01"}
    assert service.ssh_reattach_remote_run(run_id="ft-01") == {"reattached": "ft-01"}
    service.ssh_configure(hostname="different.example.test")
    with pytest.raises(StudioError, match="different SSH host"):
        service.ssh_reattach_remote_run(run_id="ft-01")
