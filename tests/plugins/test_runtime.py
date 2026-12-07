from __future__ import annotations

import hashlib
import io
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from dataforge_workbench.plugins.host import PluginHost, _next_frame
from dataforge_workbench.plugins.manifest import load_manifest
from dataforge_workbench.plugins.models import PLUGIN_API_VERSION, PLUGIN_PROTOCOL, PluginError
from dataforge_workbench.plugins.protocol import encode_frame
from dataforge_workbench.plugins.registry import (
    PluginRegistry,
    _contains_symlinks,
    _has_symlink_component,
    _tree_sha256,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _registry(tmp_path: Path) -> PluginRegistry:
    registry = PluginRegistry(
        storage_root=tmp_path / "registry",
        manifest_roots=[],
    )
    installed_root = registry.storage_root / "installed"
    installed_root.mkdir(parents=True, exist_ok=True)
    for source in FIXTURES.iterdir():
        if not source.is_dir():
            continue
        manifest = source / "dataforge-plugin.toml"
        if not manifest.is_file():
            continue
        plugin_id = next(
            line.split('"')[1]
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.startswith("id = ")
        )
        installed = installed_root / plugin_id
        shutil.copytree(source, installed)
        installed_manifest = installed / "dataforge-plugin.toml"
        installed_manifest.write_text(
            installed_manifest.read_text(encoding="utf-8").replace(
                'revision = "test-fixture"',
                f'revision = "{hashlib.sha1(plugin_id.encode()).hexdigest()}"',
            ),
            encoding="utf-8",
        )
    registry.manifest_roots = [installed_root]
    registry.discover()
    registry.set_developer_mode(True)
    for info in registry.list():
        plugin_id = info.manifest.plugin_id
        repository_url = f"https://example.invalid/{plugin_id}.git"
        environment = registry.storage_root / "environments" / plugin_id / info.manifest.revision
        environment.mkdir(parents=True, exist_ok=True)
        lock_path = environment / "dataforge-plugin.lock"
        lock_path.write_text("# isolated dependency lock\n", encoding="utf-8")
        registry.register_installed_plugin(
            plugin_id,
            repository_url=repository_url,
            revision=info.manifest.revision,
            runtime_dir=str(installed_root / plugin_id),
            environment_dir=str(environment),
            manifest_sha256=hashlib.sha256(
                (installed_root / plugin_id / "dataforge-plugin.toml").read_bytes()
            ).hexdigest(),
            tree_sha256=_tree_sha256(installed_root / plugin_id) or "",
            dependency_lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
            installed_at="2026-10-09T00:00:00Z",
        )
        registry.trust_revision(plugin_id, repository_url, info.manifest.revision)
        registry.set_health(plugin_id, "READY")
        registry.set_enabled(plugin_id, True)
    return registry


def test_developer_mode_alone_does_not_execute_plugin(tmp_path: Path, monkeypatch) -> None:
    registry = PluginRegistry(
        storage_root=tmp_path / "registry",
        manifest_roots=[FIXTURES],
    )
    registry.set_developer_mode(True)
    host = PluginHost(registry)

    def unexpected_spawn(_entrypoint: str):
        pytest.fail("untrusted plugin process must not start")

    monkeypatch.setattr(host, "_spawn", unexpected_spawn)
    with pytest.raises(PluginError) as error:
        host.health("sample-test-plugin")

    assert error.value.code == "DF903"
    assert registry.info("sample-test-plugin").state == "BLOCKED_BY_TRUST"


@pytest.mark.usefixtures("community_plugin_worker_on_windows")
def test_python_plugin_runs_only_after_exact_repository_revision_trust(tmp_path: Path) -> None:
    plugin_id = "python-fixture-plugin"
    revision = "a" * 40
    installed_root = tmp_path / "registry" / "installed"
    plugin_root = installed_root / plugin_id
    plugin_root.mkdir(parents=True)
    source = (FIXTURES / "sample" / "dataforge-plugin.toml").read_text(encoding="utf-8")
    manifest = (
        source.replace('id = "sample-test-plugin"', f'id = "{plugin_id}"')
        .replace('entrypoint = "builtin.sample"', 'entrypoint = "sample_plugin:handle"')
        .replace('source = "local"', 'source = "community"')
        .replace('revision = "test-fixture"', f'revision = "{revision}"')
        + '\n[plugin.runtime]\ntype = "python"\n'
    )
    manifest_path = plugin_root / "dataforge-plugin.toml"
    manifest_path.write_text(manifest, encoding="utf-8")
    marker = tmp_path / "registry" / "tmp" / plugin_id / "executed.txt"
    (plugin_root / "sample_plugin.py").write_text(
        "from pathlib import Path\n"
        "def handle(operation, payload):\n"
        f"    Path({str(marker)!r}).write_text('loaded', encoding='utf-8') if operation == 'process' else None\n"
        "    return {'state': 'healthy'} if operation == 'health' else {'text': payload['text'].upper()}\n",
        encoding="utf-8",
    )
    repository_url = "https://example.invalid/controlled/python-fixture.git"
    environment = tmp_path / "registry" / "environments" / plugin_id / revision
    site_packages = environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    site_packages.mkdir(parents=True)
    lock_path = environment / "dataforge-plugin.lock"
    lock_path.write_text("# isolated dependency lock\n", encoding="utf-8")
    registry = PluginRegistry(
        storage_root=tmp_path / "registry",
        manifest_roots=[installed_root],
    )
    registry.register_installed_plugin(
        plugin_id,
        repository_url=repository_url,
        revision=revision,
        runtime_dir=str(plugin_root),
        environment_dir=str(environment),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        tree_sha256=_tree_sha256(plugin_root) or "",
        dependency_lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        installed_at="2026-10-09T00:00:00Z",
    )
    registry.set_developer_mode(True)
    host = PluginHost(registry)

    with pytest.raises(PluginError) as blocked:
        host.invoke(plugin_id, "process", {"text": "hello"})
    assert blocked.value.code == "DF903"
    assert not marker.exists()

    with pytest.raises(PluginError) as wrong_repository:
        registry.trust_revision(plugin_id, "https://example.invalid/other.git", revision)
    assert wrong_repository.value.code == "DF902"
    registry.trust_revision(plugin_id, repository_url, revision)
    assert registry.info(plugin_id).enabled is False
    assert host.health(plugin_id) == {"state": "healthy"}
    with pytest.raises(PluginError) as disabled:
        host.invoke(plugin_id, "process", {"text": "hello"})
    assert disabled.value.code == "DF903"
    assert not marker.exists()
    registry.set_enabled(plugin_id, True)

    installed_info = registry.info(plugin_id)
    assert installed_info.manifest_sha256 == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert installed_info.tree_sha256 == _tree_sha256(plugin_root)
    assert load_manifest(manifest_path) == installed_info.manifest
    assert installed_info.runtime_dir == str(plugin_root)
    assert installed_info.environment_dir == str(environment)
    assert installed_info.manifest.revision == revision
    assert plugin_root.is_dir() and environment.is_dir()
    assert not _has_symlink_component(plugin_root)
    assert not _has_symlink_component(environment)
    assert plugin_root.absolute() == (registry.storage_root / "installed" / plugin_id).absolute()
    assert environment.absolute() == (registry.storage_root / "environments" / plugin_id / revision).absolute()
    assert not _contains_symlinks(plugin_root)
    assert not manifest_path.is_symlink() and manifest_path.is_file()
    assert load_manifest(manifest_path, dataforge_version=registry.dataforge_version) == installed_info.manifest
    assert installed_info.manifest.runtime_type == "python"
    assert not environment.is_symlink()
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == installed_info.manifest_sha256
    assert _tree_sha256(plugin_root) == installed_info.tree_sha256
    assert host.invoke(plugin_id, "process", {"text": "hello"}) == {"text": "HELLO"}
    assert marker.read_text(encoding="utf-8") == "loaded"
    assert not (plugin_root / "__pycache__").exists()


def test_sample_plugin_runs_out_of_process_and_shuts_down(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    host = PluginHost(registry)

    assert host.health("sample-test-plugin")["state"] == "healthy"
    assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {"text": "HELLO"}


def test_crashed_plugin_is_contained_and_timeout_is_bounded(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    host = PluginHost(registry, timeout=2.0)

    with pytest.raises(PluginError) as crashed:
        host.invoke("crash-test-plugin", "process", {})
    assert crashed.value.code == "DF910"

    with pytest.raises(PluginError) as timed_out:
        PluginHost(registry, timeout=0.2).invoke(
            "slow-test-plugin", "process", {"delay_seconds": 1.0}
        )
    assert timed_out.value.code == "DF910"


def test_host_records_safe_phase_for_unexpected_runtime_exception(tmp_path: Path, monkeypatch) -> None:
    registry = _registry(tmp_path)
    host = PluginHost(registry)

    def unexpected_spawn(_entrypoint: str):
        raise RuntimeError("must not escape into diagnostics")

    monkeypatch.setattr(host, "_spawn", unexpected_spawn)

    with pytest.raises(RuntimeError):
        host.invoke("sample-test-plugin", "process", {"text": "private payload"})

    assert host.invocation_phase == "CHILD_SPAWN"


def test_host_records_response_phase_for_plugin_operation_failure(tmp_path: Path) -> None:
    host = PluginHost(_registry(tmp_path))

    with pytest.raises(PluginError) as failure:
        host.invoke("sample-test-plugin", "process", {"text": None})

    assert failure.value.code == "DF910"
    assert host.invocation_phase == "TEARDOWN"
    assert host.invocation_diagnostic == {
        "child_spawn_attempted": True,
        "child_exit_code": 0,
        "protocol_stage": "OPERATION_RESPONSE_VALIDATE",
        "error_category": "OTHER_INTERNAL",
        "response_received": True,
        "response_valid": True,
        "operation_completed": False,
        "operation_phase": "REAP",
        "teardown_class": "CLEAN_EXIT",
    }


def test_disabled_plugin_cannot_be_invoked(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    registry.set_enabled("sample-test-plugin", False)

    with pytest.raises(PluginError) as error:
        PluginHost(registry).invoke("sample-test-plugin", "process", {"text": "x"})
    assert error.value.code == "DF903"


def test_plugin_cancellation_is_contained_and_host_remains_usable(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    host = PluginHost(registry, timeout=5.0)
    host.health = lambda _plugin_id, timeout=None: {"state": "healthy"}
    failures: list[PluginError] = []

    def invoke_slow_plugin() -> None:
        try:
            host.invoke("slow-test-plugin", "process", {"delay_seconds": 2.0})
        except PluginError as exc:
            failures.append(exc)

    thread = threading.Thread(target=invoke_slow_plugin)
    thread.start()
    deadline = time.monotonic() + 3.0
    while "slow-test-plugin" not in host._active and time.monotonic() < deadline:
        time.sleep(0.005)
    assert "slow-test-plugin" in host._active
    assert host.cancel("slow-test-plugin") is True
    thread.join(timeout=3.0)

    assert not thread.is_alive()
    assert len(failures) == 1
    assert failures[0].code == "DF909"
    assert host.invoke("slow-test-plugin", "process", {"delay_seconds": 0.01}) == {
        "state": "complete"
    }


def test_cancelled_truncated_plugin_frame_is_not_misreported_as_crash() -> None:
    frames: queue.Queue[object] = queue.Queue()
    frames.put(PluginError("protocol_invalid"))

    class TerminatedProcess:
        @staticmethod
        def poll() -> int:
            return -15

    with pytest.raises(PluginError) as cancelled:
        _next_frame(frames, TerminatedProcess(), 1.0, "slow-test-plugin", {"slow-test-plugin"})

    assert cancelled.value.code == "DF909"


def test_cancel_before_initial_send_is_not_misreported_as_crash(tmp_path: Path, monkeypatch) -> None:
    registry = _registry(tmp_path)
    host = PluginHost(registry)
    host.health = lambda _plugin_id, timeout=None: {"state": "healthy"}

    class TerminatedProcess:
        stdin = io.BytesIO()
        stdout = io.BytesIO()
        stderr = io.BytesIO()

        def __init__(self) -> None:
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = -15

    process = TerminatedProcess()
    monkeypatch.setattr(host, "_spawn", lambda _entrypoint: process)

    def cancel_during_send(_stream, _value) -> None:
        assert host.cancel("slow-test-plugin") is True
        raise PluginError("process_crashed")

    monkeypatch.setattr(host, "_send", cancel_during_send)
    with pytest.raises(PluginError) as cancelled:
        host.invoke("slow-test-plugin", "process", {})

    assert cancelled.value.code == "DF909"
    assert host._active == {}
    assert host._cancelled == set()


def test_host_rejects_malformed_plugin_response(tmp_path: Path, monkeypatch) -> None:
    registry = _registry(tmp_path)
    host = PluginHost(registry)
    host.health = lambda _plugin_id, timeout=None: {"state": "healthy"}

    ready = {
        "protocol": PLUGIN_PROTOCOL,
        "type": "ready",
        "api_version": PLUGIN_API_VERSION,
    }
    mismatched = {
        "protocol": PLUGIN_PROTOCOL,
        "type": "response",
        "id": "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "ok": True,
        "result": {"text": "not correlated to the request"},
    }

    class FakeProcess:
        stdin = io.BytesIO()
        stdout = io.BytesIO(encode_frame(ready) + encode_frame(mismatched))
        stderr = io.BytesIO()

        @staticmethod
        def poll() -> int:
            return 0

    monkeypatch.setattr(host, "_spawn", lambda _entrypoint: FakeProcess())
    with pytest.raises(PluginError) as error:
        host.invoke("sample-test-plugin", "process", {"text": "hello"})

    assert error.value.code == "DF907"
    assert registry.state("sample-test-plugin") == "FAILED"
    assert host.invocation_diagnostic["response_received"] is True
    assert host.invocation_diagnostic["response_valid"] is False


def _spawn_teardown_fixture(tmp_path: Path, mode: str) -> subprocess.Popen[bytes]:
    child = tmp_path / f"plugin-child-{mode}.py"
    child.write_text(
        "import json, os, signal, subprocess, sys, time\n"
        "def read_frame():\n"
        "    prefix = sys.stdin.buffer.read(4)\n"
        "    if not prefix: return None\n"
        "    size = int.from_bytes(prefix, 'big')\n"
        "    return json.loads(sys.stdin.buffer.read(size))\n"
        "def write_frame(value):\n"
        "    body = json.dumps(value, separators=(',', ':')).encode()\n"
        "    sys.stdout.buffer.write(len(body).to_bytes(4, 'big') + body)\n"
        "    sys.stdout.buffer.flush()\n"
        f"mode = {mode!r}\n"
        "read_frame()\n"
        "if mode == 'early_eof': sys.exit(0)\n"
        "write_frame({'protocol':'dataforge.plugin.v1','type':'ready','api_version':1})\n"
        "request = read_frame()\n"
        "if mode == 'health_hang' and request['operation'] == 'health':\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    while True: time.sleep(1)\n"
        "if mode == 'never_response':\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    while True: time.sleep(1)\n"
        "if mode == 'stdout_flood':\n"
        "    sys.stdout.buffer.write(b'not-protocol' + b'x' * (4 * 1024 * 1024))\n"
        "    sys.stdout.buffer.flush()\n"
        "    while True: time.sleep(1)\n"
        "if mode == 'stderr_flood':\n"
        "    sys.stderr.buffer.write(b'x' * (4 * 1024 * 1024))\n"
        "    sys.stderr.buffer.flush()\n"
        "if mode == 'descendant_holds_pipe':\n"
        "    child = subprocess.Popen([sys.executable, '-c', \"import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)\"])\n"
        f"    open({str(tmp_path / 'descendant-pid').__repr__()}, 'w').write(str(child.pid))\n"
        "if mode == 'exit_before_response': sys.exit(0)\n"
        "result = {'state':'healthy'} if request['operation'] == 'health' else {'text':'HELLO!'}\n"
        "write_frame({'protocol':'dataforge.plugin.v1','type':'response','id':request['id'],"
        "'ok':True,'result':result})\n"
        "if mode in {'exit_after_response', 'descendant_holds_pipe'}: sys.exit(0)\n"
        "if mode == 'nonzero_after_response': os._exit(17)\n"
        "if mode == 'hang_after_response':\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    while True: time.sleep(1)\n"
        "if mode in {'peer_closed_stdin', 'broken_pipe_on_eof'}:\n"
        "    sys.stdin.close()\n"
        f"    open({str(tmp_path / 'peer-closed').__repr__()}, 'w').close()\n"
        f"    while not os.path.exists({str(tmp_path / 'release-child').__repr__()}): time.sleep(0.001)\n"
        "    sys.exit(0)\n"
        "if mode == 'stubborn_eof':\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    read_frame()\n"
        "    while True: time.sleep(1)\n"
        "else:\n"
        "    read_frame()  # one-shot host signals completion by closing stdin\n",
        encoding="utf-8",
    )
    process = subprocess.Popen(
        [sys.executable, str(child), mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    process._dataforge_new_session = os.name == "posix"
    return process


class _WaitUntilExited:
    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self.process = process

    def __getattr__(self, name: str):
        return getattr(self.process, name)

    def poll(self) -> int | None:
        return self.process.poll()


class _ReleaseChildOnEof:
    def __init__(self, process: subprocess.Popen[bytes], tmp_path: Path, *, broken_pipe: bool = False) -> None:
        self.process = process
        self.stdin = _PeerClosedStdin(process.stdin, tmp_path, broken_pipe=broken_pipe)

    def __getattr__(self, name: str):
        return getattr(self.process, name)

class _PeerClosedStdin:
    def __init__(self, stream, tmp_path: Path, *, broken_pipe: bool) -> None:
        self.stream = stream
        self.peer_closed = tmp_path / "peer-closed"
        self.release_child = tmp_path / "release-child"
        self.broken_pipe = broken_pipe

    @property
    def closed(self) -> bool:
        return self.stream.closed

    def write(self, value: bytes) -> int:
        return self.stream.write(value)

    def flush(self) -> None:
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()
        deadline = time.monotonic() + 2.0
        while not self.peer_closed.exists() and time.monotonic() < deadline:
            time.sleep(0.001)
        assert self.peer_closed.exists()
        self.release_child.touch()
        if self.broken_pipe:
            raise BrokenPipeError()


def _host_with_teardown_child(
    tmp_path: Path,
    monkeypatch,
    mode: str,
    *,
    process_holder: list[subprocess.Popen[bytes]] | None = None,
) -> PluginHost:
    registry = _registry(tmp_path)
    host = PluginHost(registry, timeout=0.2)
    host.health = lambda _plugin_id, timeout=None: {"state": "healthy"}

    def spawn(_entrypoint: str):
        process = _spawn_teardown_fixture(tmp_path, mode)
        if process_holder is not None:
            process_holder.append(process)
        if mode == "exit_after_response":
            return _WaitUntilExited(process)
        if mode in {"peer_closed_stdin", "broken_pipe_on_eof"}:
            return _ReleaseChildOnEof(
                process, tmp_path, broken_pipe=mode == "broken_pipe_on_eof"
            )
        return process

    monkeypatch.setattr(host, "_spawn", spawn)
    return host


def _host_with_mode_sequence(
    tmp_path: Path,
    monkeypatch,
    modes: list[str],
    children: list[subprocess.Popen[bytes]],
) -> PluginHost:
    registry = _registry(tmp_path)
    host = PluginHost(registry, timeout=0.15)
    pending = list(modes)

    def spawn(_entrypoint: str):
        mode = pending.pop(0)
        process = _spawn_teardown_fixture(tmp_path, mode)
        children.append(process)
        return process

    monkeypatch.setattr(host, "_spawn", spawn)
    return host


def test_valid_response_survives_child_exit_before_eof(tmp_path: Path, monkeypatch) -> None:
    host = _host_with_teardown_child(tmp_path, monkeypatch, "exit_after_response")

    assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {
        "text": "HELLO!"
    }
    assert host.invocation_diagnostic["response_received"] is True
    assert host.invocation_diagnostic["response_valid"] is True
    assert host.invocation_diagnostic["operation_completed"] is True
    assert host.invocation_diagnostic["operation_phase"] == "REAP"
    assert host.invocation_diagnostic["teardown_class"] in {
        "PEER_ALREADY_EXITED_CLEANLY", "CLEAN_EXIT",
    }
    assert host.invocation_diagnostic["child_exit_code"] == 0


def test_immediate_clean_exit_after_response_is_deterministic_across_repeated_calls(
    tmp_path: Path, monkeypatch
) -> None:
    host = _host_with_teardown_child(tmp_path, monkeypatch, "exit_after_response")

    for _ in range(10):
        assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {
            "text": "HELLO!"
        }
        assert host.invocation_diagnostic["operation_completed"] is True
        assert host.invocation_diagnostic["child_exit_code"] == 0


def test_health_uses_one_shot_eof_lifecycle(tmp_path: Path) -> None:
    host = PluginHost(_registry(tmp_path))

    assert host.health("sample-test-plugin") == {"state": "healthy"}
    assert host.invocation_diagnostic["response_received"] is True
    assert host.invocation_diagnostic["response_valid"] is True
    assert host.invocation_diagnostic["operation_completed"] is True
    assert host.invocation_diagnostic["child_exit_code"] == 0
    assert host.invocation_diagnostic["teardown_class"] == "CLEAN_EXIT"


def test_valid_response_survives_peer_closing_stdin_before_host_eof(
    tmp_path: Path, monkeypatch
) -> None:
    host = _host_with_teardown_child(tmp_path, monkeypatch, "peer_closed_stdin")

    assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {
        "text": "HELLO!"
    }
    assert host.invocation_diagnostic["response_received"] is True
    assert host.invocation_diagnostic["response_valid"] is True
    assert host.invocation_diagnostic["operation_completed"] is True
    assert host.invocation_diagnostic["teardown_class"] == "CLEAN_EXIT"
    assert host.invocation_diagnostic["child_exit_code"] == 0


def test_valid_response_survives_broken_pipe_during_eof_teardown(
    tmp_path: Path, monkeypatch
) -> None:
    host = _host_with_teardown_child(tmp_path, monkeypatch, "broken_pipe_on_eof")

    assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {
        "text": "HELLO!"
    }
    assert host.invocation_diagnostic["response_received"] is True
    assert host.invocation_diagnostic["response_valid"] is True
    assert host.invocation_diagnostic["operation_completed"] is True
    assert host.invocation_diagnostic["teardown_class"] == "PEER_CLOSED_DURING_EOF"
    assert host.invocation_diagnostic["child_exit_code"] == 0


def test_normal_eof_shutdown_returns_cleanly(tmp_path: Path, monkeypatch) -> None:
    host = _host_with_teardown_child(tmp_path, monkeypatch, "normal_eof")

    assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {
        "text": "HELLO!"
    }
    assert host.invocation_diagnostic["response_received"] is True
    assert host.invocation_diagnostic["response_valid"] is True
    assert host.invocation_diagnostic["operation_completed"] is True
    assert host.invocation_diagnostic["teardown_class"] == "CLEAN_EXIT"
    assert host.invocation_diagnostic["child_exit_code"] == 0


def test_exit_before_valid_operation_response_remains_failure(
    tmp_path: Path, monkeypatch
) -> None:
    host = _host_with_teardown_child(tmp_path, monkeypatch, "exit_before_response")

    with pytest.raises(PluginError) as failure:
        host.invoke("sample-test-plugin", "process", {"text": "hello"})

    assert failure.value.code == "DF910"
    assert host.invocation_diagnostic["response_received"] is False
    assert host.invocation_diagnostic["response_valid"] is False
    assert host.invocation_diagnostic["child_exit_code"] == 0


def test_valid_response_followed_by_nonzero_exit_remains_failure(
    tmp_path: Path, monkeypatch
) -> None:
    host = _host_with_teardown_child(tmp_path, monkeypatch, "nonzero_after_response")

    with pytest.raises(PluginError) as failure:
        host.invoke("sample-test-plugin", "process", {"text": "hello"})

    assert failure.value.code == "DF910"
    assert host.invocation_diagnostic["child_exit_code"] == 17
    assert host.invocation_diagnostic["response_received"] is True
    assert host.invocation_diagnostic["response_valid"] is True


def test_child_ignoring_eof_and_term_is_killed_and_reaped(
    tmp_path: Path, monkeypatch
) -> None:
    children: list[subprocess.Popen[bytes]] = []
    host = _host_with_teardown_child(
        tmp_path, monkeypatch, "stubborn_eof", process_holder=children
    )

    assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {
        "text": "HELLO!"
    }
    assert len(children) == 1
    assert children[0].poll() is not None
    assert children[0].returncode == (1 if sys.platform == "win32" else -9)
    assert host.invocation_diagnostic["response_valid"] is True
    assert host.invocation_diagnostic["operation_completed"] is True
    assert host.invocation_diagnostic["teardown_class"] == "FORCED_REAP"
    assert host.invocation_diagnostic["timeout_stage"] in {"STDOUT_DRAIN", "REAP"}
    assert host._active == {}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group teardown test")
def test_descendant_holding_pipe_is_killed_with_one_shot_process_group(
    tmp_path: Path, monkeypatch
) -> None:
    children: list[subprocess.Popen[bytes]] = []
    host = _host_with_teardown_child(
        tmp_path, monkeypatch, "descendant_holds_pipe", process_holder=children
    )
    started = time.monotonic()

    assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {
        "text": "HELLO!"
    }

    descendant_pid = int((tmp_path / "descendant-pid").read_text(encoding="utf-8"))
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(descendant_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    else:
        pytest.fail("plugin descendant survived bounded process-group teardown")
    assert children[0].poll() == 0
    assert host.invocation_diagnostic["teardown_class"] == "FORCED_REAP"
    assert host.invocation_diagnostic["timeout_stage"] == "STDOUT_DRAIN"
    assert time.monotonic() - started < 3.0


@pytest.mark.parametrize(
    ("mode", "expected_code", "expected_timeout_stage"),
    [
        ("never_response", "DF910", "RESPONSE_READ"),
        ("stdout_flood", "DF910", None),
        ("early_eof", "DF910", None),
        ("exit_before_response", "DF910", None),
        ("nonzero_after_response", "DF910", None),
        ("stderr_flood", None, None),
        ("exit_after_response", None, None),
        ("hang_after_response", None, "STDOUT_DRAIN"),
    ],
)
def test_one_shot_lifecycle_failures_are_bounded_and_host_recovers(
    tmp_path: Path,
    monkeypatch,
    mode: str,
    expected_code: str | None,
    expected_timeout_stage: str | None,
) -> None:
    children: list[subprocess.Popen[bytes]] = []
    host = _host_with_mode_sequence(
        tmp_path, monkeypatch, ["exit_after_response", mode, "exit_after_response"], children
    )
    host.timeout = 1.0
    started = time.monotonic()
    if expected_code is None:
        assert host.invoke("sample-test-plugin", "process", {"text": "hello"}) == {
            "text": "HELLO!"
        }
    else:
        with pytest.raises(PluginError) as failure:
            host.invoke("sample-test-plugin", "process", {"text": "hello"})
        assert failure.value.code == expected_code
        assert host.invocation_diagnostic["child_spawn_attempted"] is True
        if expected_timeout_stage is not None:
            assert host.invocation_diagnostic["timeout_stage"] == expected_timeout_stage
            assert host.invocation_diagnostic["failure_class"] == "TIMEOUT"
    assert time.monotonic() - started < 3.0
    assert host.health("sample-test-plugin") == {"state": "healthy"}
    assert time.monotonic() - started < 3.0
    assert len(children) == 3
    assert all(child.poll() is not None for child in children)
    assert host._active == {}


def test_health_hang_is_bounded_keeps_disabled_plugin_and_host_usable(
    tmp_path: Path, monkeypatch
) -> None:
    children: list[subprocess.Popen[bytes]] = []
    host = _host_with_mode_sequence(
        tmp_path, monkeypatch, ["health_hang", "exit_after_response"], children
    )
    host.registry.set_enabled("sample-test-plugin", False)
    started = time.monotonic()

    with pytest.raises(PluginError) as failure:
        host.health("sample-test-plugin")

    assert failure.value.code == "DF910"
    assert host.invocation_diagnostic["timeout_stage"] == "RESPONSE_READ"
    assert host.invocation_diagnostic["failure_class"] == "TIMEOUT"
    assert host.registry.info("sample-test-plugin").enabled is False
    assert time.monotonic() - started < 3.0
    assert host.health("sample-test-plugin") == {"state": "healthy"}
    assert host.registry.info("sample-test-plugin").enabled is False
    assert children[0].poll() is not None
    assert children[1].poll() == 0


def test_disabled_plugin_is_rejected_before_spawn(tmp_path: Path, monkeypatch) -> None:
    registry = _registry(tmp_path)
    registry.set_enabled("sample-test-plugin", False)
    host = PluginHost(registry)

    def unexpected_spawn(_entrypoint: str):
        pytest.fail("disabled plugin must be rejected before child spawn")

    monkeypatch.setattr(host, "_spawn", unexpected_spawn)
    with pytest.raises(PluginError) as failure:
        host.invoke("sample-test-plugin", "process", {"text": "hello"})

    assert failure.value.code == "DF903"
    assert host.invocation_diagnostic["child_spawn_attempted"] is False
