from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

import dataforge_workbench.desktop.adapter as adapter_module
import dataforge_workbench.plugins.installer as installer_module
from dataforge_workbench.desktop.__main__ import serve
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import (
    PROTOCOL_VERSION,
    encode_frame,
    parse_request,
    read_frame,
)
from dataforge_workbench.plugins.host import PluginHost
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.plugins.registry import PluginRegistry, _tree_sha256


def _request(method: str, payload: dict[str, object]) -> object:
    return parse_request(
        json.dumps({
            "protocol": "dataforge.desktop.v1",
            "type": "request",
            "id": str(uuid4()),
            "method": method,
            "payload": payload,
        }).encode()
    )


def _register_plugin_revision(
    registry: PluginRegistry,
    plugin_id: str,
    revision: str,
    repository_url: str,
    installed: Path,
) -> None:
    environment = registry.storage_root / "environments" / plugin_id / revision
    site_packages = environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    site_packages.mkdir(parents=True)
    lock_path = environment / "dataforge-plugin.lock"
    lock_path.write_text("# test lock\n", encoding="utf-8")
    manifest_path = installed / "dataforge-plugin.toml"
    registry.register_installed_plugin(
        plugin_id,
        repository_url=repository_url,
        revision=revision,
        runtime_dir=str(installed),
        environment_dir=str(environment),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        tree_sha256=_tree_sha256(installed) or "",
        dependency_lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        installed_at="2026-10-10T00:00:00Z",
    )


def _install_test_python_plugin(
    storage_root: Path,
    *,
    plugin_id: str,
    revision: str,
    repository_url: str,
    module_source: str,
) -> PluginRegistry:
    installed_root = storage_root / "installed"
    installed = installed_root / plugin_id
    installed.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(Path(__file__).parent.parent / "plugins" / "fixtures" / "sample", installed)
    manifest_path = installed / "dataforge-plugin.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8")
        .replace('id = "sample-test-plugin"', f'id = "{plugin_id}"')
        .replace('entrypoint = "builtin.sample"', 'entrypoint = "fixture_plugin:run"')
        .replace('source = "local"', 'source = "community"'),
        encoding="utf-8",
    )
    (installed / "fixture_plugin.py").write_text(module_source, encoding="utf-8")
    with manifest_path.open("a", encoding="utf-8") as stream:
        stream.write("\n[plugin.runtime]\ntype = \"python\"\n")
    registry = PluginRegistry(storage_root=storage_root, manifest_roots=[installed_root])
    _register_plugin_revision(registry, plugin_id, revision, repository_url, installed)
    return registry


def _serve_plugin_messages(
    adapter: DesktopAdapter,
    messages: list[tuple[str, dict[str, object]]],
    monkeypatch,
) -> list[dict[str, object]]:
    class PreparedAdapter:
        def dispatch(self, request):
            return adapter.dispatch(request)

        def close(self) -> None:
            pass

    monkeypatch.setattr("dataforge_workbench.desktop.__main__.DesktopAdapter", PreparedAdapter)
    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + b"".join(
            encode_frame(json.dumps({
                "protocol": PROTOCOL_VERSION,
                "type": "request",
                "id": str(uuid4()),
                "method": method,
                "payload": payload,
            }).encode())
            for method, payload in messages
        )
    )
    output = io.BytesIO()
    assert serve(incoming, output) == 0
    output.seek(0)
    return [json.loads(frame) for frame in iter(lambda: read_frame(output), None)]


@pytest.mark.usefixtures("community_plugin_worker_on_windows")
def test_plugin_invoke_uses_installed_revision_not_manifest_revision(tmp_path, monkeypatch) -> None:
    plugin_id = "sample-test-plugin"
    revision_a = "046f76a80243b67280e6b61cb8d0df45bcf24a3f"
    revision_b = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://example.invalid/sample-test-plugin.git"
    storage_root = tmp_path / "plugins"
    installed = storage_root / "installed" / plugin_id
    installed.parent.mkdir(parents=True)
    shutil.copytree(Path(__file__).parent.parent / "plugins" / "fixtures" / "sample", installed)
    manifest_path = installed / "dataforge-plugin.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8")
        .replace('entrypoint = "builtin.sample"', 'entrypoint = "fixture_plugin:run"')
        .replace('revision = "test-fixture"', 'revision = "revision-a"')
        .replace('source = "local"', 'source = "community"'),
        encoding="utf-8",
    )
    # The installed-product gate separately exercises the exact remote Revision B bytes.
    (installed / "fixture_plugin.py").write_text(
        "def run(operation, payload):\n"
        "    if operation == 'health': return {'state': 'healthy'}\n"
        "    if operation == 'process': return {'text': payload['text'].upper() + '!'}\n"
        "    raise ValueError('unsupported operation')\n",
        encoding="utf-8",
    )
    with manifest_path.open("a", encoding="utf-8") as manifest_file:
        manifest_file.write("\n[plugin.runtime]\ntype = \"python\"\n")
    registry = PluginRegistry(storage_root=storage_root, manifest_roots=[installed.parent])
    _register_plugin_revision(registry, plugin_id, revision_a, repository_url, installed)
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision_a)
    registry.set_health(plugin_id, "READY")
    registry.set_enabled(plugin_id, True)
    _register_plugin_revision(registry, plugin_id, revision_b, repository_url, installed)
    registry.set_developer_mode(False)

    info = registry.info(plugin_id)
    assert info.manifest.revision == "revision-a"
    assert info.revision == revision_b
    assert info.state == "BLOCKED_BY_TRUST"

    adapter = DesktopAdapter(start_workers=False)
    host = PluginHost(registry)
    adapter._plugin_registry = registry
    adapter._plugin_host = host
    deny_spawn = [False]
    actual_spawn_python = host._spawn_python

    def unexpected_spawn(*_args: object):
        if deny_spawn[0]:
            pytest.fail("untrusted or disabled plugin must be rejected before spawn")
        return actual_spawn_python(*_args)

    monkeypatch.setattr(host, "_spawn_python", unexpected_spawn)

    class GuardingAdapter:
        def __init__(self) -> None:
            pass

        def dispatch(self, request):
            if request.method == "plugin.invoke":
                info = registry.info(plugin_id)
                deny_spawn[0] = info.trusted_revision != revision_b or not info.enabled
            else:
                deny_spawn[0] = False
            return adapter.dispatch(request)

        def close(self) -> None:
            pass

    monkeypatch.setattr("dataforge_workbench.desktop.__main__.DesktopAdapter", GuardingAdapter)

    def frame(method: str, payload: dict[str, object]) -> bytes:
        return encode_frame(json.dumps({
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": str(uuid4()),
            "method": method,
            "payload": payload,
        }).encode())

    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + frame("plugin.developer_mode.set", {
            "enabled": "true", "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE",
        })
        + frame("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "hello"}})
        + frame("plugin.trust_revision", {
            "plugin_id": plugin_id, "repository_url": repository_url,
            "revision": "revision-a", "confirmation": "TRUST_EXACT_PLUGIN_REVISION",
        })
        + frame("plugin.trust_revision", {
            "plugin_id": plugin_id, "repository_url": repository_url,
            "revision": revision_a, "confirmation": "TRUST_EXACT_PLUGIN_REVISION",
        })
        + frame("plugin.trust_revision", {
            "plugin_id": plugin_id, "repository_url": repository_url,
            "revision": revision_b, "confirmation": "TRUST_EXACT_PLUGIN_REVISION",
        })
        + frame("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "true"})
        + frame("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "hello"}})
        + frame("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "false"})
        + frame("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "hello"}})
        + frame("plugin.developer_mode.set", {
            "enabled": "false", "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE",
        })
        + frame("shutdown", {})
    )
    output = io.BytesIO()
    result = serve(incoming, output)
    assert result == 0

    output.seek(0)
    messages = []
    while (response := read_frame(output)) is not None:
        messages.append(json.loads(response))
    assert messages[0]["type"] == "ready"
    responses = messages[1:-1]
    assert responses[0]["result"]["developer_mode"] is True
    assert responses[1]["diagnostics"][0]["code"] == "DF903"
    assert responses[2]["diagnostics"][0]["code"] == "DF618"
    assert responses[3]["diagnostics"][0]["code"] == "DF902"
    assert responses[4]["result"]["plugin"]["revision"] == revision_b
    assert responses[5]["result"]["plugin"]["enabled"] is True
    assert responses[6]["result"] == {"text": "HELLO!"}
    assert responses[7]["result"]["plugin"]["enabled"] is False
    assert responses[8]["diagnostics"][0]["code"] == "DF903"
    assert responses[9]["result"]["developer_mode"] is False


def test_plugin_invoke_rejects_undeclared_transform_before_spawn(tmp_path, monkeypatch) -> None:
    plugin_id = "sample-test-plugin"
    revision = "c" * 40
    repository_url = "https://example.invalid/sample-test-plugin.git"
    storage_root = tmp_path / "plugins"
    installed = storage_root / "installed" / plugin_id
    installed.parent.mkdir(parents=True)
    shutil.copytree(Path(__file__).parent.parent / "plugins" / "fixtures" / "sample", installed)
    manifest_path = installed / "dataforge-plugin.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8")
        .replace('capabilities = ["transform"]', 'capabilities = ["qa"]')
        .replace('source = "local"', 'source = "community"'),
        encoding="utf-8",
    )
    registry = PluginRegistry(storage_root=storage_root, manifest_roots=[installed.parent])
    _register_plugin_revision(registry, plugin_id, revision, repository_url, installed)
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision)
    registry.set_health(plugin_id, "READY")
    registry.set_enabled(plugin_id, True)
    adapter = DesktopAdapter(start_workers=False)
    host = PluginHost(registry)
    adapter._plugin_registry = registry
    adapter._plugin_host = host

    def unexpected_spawn(*_args: object):
        pytest.fail("undeclared transform capability must be rejected before spawn")

    with monkeypatch.context() as blocked:
        blocked.setattr(host, "_spawn", unexpected_spawn)
        blocked.setattr(host, "_spawn_python", unexpected_spawn)
        with pytest.raises(ProtocolFault) as denied:
            adapter.dispatch(
                _request("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "hello"}})
            )
    assert denied.value.code == "DF902"


def test_plugin_list_exposes_builtin_provenance_and_no_sandbox_claim(tmp_path) -> None:
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = PluginRegistry(storage_root=tmp_path / "plugins")

    result = adapter.dispatch(_request("plugin.list", {}))

    direct = next(item for item in result["plugins"] if item["id"] == "dataforge-plugin-direct-url")
    assert direct["trust_class"] == "DATAFORGE_VERIFIED"
    assert direct["state"] == "ENABLED"
    assert direct["execution_boundary"] == "OUT_OF_PROCESS_NOT_OS_SANDBOXED"
    assert direct["permission_semantics"] == "DATAFORGE_HOST_MEDIATED"
    assert result["developer_mode"] is False


def test_developer_mode_setting_does_not_enable_external_code(tmp_path) -> None:
    adapter = DesktopAdapter(start_workers=False)
    registry = PluginRegistry(
        storage_root=tmp_path / "plugins",
        manifest_roots=[__import__("pathlib").Path(__file__).parent.parent / "plugins" / "fixtures"],
    )
    adapter._plugin_registry = registry
    adapter._plugin_host = PluginHost(registry)

    result = adapter.dispatch(
        _request("plugin.developer_mode.set", {"enabled": "true", "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE"})
    )
    plugins = adapter.dispatch(_request("plugin.list", {}))["plugins"]
    external = next(item for item in plugins if item["id"] == "sample-test-plugin")

    assert result["developer_mode"] is True
    assert external["enabled"] is False
    assert external["state"] == "BLOCKED_BY_TRUST"


def test_untrusted_external_plugin_cannot_be_enabled_through_ipc(tmp_path) -> None:
    adapter = DesktopAdapter(start_workers=False)
    registry = PluginRegistry(
        storage_root=tmp_path / "plugins",
        manifest_roots=[__import__("pathlib").Path(__file__).parent.parent / "plugins" / "fixtures"],
    )
    adapter._plugin_registry = registry

    with pytest.raises(ProtocolFault) as error:
        adapter.dispatch(
            _request("plugin.set_enabled", {"plugin_id": "sample-test-plugin", "enabled": "true"})
        )

    assert error.value.code == "DF902"


def test_plugin_invocation_failure_exposes_only_safe_runtime_phase(tmp_path) -> None:
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = PluginRegistry(storage_root=tmp_path / "plugins")
    host = Mock()
    host.invocation_phase = "RESPONSE_WAIT"
    host.invocation_diagnostic = {
        "child_spawn_attempted": True,
        "child_exit_code": 17,
        "protocol_stage": "OPERATION_RESPONSE_READ",
        "error_category": "CHILD_EXITED",
        "response_received": True,
        "response_valid": False,
        "operation_completed": False,
        "operation_phase": "RESPONSE_VALIDATE",
        "teardown_class": "PEER_EXITED_NONZERO",
        "raw_traceback": "must not cross the boundary",
    }
    host.invoke.side_effect = RuntimeError("raw plugin exception sentinel")
    adapter._plugin_host = host

    with pytest.raises(ProtocolFault) as failure:
        adapter.dispatch(
            _request(
                "plugin.invoke",
                {
                    "plugin_id": "fixture-e4",
                    "payload": {"text": "private payload sentinel"},
                },
            )
        )

    assert failure.value.code == "DF910"
    assert failure.value.diagnostic()["details"] == {
        "response_received": True,
        "response_valid": False,
        "operation_completed": False,
        "operation_phase": "RESPONSE_VALIDATE",
        "protocol_stage": "OPERATION_RESPONSE_READ",
        "child_spawn_attempted": True,
        "child_exit_code": 17,
        "teardown_class": "PEER_EXITED_NONZERO",
    }
    assert "must not cross the boundary" not in json.dumps(failure.value.diagnostic())
    result = adapter.dispatch(_request("plugin.list", {}))
    assert result["recent_plugin_failure"] == {
        "plugin_id": "fixture-e4",
        "revision": None,
        "operation": "process",
        "diagnostic_code": "DF910",
        "phase": "RESPONSE_WAIT",
        "child_spawn_attempted": True,
        "child_exit_code": 17,
        "protocol_stage": "OPERATION_RESPONSE_READ",
        "error_category": "CHILD_EXITED",
    }
    serialized = json.dumps(result)
    assert "raw plugin exception sentinel" not in serialized
    assert "private payload sentinel" not in serialized


def test_successful_plugin_invocation_clears_previous_safe_failure(tmp_path) -> None:
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = PluginRegistry(storage_root=tmp_path / "plugins")
    host = Mock()
    host.invocation_phase = "COMPLETE"
    host.invoke.return_value = {"text": "HELLO!"}
    adapter._plugin_host = host
    adapter._last_plugin_invocation_failure = {
        "plugin_id": "fixture-e4",
        "diagnostic_code": "DF910",
        "phase": "RESPONSE_WAIT",
    }

    assert adapter.dispatch(
        _request("plugin.invoke", {"plugin_id": "fixture-e4", "payload": {"text": "hello"}})
    ) == {"text": "HELLO!"}
    assert adapter.dispatch(_request("plugin.list", {}))["recent_plugin_failure"] is None


def test_plugin_health_failure_keeps_revision_disabled_before_enable(tmp_path) -> None:
    adapter = DesktopAdapter(start_workers=False)
    registry = Mock()
    registry.storage_root = tmp_path / "plugins"
    registry.validate_enable.return_value = None
    host = Mock()
    host.invocation_phase = "RESPONSE_WAIT"
    host.invocation_diagnostic = {
        "child_spawn_attempted": True,
        "child_exit_code": 2,
        "protocol_stage": "HEALTH_RESPONSE_READ",
        "error_category": "CHILD_EXITED",
    }
    host.health.side_effect = PluginError("health_failed")
    adapter._plugin_registry = registry
    adapter._plugin_host = host

    with pytest.raises(ProtocolFault) as error:
        adapter.dispatch(
            _request("plugin.set_enabled", {"plugin_id": "community-plugin", "enabled": "true"})
        )

    assert error.value.code == "DF904"
    registry.validate_enable.assert_called_once_with("community-plugin")
    host.health.assert_called_once_with("community-plugin")
    registry.set_enabled.assert_not_called()
    assert adapter._last_plugin_invocation_failure == {
        "plugin_id": "community-plugin",
        "revision": None,
        "operation": "enable.health",
        "diagnostic_code": "DF904",
        "phase": "RESPONSE_WAIT",
        "child_spawn_attempted": True,
        "child_exit_code": 2,
        "protocol_stage": "HEALTH_RESPONSE_READ",
        "error_category": "CHILD_EXITED",
    }


def test_unexpected_enable_health_failure_is_sanitized_as_df910(tmp_path) -> None:
    adapter = DesktopAdapter(start_workers=False)
    registry = Mock()
    registry.storage_root = tmp_path / "plugins"
    registry.validate_enable.return_value = None
    host = Mock()
    host.invocation_phase = "REGISTRY_VERIFICATION"
    host.invocation_diagnostic = {
        "child_spawn_attempted": False,
        "child_exit_code": None,
        "protocol_stage": "REGISTRY_VERIFICATION",
        "error_category": "OTHER_INTERNAL",
    }
    host.health.side_effect = RuntimeError("traceback secret environment sentinel")
    adapter._plugin_registry = registry
    adapter._plugin_host = host

    with pytest.raises(ProtocolFault) as error:
        adapter.dispatch(
            _request("plugin.set_enabled", {"plugin_id": "community-plugin", "enabled": "true"})
        )

    assert error.value.code == "DF910"
    registry.set_enabled.assert_not_called()
    record = adapter._last_plugin_invocation_failure
    assert record is not None
    assert record["operation"] == "enable.health"
    assert record["diagnostic_code"] == "DF910"
    assert record["child_spawn_attempted"] is False
    assert record["error_category"] == "OTHER_INTERNAL"
    assert "traceback secret environment sentinel" not in json.dumps(record)


def test_malformed_health_response_is_recorded_without_payload_details(tmp_path, monkeypatch) -> None:
    registry = PluginRegistry(storage_root=tmp_path / "plugins")
    host = PluginHost(registry)
    host._reset_invocation_diagnostic("health")
    host._set_invocation_phase("RESPONSE_WAIT")
    host._set_protocol_stage("HEALTH_RESPONSE_READ")
    monkeypatch.setattr(host, "invoke", lambda *_args, **_kwargs: {
        "state": "healthy", "payload": "health response secret sentinel",
    })

    with pytest.raises(PluginError) as failure:
        host.health("dataforge-plugin-documents")

    assert failure.value.code == "DF904"
    assert host.invocation_phase == "HEALTH_RESPONSE_VALIDATION"
    assert host.invocation_diagnostic == {
        "child_spawn_attempted": False,
        "child_exit_code": None,
        "protocol_stage": "HEALTH_RESPONSE_VALIDATE",
        "error_category": "HEALTH_FAILED",
        "response_received": False,
        "response_valid": False,
        "operation_completed": False,
        "operation_phase": None,
        "teardown_class": None,
    }
    assert registry.info("dataforge-plugin-documents").health == "FAILED"
    assert "health response secret sentinel" not in json.dumps(host.invocation_diagnostic)


@pytest.mark.usefixtures("community_plugin_worker_on_windows")
def test_health_import_failure_keeps_sidecar_loop_alive_and_records_safe_details(tmp_path, monkeypatch) -> None:
    plugin_id = "health-failure-fixture"
    revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://example.invalid/health-failure-fixture"
    registry = _install_test_python_plugin(
        tmp_path / "plugins",
        plugin_id=plugin_id,
        revision=revision,
        repository_url=repository_url,
        module_source="raise RuntimeError('health import secret sentinel')\n",
    )
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision)
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = registry
    adapter._plugin_host = PluginHost(registry)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    frames = _serve_plugin_messages(
        adapter,
        [
            ("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "true"}),
            ("plugin.list", {}),
            ("health.ping", {}),
            ("shutdown", {}),
        ],
        monkeypatch,
    )

    assert frames[1]["diagnostics"][0]["code"] == "DF910"
    assert frames[2]["result"]["developer_mode"] is True
    plugin = next(item for item in frames[2]["result"]["plugins"] if item["id"] == plugin_id)
    assert plugin["enabled"] is False
    assert plugin["trusted_revision"] == revision
    assert frames[2]["result"]["recent_plugin_failure"] == {
        "plugin_id": plugin_id,
        "revision": revision,
        "operation": "enable.health",
        "diagnostic_code": "DF910",
        "phase": "STARTUP_HANDSHAKE",
        "child_spawn_attempted": True,
        "child_exit_code": 2,
        "protocol_stage": "READY_RESPONSE_READ",
        "error_category": "CHILD_EXITED",
        "failure_class": "CHILD_EXIT",
    }
    assert "health import secret sentinel" not in json.dumps(frames)
    assert frames[3]["result"]["state"] == "healthy"
    assert frames[4]["result"]["state"] == "stopping"
    assert registry.info(plugin_id).enabled is False
    assert registry.info(plugin_id).health == "FAILED"
    assert registry.info(plugin_id).trusted_revision == revision
    assert registry.developer_mode is True


@pytest.mark.usefixtures("community_plugin_worker_on_windows")
def test_crashed_plugin_process_isolated_and_sidecar_loop_remains_usable(tmp_path, monkeypatch) -> None:
    plugin_id = "process-crash-fixture"
    revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://example.invalid/process-crash-fixture"
    registry = _install_test_python_plugin(
        tmp_path / "plugins",
        plugin_id=plugin_id,
        revision=revision,
        repository_url=repository_url,
        module_source=(
            "import os\n"
            "def run(operation, payload):\n"
            "    if operation == 'process': os._exit(17)\n"
            "    return {'state': 'unexpected'}\n"
        ),
    )
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision)
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = registry
    adapter._plugin_host = PluginHost(registry)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    frames = _serve_plugin_messages(
        adapter,
        [
            ("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "true"}),
            ("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "hello"}}),
            ("plugin.list", {}),
            ("health.ping", {}),
            ("shutdown", {}),
        ],
        monkeypatch,
    )

    assert frames[1]["result"]["plugin"]["enabled"] is True
    assert frames[2]["diagnostics"][0]["code"] == "DF910"
    plugin = next(item for item in frames[3]["result"]["plugins"] if item["id"] == plugin_id)
    assert plugin["state"] == "FAILED"
    assert frames[3]["result"]["recent_plugin_failure"] == {
        "plugin_id": plugin_id,
        "revision": revision,
        "operation": "process",
        "diagnostic_code": "DF910",
        "phase": "RESPONSE_WAIT",
        "child_spawn_attempted": True,
        "child_exit_code": 17,
        "protocol_stage": "OPERATION_RESPONSE_READ",
        "error_category": "CHILD_EXITED",
        "failure_class": "CHILD_EXIT",
    }
    assert frames[4]["result"]["state"] == "healthy"
    assert frames[5]["result"]["state"] == "stopping"


@pytest.mark.usefixtures("community_plugin_worker_on_windows")
def test_hung_plugin_returns_sanitized_df910_and_sidecar_handles_next_request(
    tmp_path, monkeypatch
) -> None:
    plugin_id = "hung-process-fixture"
    revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://example.invalid/hung-process-fixture"
    registry = _install_test_python_plugin(
        tmp_path / "plugins",
        plugin_id=plugin_id,
        revision=revision,
        repository_url=repository_url,
        module_source=(
            "import signal, time\n"
            "def run(operation, payload):\n"
            "    if operation == 'health': return {'state': 'healthy'}\n"
            "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "    time.sleep(60)\n"
        ),
    )
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision)
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = registry
    # Allow slow CI sandbox startup to reach the hung operation after the handshake.
    adapter._plugin_host = PluginHost(
        registry,
        timeout=2.0,
    )
    started = time.monotonic()

    frames = _serve_plugin_messages(
        adapter,
        [
            ("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "true"}),
            ("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "do-not-leak"}}),
            ("plugin.list", {}),
            ("health.ping", {}),
            ("shutdown", {}),
        ],
        monkeypatch,
    )

    assert frames[2]["diagnostics"][0]["code"] == "DF910"
    details = frames[2]["diagnostics"][0]["details"]
    assert details == {
        "response_received": False,
        "response_valid": False,
        "operation_completed": False,
        "operation_phase": "RESPONSE_READ",
        "protocol_stage": "OPERATION_RESPONSE_READ",
        "child_spawn_attempted": True,
        "child_exit_code": 1 if sys.platform == "win32" else -9,
        "teardown_class": "FORCED_REAP",
        "timeout_stage": "RESPONSE_READ",
        "failure_class": "TIMEOUT",
    }
    assert frames[3]["result"]["recent_plugin_failure"]["timeout_stage"] == "RESPONSE_READ"
    assert frames[3]["result"]["recent_plugin_failure"]["failure_class"] == "TIMEOUT"
    assert frames[4]["result"]["state"] == "healthy"
    assert frames[5]["result"]["state"] == "stopping"
    serialized = json.dumps(frames)
    assert "do-not-leak" not in serialized
    assert "time.sleep" not in serialized
    # Budget for enable health-check, invocation timeout, and forced-reap grace.
    assert time.monotonic() - started < 6.0


def test_hung_enable_health_returns_df910_without_enabling_and_sidecar_survives(
    tmp_path, monkeypatch
) -> None:
    plugin_id = "hung-health-fixture"
    revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://example.invalid/hung-health-fixture"
    registry = _install_test_python_plugin(
        tmp_path / "plugins",
        plugin_id=plugin_id,
        revision=revision,
        repository_url=repository_url,
        module_source=(
            "import time\n"
            "def run(operation, payload):\n"
            "    if operation == 'health': time.sleep(60)\n"
            "    return {'text': 'unexpected'}\n"
        ),
    )
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision)
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = registry
    # Allow slow CI child startup to reach the hung health-check after the handshake.
    adapter._plugin_host = PluginHost(
        registry,
        timeout=2.0,
    )
    child = tmp_path / "health-hang-child.py"
    child.write_text(
        "import json, signal, sys, time\n"
        "def read_frame():\n"
        " p=sys.stdin.buffer.read(4)\n"
        " return json.loads(sys.stdin.buffer.read(int.from_bytes(p,'big')))\n"
        "def write_frame(v):\n"
        " b=json.dumps(v,separators=(',',':')).encode()\n"
        " sys.stdout.buffer.write(len(b).to_bytes(4,'big')+b); sys.stdout.buffer.flush()\n"
        "read_frame(); write_frame({'protocol':'dataforge.plugin.v1','type':'ready','api_version':1})\n"
        "r=read_frame()\n"
        "if r['operation']=='health':\n"
        " signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        " while True: time.sleep(1)\n"
        "write_frame({'protocol':'dataforge.plugin.v1','type':'response','id':r['id'],'ok':True,'result':{'state':'healthy'}})\n",
        encoding="utf-8",
    )

    def spawn_health_child(_manifest, _info, _runtime, _environment):
        process = subprocess.Popen(
            [sys.executable, str(child)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True,
        )
        process._dataforge_new_session = True
        return process

    monkeypatch.setattr(adapter._plugin_host, "_spawn_python", spawn_health_child)
    started = time.monotonic()

    frames = _serve_plugin_messages(
        adapter,
        [
            ("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "true"}),
            ("plugin.list", {}),
            ("health.ping", {}),
            ("shutdown", {}),
        ],
        monkeypatch,
    )

    assert frames[1].get("diagnostics"), frames
    assert frames[1]["diagnostics"][0]["code"] == "DF910"
    details = frames[1]["diagnostics"][0]["details"]
    assert details["failure_class"] == "TIMEOUT"
    assert details["timeout_stage"] == "RESPONSE_READ"
    assert details["child_spawn_attempted"] is True
    plugin = next(item for item in frames[2]["result"]["plugins"] if item["id"] == plugin_id)
    assert plugin["enabled"] is False
    assert frames[3]["result"]["state"] == "healthy"
    assert frames[4]["result"]["state"] == "stopping"
    # Budget for the health-check timeout, forced-reap grace, and CI scheduling.
    assert time.monotonic() - started < 6.0


@pytest.mark.usefixtures("community_plugin_worker_on_windows")
def test_process_failure_after_health_preflight_keeps_process_diagnostic_stage(tmp_path) -> None:
    plugin_id = "process-error-fixture"
    revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://example.invalid/process-error-fixture"
    registry = _install_test_python_plugin(
        tmp_path / "plugins",
        plugin_id=plugin_id,
        revision=revision,
        repository_url=repository_url,
        module_source=(
            "def run(operation, payload):\n"
            "    if operation == 'health': return {'state': 'healthy'}\n"
            "    raise ValueError('process failure sentinel')\n"
        ),
    )
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision)
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = registry
    adapter._plugin_host = PluginHost(registry)
    adapter.dispatch(
        _request("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "true"})
    )

    with pytest.raises(ProtocolFault) as failure:
        adapter.dispatch(
            _request(
                "plugin.invoke",
                {"plugin_id": plugin_id, "payload": {"text": "hello"}},
            )
        )

    assert failure.value.code == "DF910"
    record = adapter._last_plugin_invocation_failure
    assert record is not None
    assert record["operation"] == "process"
    assert record["protocol_stage"] == "OPERATION_RESPONSE_VALIDATE"
    assert record["error_category"] == "OTHER_INTERNAL"
    assert "process failure sentinel" not in json.dumps(record)


def test_capability_install_requires_explicit_network_consent(tmp_path) -> None:
    adapter = DesktopAdapter(start_workers=False)

    with pytest.raises(ProtocolFault) as error:
        adapter.dispatch(
            _request(
                "plugin.capability.install",
                {
                    "capability": "documents",
                    "network_consent": "false",
                    "confirmation": "INSTALL_FIRST_PARTY_CAPABILITY",
                },
            )
        )

    assert error.value.code == "DF902"


def test_capability_install_status_preserves_safe_summary_and_sanitized_technical_detail(
    tmp_path, monkeypatch
) -> None:
    adapter = DesktopAdapter(start_workers=False)
    adapter._plugin_registry = PluginRegistry(storage_root=tmp_path / "plugins")
    expected_detail = "stage=DOWNLOADING; operation=download; exit_code=1\nERROR: no compatible wheel"

    def fail_install(self, capability: str, *, progress=None):
        raise PluginError("operation_failed", detail=expected_detail)

    class ImmediateThread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(installer_module.PluginInstaller, "install_capability", fail_install)
    monkeypatch.setattr(adapter_module.threading, "Thread", ImmediateThread)

    started = adapter.dispatch(
        _request(
            "plugin.capability.install",
            {
                "capability": "documents",
                "network_consent": "true",
                "confirmation": "INSTALL_FIRST_PARTY_CAPABILITY",
            },
        )
    )
    status = adapter.dispatch(
        _request("plugin.install.status", {"install_id": started["install_id"]})
    )

    assert status["state"] == "FAILED"
    assert status["error_code"] == "DF910"
    assert status["technical_detail"] == expected_detail


@pytest.mark.parametrize(
    "failure_mode", ["subprocess", "pip_check", "import", "inventory"]
)
def test_capability_failure_detail_reaches_sidecar_and_cleanup_is_complete(
    tmp_path, monkeypatch, failure_mode: str
) -> None:
    from io import BytesIO
    from types import SimpleNamespace
    from uuid import UUID

    from dataforge_workbench.desktop import __main__ as sidecar_main
    from dataforge_workbench.desktop.capabilities import CapabilityRegistry
    from dataforge_workbench.desktop.protocol import (
        PROTOCOL_VERSION,
        encode_frame,
        read_frame,
    )
    from dataforge_workbench.plugins.host import PluginHost

    class ImmediateThread:
        def __init__(self, *, target, **_kwargs) -> None:
            self.target = target

        def start(self) -> None:
            self.target()

    adapter = DesktopAdapter(start_workers=False)
    registry = PluginRegistry(storage_root=tmp_path / "plugins")
    adapter._plugin_registry = registry
    adapter._plugin_host = PluginHost(registry)
    capability = "documents" if failure_mode == "inventory" else "asr"
    monkeypatch.setattr(sidecar_main, "DesktopAdapter", lambda: adapter)
    monkeypatch.setattr(adapter_module, "threading", SimpleNamespace(Thread=ImmediateThread))
    install_id = UUID("a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
    monkeypatch.setattr(adapter_module, "uuid4", lambda: install_id)

    credential = "credential-sentinel-should-not-escape"
    verification_detail = {
        "pip_check": "verification_category=pip_check; exit_code=1\n",
        "import": (
            "verification_category=import; module=faster_whisper; "
            "error_type=ModuleNotFoundError; missing_module=ctranslate2._ext\n"
        ),
    }.get(failure_mode, "")
    if failure_mode == "inventory":
        def fail_inventory(_site_packages: Path, **_kwargs) -> bytes:
            raise PluginError(
                "operation_failed",
                detail=(
                    "verification_category=installed_package_inventory; "
                    "metadata_operation=read_metadata; distribution=docling-2.129.0; "
                    "validation_failure=metadata_file_too_large; limit_bytes=1048576; "
                    "error_type=PermissionError; error_text=Permission denied"
                ),
            )

        monkeypatch.setattr(installer_module, "_installed_package_lock", fail_inventory)

    process_count = 0

    class FailedProcess:
        def __init__(self, *_args, **_kwargs) -> None:
            nonlocal process_count
            process_count += 1
            self.returncode = (
                0
                if process_count == 1 or failure_mode == "inventory"
                else 23 if failure_mode == "subprocess" else 1
            )
            self.stdin = BytesIO()
            self.stdout = BytesIO(
                b"download complete\n"
                if process_count == 1
                else b"pip install progress line\n" * 600
                + b"package-stdout-sentinel\n"
            )
            self.stderr = BytesIO(b"" if process_count == 1 else (
                f"token={'x' * 9000}{credential}\n"
                "package-stderr-sentinel\n"
                f"Authorization: Bearer {credential}\n"
                f"Cookie: session={credential}\n"
                f"cookie={credential}\n"
                f"token={credential}\n"
                f"api_key={credential}\n"
            ).encode() + verification_detail.encode())

        def wait(self, timeout=None) -> int:
            return self.returncode

    monkeypatch.setattr(installer_module.subprocess, "Popen", FailedProcess)

    def frame(message: dict[str, object]) -> bytes:
        return encode_frame(json.dumps(message).encode("utf-8"))

    def request(request_id: str, method: str, payload: dict[str, str]) -> bytes:
        return frame(
            {
                "protocol": PROTOCOL_VERSION,
                "type": "request",
                "id": request_id,
                "method": method,
                "payload": payload,
            }
        )

    import threading

    phase1 = (
        frame({"protocol": PROTOCOL_VERSION, "type": "hello"})
        + request(
            "00000000-0000-4000-8000-000000000001",
            "plugin.capability.install",
            {
                "capability": capability,
                "network_consent": "true",
                "confirmation": "INSTALL_FIRST_PARTY_CAPABILITY",
            },
        )
    )
    phase2 = (
        request(
            "00000000-0000-4000-8000-000000000002",
            "plugin.install.status",
            {"install_id": str(install_id)},
        )
        + request(
            "00000000-0000-4000-8000-000000000003",
            "plugin.list",
            {},
        )
        + request(
            "00000000-0000-4000-8000-000000000004",
            "health.ping",
            {},
        )
        + request(
            "00000000-0000-4000-8000-000000000005",
            "shutdown",
            {},
        )
    )
    install_done = threading.Event()

    class _StagedInput:
        def __init__(self) -> None:
            self._bufs = [BytesIO(phase1), BytesIO(phase2)]
            self._index = 0

        def read(self, size: int = -1) -> bytes:
            data = self._bufs[self._index].read(size)
            if not data and self._index == 0:
                assert install_done.wait(timeout=5)
                self._index = 1
                data = self._bufs[self._index].read(size)
            return data

    class _SignalingOutput(BytesIO):
        def write(self, data: bytes) -> int:
            written = super().write(data)
            if b"00000000-0000-4000-8000-000000000001" in bytes(data):
                install_done.set()
            return written

    input_stream = _StagedInput()
    output_stream = _SignalingOutput()

    assert sidecar_main.serve(input_stream, output_stream) == 0
    output_stream.seek(0)
    messages = []
    while payload := read_frame(output_stream):
        messages.append(json.loads(payload))
    by_id = {msg["id"]: msg for msg in messages if "id" in msg}

    status = by_id["00000000-0000-4000-8000-000000000002"]["result"]
    detail = status["technical_detail"]
    assert status["state"] == "FAILED"
    assert status["error_code"] == "DF910"
    assert f"capability={capability}" in detail
    if failure_mode == "inventory":
        assert "stage=VERIFYING" in detail
        assert "operation=read_installed_package_inventory" in detail
        assert "verification_category=installed_package_inventory" in detail
        assert "validation_failure=metadata_file_too_large" in detail
        assert "limit_bytes=1048576" in detail
        assert "error_type=PermissionError" in detail
    else:
        assert "stage=INSTALLING" in detail
        assert "operation=install" in detail
        assert "failure_category=subprocess" in detail
        assert f"exit_code={23 if failure_mode == 'subprocess' else 1}" in detail
        assert "package-stdout-sentinel" in detail
        assert "package-stderr-sentinel" in detail
        if failure_mode == "pip_check":
            assert "verification_category=pip_check; exit_code=1" in detail
        elif failure_mode == "import":
            assert "verification_category=import" in detail
            assert "module=faster_whisper" in detail
            assert "error_type=ModuleNotFoundError" in detail
            assert "missing_module=ctranslate2._ext" in detail
    assert "cleanup=complete" in detail
    if failure_mode == "subprocess":
        assert "<redacted>" in detail
    assert credential not in detail
    assert len(detail) <= 4096
    assert by_id["00000000-0000-4000-8000-000000000003"]["result"]["recent_capability_failure"] == {
        "capability": capability,
        "error_code": "DF910",
        "technical_detail": detail,
    }
    assert by_id["00000000-0000-4000-8000-000000000004"]["result"]["state"] == "healthy"

    staging_root = registry.storage_root / "capability-environments" / ".staging"
    assert list(staging_root.iterdir()) == []
    capabilities = CapabilityRegistry(registry.storage_root)
    assert capabilities.site_packages(capability) is None
    state = next(item["state"] for item in capabilities.snapshot() if item["id"] == capability)
    assert state == ("NOT_INSTALLED" if capability == "documents" else "RUNTIME_REQUIRED")


@pytest.mark.parametrize("module_name", ["faster_whisper", "ctranslate2", "av"])
@pytest.mark.parametrize("missing_name", ["safe.submodule", "token=secret"])
def test_package_worker_labels_import_verification_failure(
    tmp_path, monkeypatch, capsys, module_name: str, missing_name: str
) -> None:
    import sys
    from io import BytesIO
    from types import ModuleType

    from dataforge_workbench.plugins import package_worker

    environment = tmp_path / "environment"
    target = environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    target.mkdir(parents=True)
    wheelhouse = environment / ".wheelhouse"
    wheelhouse.mkdir()
    (wheelhouse / "asr.whl").write_bytes(b"wheel")
    pip_modules = {
        "pip": ModuleType("pip"),
        "pip._internal": ModuleType("pip._internal"),
        "pip._internal.cli": ModuleType("pip._internal.cli"),
        "pip._internal.cli.main": ModuleType("pip._internal.cli.main"),
    }
    pip_modules["pip._internal.cli.main"].main = lambda _arguments: 0
    for name, module in pip_modules.items():
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)

    def import_module(module: str):
        if module == module_name:
            raise ModuleNotFoundError("private import detail", name=missing_name)
        return ModuleType(module)

    monkeypatch.setattr(package_worker.importlib, "import_module", import_module)
    request = {
        "operation": "install",
        "environment": str(environment),
        "target": str(target),
        "requirements": ["faster-whisper==1.2.1", "ctranslate2==4.8.2", "av==18.1.0"],
        "capability": "asr",
    }

    assert package_worker.run(BytesIO(json.dumps(request).encode() + b"\n")) == 1
    diagnostic = capsys.readouterr().err
    assert "verification_category=import" in diagnostic
    assert f"module={module_name}" in diagnostic
    assert "error_type=ModuleNotFoundError" in diagnostic
    assert "private import detail" not in diagnostic
    assert "token=secret" not in diagnostic
    if missing_name == "safe.submodule":
        assert "missing_module=safe.submodule" in diagnostic
    else:
        assert "missing_module=" not in diagnostic


def test_capability_verification_failure_has_phase_and_cleanup_evidence(
    tmp_path, monkeypatch
) -> None:
    from dataforge_workbench.desktop.capabilities import CapabilityRegistry
    from dataforge_workbench.plugins.installer import PluginInstaller

    registry = PluginRegistry(storage_root=tmp_path / "plugins")
    installer = PluginInstaller(registry)
    monkeypatch.setattr(installer_module, "_run_pip", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        installer_module,
        "_installed_package_lock",
        lambda _site, **_kwargs: b"test-lock\n",
    )

    with pytest.raises(PluginError) as failure:
        installer.install_capability("documents")

    detail = failure.value.detail
    assert failure.value.code == "DF910"
    assert "capability=documents" in detail
    assert "stage=VERIFYING" in detail
    assert "operation=verify_capability_lock" in detail
    assert "verification_category=capability_lock" in detail
    assert "cleanup=complete" in detail
    staging = registry.storage_root / "capability-environments" / ".staging"
    assert list(staging.iterdir()) == []
    assert CapabilityRegistry(registry.storage_root).site_packages("documents") is None


@pytest.mark.usefixtures("community_plugin_worker_on_windows")
def test_clean_remote_url_error_does_not_poison_network_plugin_health(tmp_path) -> None:
    plugin_id = "network-url-resilience-fixture"
    revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://example.invalid/network-url-resilience-fixture"
    storage_root = tmp_path / "plugins"
    installed_root = storage_root / "installed"
    installed = installed_root / plugin_id
    installed.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(Path(__file__).parent.parent / "plugins" / "fixtures" / "sample", installed)
    manifest_path = installed / "dataforge-plugin.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8")
        .replace('id = "sample-test-plugin"', f'id = "{plugin_id}"')
        .replace('entrypoint = "builtin.sample"', 'entrypoint = "fixture_plugin:run"')
        .replace('source = "local"', 'source = "community"')
        .replace(
            'capabilities = ["transform"]',
            'capabilities = ["source.url.inspect", "source.url.web"]',
        )
        .replace(
            'permissions = ["plugin_storage"]',
            'permissions = ["network", "plugin_storage"]',
        )
        + '\n[plugin.runtime]\ntype = "python"\n',
        encoding="utf-8",
    )
    (installed / "fixture_plugin.py").write_text(
        "def run(operation, payload):\n"
        "    if operation == 'health':\n"
        "        return {'state': 'healthy'}\n"
        "    if operation == 'inspect_source':\n"
        "        url = str(payload.get('url', ''))\n"
        "        if 'forbidden.example' in url:\n"
        "            raise RuntimeError('HTTP 403')\n"
        "        return {'url': url, 'status': 'ok'}\n"
        "    raise ValueError('unsupported operation')\n",
        encoding="utf-8",
    )
    registry = PluginRegistry(storage_root=storage_root, manifest_roots=[installed_root])
    _register_plugin_revision(registry, plugin_id, revision, repository_url, installed)
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision)
    registry.set_health(plugin_id, "READY")
    registry.set_enabled(plugin_id, True)
    host = PluginHost(registry)

    with pytest.raises(PluginError) as exc:
        host.invoke(
            plugin_id,
            "inspect_source",
            {"url": "https://forbidden.example/", "url_class": "WEB_PAGE"},
        )
    assert exc.value.kind == "operation_failed"
    assert registry.info(plugin_id).health != "FAILED"

    ok_result = host.invoke(
        plugin_id,
        "inspect_source",
        {"url": "https://ok.example/", "url_class": "WEB_PAGE"},
    )
    assert ok_result == {"url": "https://ok.example/", "status": "ok"}
