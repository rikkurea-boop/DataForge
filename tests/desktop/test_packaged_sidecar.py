from __future__ import annotations

import hashlib
import json
import os
import subprocess
import zipfile
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest

from dataforge_workbench.desktop.protocol import PROTOCOL_VERSION, encode_frame, read_frame

SIDECAR = os.environ.get("DATAFORGE_DESKTOP_SIDECAR")
PLUGIN_FIXTURE_ZIP = os.environ.get("DATAFORGE_PLUGIN_FIXTURE_ZIP")


@pytest.mark.skipif(not SIDECAR, reason="packaged sidecar smoke requires a built arm64 bundle")
def test_packaged_sidecar_handshake_health_workspace_and_shutdown() -> None:
    assert SIDECAR is not None
    executable = Path(SIDECAR)
    assert executable.is_file()
    assert os.access(executable, os.X_OK)
    ids = [
        "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "c6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
    ]
    messages = [
        {"protocol": PROTOCOL_VERSION, "type": "hello"},
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": ids[0],
            "method": "health.ping",
            "payload": {},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": ids[1],
            "method": "workspace.check",
            "payload": {"workspace": None},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": ids[2],
            "method": "shutdown",
            "payload": {},
        },
    ]
    input_bytes = b"".join(
        encode_frame(json.dumps(message, separators=(",", ":")).encode())
        for message in messages
    )
    process = subprocess.Popen(
        [str(executable)],
        env={"PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = process.communicate(input_bytes, timeout=10)
    assert process.returncode == 0
    assert stderr == b""

    output = BytesIO(stdout)
    frames = []
    while (frame := read_frame(output)) is not None:
        frames.append(json.loads(frame))
    assert [frame["type"] for frame in frames] == ["ready", "response", "response", "response"]
    assert [frame["id"] for frame in frames[1:]] == ids
    assert frames[2]["result"] == {"state": "not_selected"}
    assert frames[3]["result"] == {"state": "stopping"}


@pytest.mark.skipif(not SIDECAR, reason="packaged sidecar smoke requires a fresh arm64 build")
def test_packaged_sidecar_application_diagnostic_keeps_process_alive(tmp_path) -> None:
    assert SIDECAR is not None
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ids = [
        "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "c6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "d6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
    ]
    messages = [
        {"protocol": PROTOCOL_VERSION, "type": "hello"},
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": ids[0],
            "method": "workspace.init",
            "payload": {"workspace": str(workspace)},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": ids[1],
            "method": "source.url.inspect",
            "payload": {"workspace": str(workspace), "url": "file:///tmp/not-http.txt"},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": ids[2],
            "method": "health.ping",
            "payload": {},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": ids[3],
            "method": "shutdown",
            "payload": {},
        },
    ]
    input_bytes = b"".join(
        encode_frame(json.dumps(message, separators=(",", ":")).encode())
        for message in messages
    )
    process = subprocess.Popen(
        [SIDECAR],
        env={"PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = process.communicate(input_bytes, timeout=15)
    assert process.returncode == 0
    assert stderr == b""

    output = BytesIO(stdout)
    frames = []
    while (frame := read_frame(output)) is not None:
        frames.append(json.loads(frame))
    assert [frame["type"] for frame in frames] == ["ready", *("response" for _ in ids)]
    assert frames[2]["diagnostics"] == [
        {"code": "DF911", "severity": "ERROR", "summary": "PLUGIN_URL_UNSUPPORTED"}
    ]
    assert frames[3]["result"] == {"state": "healthy", "dataforge_version": "0.7.0"}
    assert frames[4]["result"] == {"state": "stopping"}


@pytest.mark.skipif(not SIDECAR, reason="packaged sidecar smoke requires a fresh arm64 build")
def test_packaged_sidecar_reports_malformed_request_and_remains_usable() -> None:
    assert SIDECAR is not None
    input_bytes = encode_frame(
        json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode()
    ) + encode_frame(b'{"protocol":"dataforge.desktop.v1","type":"request"}') + encode_frame(
        json.dumps({
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "health.ping",
            "payload": {},
        }).encode()
    ) + encode_frame(
        json.dumps({
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "c6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "shutdown",
            "payload": {},
        }).encode()
    )
    process = subprocess.Popen(
        [SIDECAR],
        env={"PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = process.communicate(input_bytes, timeout=10)
    assert process.returncode == 0
    assert stderr == b""
    output = BytesIO(stdout)
    ready = json.loads(read_frame(output))
    rejected = json.loads(read_frame(output))
    healthy = json.loads(read_frame(output))
    stopped = json.loads(read_frame(output))
    assert ready["type"] == "ready"
    assert rejected["diagnostics"] == [
        {"code": "DF618", "severity": "ERROR", "summary": "DESKTOP_REQUEST_INVALID"}
    ]
    assert healthy["id"] == "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    assert healthy["result"]["state"] == "healthy"
    assert stopped["id"] == "c6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    assert stopped["result"]["state"] == "stopping"
    assert read_frame(output) is None


@pytest.mark.skipif(not SIDECAR, reason="packaged sidecar smoke requires a fresh arm64 bundle")
def test_packaged_sidecar_invokes_trusted_plugin_and_blocks_disabled_execution(tmp_path) -> None:
    from dataforge_workbench.plugins.registry import PluginRegistry, _tree_sha256

    assert SIDECAR is not None
    home = tmp_path / "home"
    storage = home / "Library" / "Application Support" / "DataForge" / "plugins"
    plugin_id = "dataforge-e4-fixture"
    revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://github.com/rikkurea-boop/dataforge-plugin-fixture-e4"
    installed_root = storage / "installed"
    installed = installed_root / plugin_id
    environment = storage / "environments" / plugin_id / revision
    plugin_tmp = storage / "tmp" / plugin_id
    plugin_tmp.mkdir(parents=True, exist_ok=True)
    marker = plugin_tmp / "plugin-invocations.txt"
    installed.mkdir(parents=True)
    site_packages = environment / "lib" / "python3.12" / "site-packages"
    site_packages.mkdir(parents=True)
    manifest = '''[plugin]
id = "dataforge-e4-fixture"
name = "DataForge E4 Fixture"
version = "1.0.0"
plugin_api = 1
description = "Bounded packaged sidecar test fixture."
author = "DataForge"
license = "UNLICENSED"
entrypoint = "fixture_plugin:handle"
capabilities = ["transform"]
permissions = []
platforms = ["macos-arm64"]
dataforge_compatibility = ">=0.1.0,<1.0.0"
source = "community"
# Revision A is intentionally retained as descriptive manifest metadata; trust uses the Git SHA above.
revision = "revision-a"
dependencies = []
health_check = "health"

[plugin.runtime]
type = "python"
'''
    manifest_path = installed / "dataforge-plugin.toml"
    manifest_path.write_text(manifest, encoding="utf-8")
    (installed / "fixture_plugin.py").write_text(
        "from pathlib import Path\n"
        f"with Path({str(marker)!r}).open('a', encoding='utf-8') as stream: "
        "stream.write('loaded\\n')\n"
        "def handle(operation, payload):\n"
        "    if operation != 'process': raise ValueError('unsupported operation')\n"
        "    return {'text': payload['text'].upper() + '!'}\n",
        encoding="utf-8",
    )
    lock_path = environment / "dataforge-plugin.lock"
    lock_path.write_bytes(b"")
    registry = PluginRegistry(storage_root=storage, manifest_roots=[installed_root])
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
    registry.set_developer_mode(True)
    registry.trust_revision(plugin_id, repository_url, revision)

    request_ids = [str(uuid4()) for _ in range(6)]
    messages = [
        {"protocol": PROTOCOL_VERSION, "type": "hello"},
        {
            "protocol": PROTOCOL_VERSION, "type": "request", "id": request_ids[0],
            "method": "plugin.set_enabled", "payload": {"plugin_id": plugin_id, "enabled": "true"},
        },
        {
            "protocol": PROTOCOL_VERSION, "type": "request", "id": request_ids[1],
            "method": "plugin.invoke", "payload": {"plugin_id": plugin_id, "payload": {"text": "hello"}},
        },
        {
            "protocol": PROTOCOL_VERSION, "type": "request", "id": request_ids[2],
            "method": "plugin.set_enabled", "payload": {"plugin_id": plugin_id, "enabled": "false"},
        },
        {
            "protocol": PROTOCOL_VERSION, "type": "request", "id": request_ids[3],
            "method": "plugin.invoke", "payload": {"plugin_id": plugin_id, "payload": {"text": "hello"}},
        },
        {
            "protocol": PROTOCOL_VERSION, "type": "request", "id": request_ids[4],
            "method": "health.ping", "payload": {},
        },
        {"protocol": PROTOCOL_VERSION, "type": "request", "id": request_ids[5], "method": "shutdown", "payload": {}},
    ]
    input_bytes = b"".join(
        encode_frame(json.dumps(message, separators=(",", ":")).encode())
        for message in messages
    )
    process = subprocess.Popen(
        [SIDECAR],
        env={
            "HOME": str(home),
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONUTF8": "1",
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = process.communicate(input_bytes, timeout=30)
    assert process.returncode == 0
    assert stderr == b""
    output = BytesIO(stdout)
    frames = [json.loads(frame) for frame in iter(lambda: read_frame(output), None)]
    assert [frame["type"] for frame in frames] == ["ready", *("response" for _ in request_ids)]
    assert frames[1]["result"]["plugin"]["enabled"] is True
    assert frames[1]["result"]["plugin"]["revision"] == revision
    assert frames[1]["result"]["plugin"]["trusted_revision"] == revision
    assert frames[2]["result"] == {"text": "HELLO!"}
    assert frames[3]["result"]["plugin"]["enabled"] is False
    assert frames[4]["diagnostics"][0]["code"] == "DF903"
    assert frames[5]["result"]["state"] == "healthy"
    assert frames[6]["result"]["state"] == "stopping"
    assert marker.read_text(encoding="utf-8") == "loaded\nloaded\nloaded\n"


@pytest.mark.skipif(
    not SIDECAR or not PLUGIN_FIXTURE_ZIP,
    reason="exact Revision B packaged smoke requires a built arm64 sidecar and fixture ZIP",
)
def test_packaged_sidecar_runs_exact_revision_b_in_gui_like_environment_through_trust_boundary(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataforge_workbench.plugins.installer import PluginInstaller
    from dataforge_workbench.plugins.registry import PluginRegistry

    assert SIDECAR is not None
    assert PLUGIN_FIXTURE_ZIP is not None
    revision = "26034880e4d2359e0c2406ef40754f4ca28e82c4"
    repository_url = "https://github.com/rikkurea-boop/dataforge-plugin-fixture-e4"
    archive_path = Path(PLUGIN_FIXTURE_ZIP)
    archive_bytes = archive_path.read_bytes()
    assert hashlib.sha256(archive_bytes).hexdigest() == (
        "cf9c4710c50874ba593c02c37a91a68ef173002ca651ce7d0d5449d3dd8787b4"
    )

    archive_root = f"dataforge-plugin-fixture-e4-{revision}"
    archive_names = {
        f"{archive_root}/dataforge-plugin.toml",
        f"{archive_root}/fixture_plugin.py",
    }
    source_tree = tmp_path / "revision-b-source"
    source_tree.mkdir()
    with zipfile.ZipFile(archive_path) as archive:
        assert sorted(archive.namelist()) == sorted(archive_names)
        fixture_files = {
            Path(name).name: archive.read(name)
            for name in sorted(archive_names)
        }
    for name, content in fixture_files.items():
        (source_tree / name).write_bytes(content)

    home = tmp_path / "home"
    storage = home / "Library" / "Application Support" / "DataForge" / "plugins"
    plugin_id = "dataforge-e4-fixture"
    registry = PluginRegistry(storage_root=storage)
    installer = PluginInstaller(registry)
    inspection = installer._read_inspection(repository_url, revision, source_tree)

    def extract_verified_revision(
        git: str,
        requested_url: str,
        requested_revision: str,
        repository: Path,
        destination: Path,
        *,
        progress=None,
    ) -> Path:
        assert git
        assert requested_url == repository_url
        assert requested_revision == revision
        assert not repository.exists()
        destination.mkdir(parents=True)
        for name, content in fixture_files.items():
            (destination / name).write_bytes(content)
        return destination

    # Keep repository acquisition offline while exercising the production install path.
    monkeypatch.setattr(installer, "_extract_revision", extract_verified_revision)
    installer.install(
        repository_url=repository_url,
        revision=revision,
        manifest_sha256=inspection.manifest_sha256,
        tree_sha256=inspection.tree_sha256,
    )
    installed = storage / "installed" / plugin_id
    environment = storage / "environments" / plugin_id / revision
    lock_path = environment / "dataforge-plugin.lock"
    assert installed.is_dir()
    assert environment.is_dir()
    assert lock_path.is_file()
    assert hashlib.sha256(lock_path.read_bytes()).hexdigest() == registry.info(
        plugin_id
    ).dependency_lock_sha256
    assert registry.info(plugin_id).manifest.revision == "revision-a"
    assert registry.info(plugin_id).installed_revision == revision

    request_ids = [str(uuid4()) for _ in range(16)]
    operations = [
        ("plugin.list", {}),
        (
            "plugin.developer_mode.set",
            {"enabled": "true", "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE"},
        ),
        ("plugin.list", {}),
        ("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "hello"}}),
        (
            "plugin.trust_revision",
            {
                "plugin_id": plugin_id,
                "repository_url": repository_url,
                "revision": revision,
                "confirmation": "TRUST_EXACT_PLUGIN_REVISION",
            },
        ),
        ("plugin.list", {}),
        ("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "true"}),
        ("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "hello"}}),
        ("plugin.set_enabled", {"plugin_id": plugin_id, "enabled": "false"}),
        ("plugin.invoke", {"plugin_id": plugin_id, "payload": {"text": "hello"}}),
        ("health.ping", {}),
        (
            "plugin.developer_mode.set",
            {"enabled": "false", "confirmation": "OWNER_CONFIRMED_DEVELOPER_MODE"},
        ),
        (
            "plugin.remove",
            {"plugin_id": plugin_id, "confirmation": "REMOVE_PLUGIN_RUNTIME_ONLY"},
        ),
        ("plugin.list", {}),
        ("health.ping", {}),
        ("shutdown", {}),
    ]
    messages = [{"protocol": PROTOCOL_VERSION, "type": "hello"}]
    messages.extend(
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": request_id,
            "method": method,
            "payload": payload,
        }
        for request_id, (method, payload) in zip(request_ids, operations, strict=True)
    )
    gui_cwd = tmp_path / "unrelated-gui-cwd"
    gui_cwd.mkdir()
    gui_environment = {
        "HOME": str(home),
        "PATH": "/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
    }
    assert "VIRTUAL_ENV" not in gui_environment
    assert "PYTHONPATH" not in gui_environment
    process = subprocess.Popen(
        [SIDECAR],
        cwd=gui_cwd,
        env=gui_environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    input_bytes = b"".join(
        encode_frame(json.dumps(message, separators=(",", ":")).encode())
        for message in messages
    )
    stdout, stderr = process.communicate(input_bytes, timeout=45)
    assert process.returncode == 0
    assert stderr == b""
    output = BytesIO(stdout)
    frames = [json.loads(frame) for frame in iter(lambda: read_frame(output), None)]
    responses = frames[1:]
    assert len(responses) == len(operations)
    assert [frame["id"] for frame in responses] == request_ids
    assert responses[0]["result"]["developer_mode"] is False
    untrusted = next(item for item in responses[0]["result"]["plugins"] if item["id"] == plugin_id)
    assert untrusted["state"] == "BLOCKED_BY_TRUST"
    assert responses[1]["result"] == {"developer_mode": True}
    developer_mode_only = next(
        item for item in responses[2]["result"]["plugins"] if item["id"] == plugin_id
    )
    assert developer_mode_only["state"] == "BLOCKED_BY_TRUST"
    assert developer_mode_only["health"] == "UNKNOWN"
    assert responses[3]["diagnostics"][0]["code"] == "DF903"
    assert responses[4]["result"]["plugin"]["trusted_revision"] == revision
    assert responses[4]["result"]["plugin"]["health"] == "READY"
    assert responses[6]["result"]["plugin"]["enabled"] is True
    assert responses[7]["result"] == {"text": "HELLO!"}
    assert responses[8]["result"]["plugin"]["enabled"] is False
    assert responses[9]["diagnostics"][0]["code"] == "DF903"
    assert responses[10]["result"]["state"] == "healthy"
    assert responses[11]["result"] == {"developer_mode": False}
    assert all(item["id"] != plugin_id for item in responses[13]["result"]["plugins"])
    assert responses[14]["result"]["state"] == "healthy"
    assert responses[15]["result"]["state"] == "stopping"
    assert not installed.exists()
    assert not environment.exists()


@pytest.mark.skipif(not SIDECAR, reason="packaged sidecar smoke requires a fresh arm64 build")
def test_fresh_packaged_sidecar_runs_d3_to_d5_workspace_operations(tmp_path) -> None:
    assert SIDECAR is not None
    executable = Path(SIDECAR)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = tmp_path / "sample.txt"
    source.write_text("A packaged sidecar smoke fixture.\n", encoding="utf-8")
    messages = [
        {"protocol": PROTOCOL_VERSION, "type": "hello"},
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "workspace.init",
            "payload": {"workspace": str(workspace)},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "source.ingest_file",
            "payload": {"workspace": str(workspace), "source": str(source)},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "c6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "profile.list",
            "payload": {"suffix": ".txt"},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "d6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "dataset.list",
            "payload": {"workspace": str(workspace), "limit": "20", "cursor": ""},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "e6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "dataset.search_names",
            "payload": {"workspace": str(workspace), "query": "missing", "limit": "20", "cursor": ""},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "f6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "diagnostics.status",
            "payload": {"workspace": str(workspace)},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": "06e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": "shutdown",
            "payload": {},
        },
    ]
    input_bytes = b"".join(
        encode_frame(json.dumps(message, separators=(",", ":")).encode())
        for message in messages
    )
    process = subprocess.Popen(
        [str(executable)],
        env={"PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = process.communicate(input_bytes, timeout=30)
    assert process.returncode == 0
    assert stderr == b""

    output = BytesIO(stdout)
    frames = []
    while (frame := read_frame(output)) is not None:
        frames.append(json.loads(frame))
    assert [frame["type"] for frame in frames] == ["ready", *("response" for _ in range(7))]
    responses = frames[1:]
    assert all(response["ok"] for response in responses)
    assert responses[0]["result"]["created"] is True
    assert responses[1]["result"]["materialization_id"]
    assert responses[2]["result"]["profiles"] == [
        {"id": "text", "available": True, "reason": None}
    ]
    assert "datasets" in responses[3]["result"]
    assert responses[4]["result"] == {"datasets": [], "next_cursor": "", "end": True, "limit": 20}
    assert isinstance(responses[5]["result"], dict)
    assert responses[6]["result"] == {"state": "stopping"}


@pytest.mark.skipif(not SIDECAR, reason="packaged sidecar smoke requires a built arm64 bundle")
def test_packaged_sidecar_handles_v030_studio_and_secrets_rpcs(tmp_path) -> None:
    assert SIDECAR is not None
    executable = Path(SIDECAR)
    home = tmp_path / "home"
    home.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    request_ids = [str(uuid4()) for _ in range(5)]
    messages = [
        {"protocol": PROTOCOL_VERSION, "type": "hello"},
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": request_ids[0],
            "method": "workspace.init",
            "payload": {"workspace": str(workspace)},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": request_ids[1],
            "method": "studio.hf.status",
            "payload": {"workspace": str(workspace), "verify": "false"},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": request_ids[2],
            "method": "studio.ssh.probe",
            "payload": {"workspace": str(workspace)},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": request_ids[3],
            "method": "secrets.status",
            "payload": {"workspace": str(workspace)},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": request_ids[4],
            "method": "shutdown",
            "payload": {},
        },
    ]
    input_bytes = b"".join(
        encode_frame(json.dumps(message, separators=(",", ":")).encode())
        for message in messages
    )
    process = subprocess.Popen(
        [str(executable)],
        env={
            "HOME": str(home),
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONUTF8": "1",
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = process.communicate(input_bytes, timeout=30)
    assert process.returncode == 0
    assert stderr == b""
    output = BytesIO(stdout)
    frames = [json.loads(frame) for frame in iter(lambda: read_frame(output), None)]
    assert [frame["type"] for frame in frames] == ["ready", *("response" for _ in request_ids)]
    responses = frames[1:]
    assert all(response["ok"] for response in responses), responses
    assert responses[0]["result"]["created"] is True
    assert responses[1]["result"]["authenticated"] is False
    assert responses[2]["result"]["backend"] == "ssh_remote"
    assert responses[2]["result"]["configured"] is False
    assert responses[3]["result"]["windows_max_blob_bytes"] == 2560
    assert len(responses[3]["result"]["slots"]) >= 3
    assert responses[4]["result"] == {"state": "stopping"}
