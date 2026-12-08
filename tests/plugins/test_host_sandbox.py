from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.plugins import host as host_module
from dataforge_workbench.plugins.host import PluginHost
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.security.sandbox import (
    SandboxedLaunch,
    build_macos_seatbelt_profile,
)


@pytest.mark.parametrize("permissions", [(), ("network",)])
def test_python_plugin_grants_only_private_temp_directory(tmp_path, monkeypatch, permissions):
    storage = tmp_path / "plugins"
    runtime = storage / "installed" / "plugin-a"
    environment = storage / "environments" / "plugin-a"
    runtime.mkdir(parents=True)
    environment.mkdir(parents=True)
    private_tmp = storage / "tmp" / "plugin-a"
    private_tmp.mkdir(parents=True, mode=0o755)
    captured = {}

    def spawn(command, **kwargs):
        captured.update(kwargs)
        return "process"

    monkeypatch.setattr(PluginHost, "_spawn_process", spawn)
    manifest = SimpleNamespace(
        plugin_id="plugin-a", entrypoint="example:handle", capabilities=("transform",), permissions=permissions,
    )
    assert PluginHost._spawn_python(manifest, None, runtime, environment) == "process"
    private_tmp = storage / "tmp" / "plugin-a"
    assert private_tmp.is_dir()
    if os.name == "posix":
        assert private_tmp.stat().st_mode & 0o777 == 0o700
    policy = captured["sandbox_policy"]
    assert policy.writable_dirs == (private_tmp,)
    expected_readable = [runtime, environment]
    if not getattr(sys, "frozen", False):
        expected_readable.append(Path(host_module.__file__).resolve().parents[2])
    assert policy.readable_dirs == tuple(expected_readable)
    assert policy.workspace_dir == storage
    assert policy.read_workspace is False
    assert policy.allow_network == ("network" in permissions)
    assert policy.mode == "enforce"
    assert captured["extra_env"] == {name: str(private_tmp) for name in ("TMPDIR", "TEMP", "TMP")}
    if sys.platform != "win32":
        profile = build_macos_seatbelt_profile(policy, executable_paths=(Path(sys.executable),))
        assert f'(subpath "{tempfile.gettempdir()}")' not in profile
        assert f'(subpath "{storage}")' not in profile
        assert f'(subpath "{private_tmp}")' in profile


def test_plugin_spawn_cleans_up_when_preexec_fails(tmp_path, monkeypatch):
    cleaned = []
    launch = SandboxedLaunch(argv=[sys.executable], cleanup=lambda: cleaned.append(True))
    monkeypatch.setattr(host_module, "prepare_sandboxed_command", lambda *a, **kw: launch)

    def fail_popen(*a, **kw):
        raise subprocess.SubprocessError("Exception occurred in preexec_fn")

    monkeypatch.setattr(host_module.subprocess, "Popen", fail_popen)
    with pytest.raises(PluginError) as exc:
        PluginHost._spawn_process([sys.executable], cwd=tmp_path, sandbox_policy=object())
    assert exc.value.kind == "process_start_failed"
    assert cleaned == [True]


def test_plugin_temp_directory_cannot_alias_system_temp(tmp_path, monkeypatch):
    storage = tmp_path / "plugins"
    runtime = storage / "installed" / "plugin-a"
    runtime.mkdir(parents=True)
    private_tmp = storage / "tmp" / "plugin-a"
    private_tmp.parent.mkdir()
    private_tmp.symlink_to(tempfile.gettempdir(), target_is_directory=True)
    monkeypatch.setattr(PluginHost, "_spawn_process", lambda *a, **kw: pytest.fail("must not spawn"))
    manifest = SimpleNamespace(plugin_id="plugin-a", entrypoint="example:handle", capabilities=())
    with pytest.raises(PluginError) as exc:
        PluginHost._spawn_python(manifest, None, runtime, storage / "environments" / "plugin-a")
    assert exc.value.kind == "process_start_failed"


def test_plugin_spawn_fails_closed_when_containment_is_unavailable(tmp_path, monkeypatch):
    def unavailable(*a, **kw):
        raise RuntimeError("sandbox unavailable")

    monkeypatch.setattr(host_module, "prepare_sandboxed_command", unavailable)
    monkeypatch.setattr(host_module.subprocess, "Popen", lambda *a, **kw: pytest.fail("must not spawn"))
    with pytest.raises(PluginError) as exc:
        PluginHost._spawn_process([sys.executable], cwd=tmp_path, sandbox_policy=object())
    assert exc.value.kind == "process_start_failed"


def test_community_plugin_refuses_windows_environment_only_isolation(tmp_path, monkeypatch):
    from dataforge_workbench.security import sandbox
    monkeypatch.setattr(sandbox.sys, "platform", "unsupported")
    monkeypatch.setenv("DATAFORGE_SANDBOX_MODE", "off")
    monkeypatch.setattr(host_module.subprocess, "Popen", lambda *a, **kw: pytest.fail("uncontained plugin must never launch"))
    runtime = tmp_path / "installed" / "fixture"
    environment = tmp_path / "environments" / "fixture"
    runtime.mkdir(parents=True)
    environment.mkdir(parents=True)
    manifest = SimpleNamespace(plugin_id="fixture", entrypoint="example:handle", capabilities=(), permissions=("network",))
    with pytest.raises(PluginError) as caught:
        PluginHost._spawn_python(manifest, None, runtime, environment)
    assert caught.value.kind == "process_start_failed"


def test_community_plugin_enforces_windows_appcontainer_even_when_env_mode_off(tmp_path, monkeypatch):
    from dataforge_workbench.security import sandbox, windows_appcontainer
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    monkeypatch.setenv("DATAFORGE_SANDBOX_MODE", "off")
    monkeypatch.setattr(host_module.subprocess, "Popen", lambda *a, **kw: pytest.fail("uncontained plugin must never launch"))
    monkeypatch.setattr(
        windows_appcontainer.WindowsSandbox,
        "launch",
        lambda self, **kw: (_ for _ in ()).throw(RuntimeError("win32 failed")),
    )
    runtime = tmp_path / "installed" / "fixture"
    environment = tmp_path / "environments" / "fixture"
    runtime.mkdir(parents=True)
    environment.mkdir(parents=True)
    manifest = SimpleNamespace(plugin_id="fixture", entrypoint="example:handle", capabilities=(), permissions=("network",))
    with pytest.raises(PluginError) as caught:
        PluginHost._spawn_python(manifest, None, runtime, environment)
    assert caught.value.kind == "process_start_failed"
