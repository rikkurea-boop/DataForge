from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.security import sandbox
from dataforge_workbench.security.sandbox import SandboxPolicy, apply_linux_landlock, prepare_sandboxed_command
from dataforge_workbench.studio.local import run_local_script


class RecordingLibc:
    def __init__(self, paths: dict[int, Path], failed_syscall: int | None = None) -> None:
        self.paths = paths
        self.failed_syscall = failed_syscall
        self.rules: list[tuple[Path, int]] = []
        self.restricted = False

    def prctl(self, *_args) -> int:
        return 0

    def syscall(self, nr, *args) -> int:
        if nr.value == self.failed_syscall:
            return -1
        if nr.value == sandbox._SYS_LANDLOCK_CREATE_RULESET:
            return 3 if args[2].value else 999
        if nr.value == sandbox._SYS_LANDLOCK_ADD_RULE:
            attr = args[2]._obj
            self.rules.append((self.paths[attr.parent_fd], attr.allowed_access))
            return 0
        assert nr.value == sandbox._SYS_LANDLOCK_RESTRICT_SELF
        self.restricted = True
        return 0


@pytest.fixture
def recording_libc(monkeypatch):
    paths: dict[int, Path] = {}
    original_open = os.open

    def record_open(path, flags, *args, **kwargs):
        fd = original_open(path, flags, *args, **kwargs)
        paths[fd] = Path(path).resolve()
        return fd

    monkeypatch.setattr(sandbox.os, "open", record_open)
    return RecordingLibc(paths)


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory fd open required for Landlock tests")
@pytest.mark.parametrize("secret_exists", [False, True])
def test_landlock_excludes_denied_paths_from_all_overlapping_grants(
    tmp_path, monkeypatch, recording_libc, secret_exists
):
    ws = tmp_path / "ws"
    work = ws / "studio" / "run"
    work.mkdir(parents=True)
    private = work / "private"
    private.mkdir()
    (private / "token").write_text("fixture")
    secrets = ws / ".secrets"
    if secret_exists:
        secrets.mkdir()
        (secrets / "oauth").write_text("fixture")
        (work / "secret-alias").symlink_to(secrets, target_is_directory=True)
    home = tmp_path / "home"
    ssh = home / ".ssh"
    ssh.mkdir(parents=True)
    (ssh / "id_key").write_text("fixture")
    monkeypatch.setattr(sandbox.Path, "home", lambda: home)
    # Exercise implicit Python roots too: no broader grant may bypass an exclusion.
    monkeypatch.setattr(sandbox, "_python_prefix_roots", lambda _exes: [tmp_path])
    policy = SandboxPolicy(
        workspace_dir=ws,
        readable_dirs=(ws, secrets, private),
        writable_dirs=(ws, private),
        denied_paths=(private,),
    )

    assert apply_linux_landlock(policy, libc=recording_libc, _force_linux=True)
    assert recording_libc.restricted
    for denied in (secrets, private, ssh):
        assert not any(denied.resolve().is_relative_to(root) for root, _ in recording_libc.rules)
        assert not any(root.is_relative_to(denied.resolve()) for root, _ in recording_libc.rules)
    assert (work.resolve(), sandbox._LANDLOCK_WRITE_MASK | sandbox._LANDLOCK_ACCESS_FS_TRUNCATE) not in recording_libc.rules


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory fd open required for Landlock tests")
def test_landlock_preserves_access_to_safe_workspace_data(tmp_path, recording_libc):
    ws = tmp_path / "ws"
    work = ws / "studio" / "run"
    work.mkdir(parents=True)
    data = ws / "artifacts"
    data.mkdir()
    assert apply_linux_landlock(
        SandboxPolicy(workspace_dir=ws, writable_dirs=(work,)),
        libc=recording_libc, _force_linux=True,
    )
    assert (data.resolve(), sandbox._LANDLOCK_READ_MASK) in recording_libc.rules
    assert (work.resolve(), sandbox._LANDLOCK_WRITE_MASK | sandbox._LANDLOCK_ACCESS_FS_TRUNCATE) in recording_libc.rules


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory fd open required for Landlock tests")
def test_landlock_plugin_policy_does_not_grant_other_plugins_or_ssh_temp(tmp_path, recording_libc):
    storage = tmp_path / "plugins"
    runtime = storage / "installed" / "plugin-a"
    environment = storage / "environments" / "plugin-a"
    private_tmp = storage / "tmp" / "plugin-a"
    peer_tmp = storage / "tmp" / "plugin-b"
    ssh_temp = tmp_path / "df_ssh_fixture"
    for directory in (runtime, environment, private_tmp, peer_tmp, ssh_temp):
        directory.mkdir(parents=True)
    assert apply_linux_landlock(
        SandboxPolicy(
            workspace_dir=storage, readable_dirs=(runtime, environment),
            writable_dirs=(private_tmp,), read_workspace=False,
        ),
        libc=recording_libc, _force_linux=True,
    )
    for denied in (peer_tmp, ssh_temp):
        assert not any(denied.resolve().is_relative_to(root) for root, _ in recording_libc.rules)
    assert (runtime.resolve(), sandbox._LANDLOCK_READ_MASK) in recording_libc.rules
    assert (private_tmp.resolve(), sandbox._LANDLOCK_WRITE_MASK | sandbox._LANDLOCK_ACCESS_FS_TRUNCATE) in recording_libc.rules


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory fd open required for Landlock tests")
@pytest.mark.parametrize("failed_syscall", [444, 445, 446])
def test_landlock_reports_setup_failures(tmp_path, recording_libc, failed_syscall):
    recording_libc.failed_syscall = failed_syscall
    assert not apply_linux_landlock(
        SandboxPolicy(workspace_dir=tmp_path), libc=recording_libc, _force_linux=True,
    )


@pytest.mark.parametrize("mode", ["auto", "enforce"])
def test_linux_launch_fails_closed_and_does_not_claim_enforcement(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    monkeypatch.setattr(sandbox, "apply_linux_landlock", lambda *a, **kw: False)
    launch = prepare_sandboxed_command(
        [sys.executable, "-c", "pass"],
        SandboxPolicy(workspace_dir=tmp_path, mode=mode, allow_network=True),
    )
    assert launch.status["enforced"] is False
    with pytest.raises(RuntimeError, match="Landlock enforcement failed"):
        launch.preexec_fn()
    assert launch.status["enforced"] is False


@pytest.mark.parametrize("allow_network,isolated", [(False, False), (False, True), (True, False)])
def test_linux_launch_requires_network_isolation_unless_permitted(
    tmp_path, monkeypatch, allow_network, isolated
):
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    calls = []
    monkeypatch.setattr(sandbox, "_isolate_linux_network", lambda: calls.append("network") or isolated)
    monkeypatch.setattr(sandbox, "apply_linux_landlock", lambda *a, **kw: calls.append("filesystem") or True)
    launch = prepare_sandboxed_command(
        [sys.executable], SandboxPolicy(workspace_dir=tmp_path, allow_network=allow_network, mode="enforce")
    )
    if not allow_network and not isolated:
        with pytest.raises(RuntimeError, match="network isolation"):
            launch.preexec_fn()
        assert calls == ["network"]
        assert launch.status["enforced"] is False
    else:
        launch.preexec_fn()
        assert calls == (["filesystem"] if allow_network else ["network", "filesystem"])
        assert launch.status["enforced"] is True


def test_linux_auto_mode_refuses_execution_when_network_namespace_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    monkeypatch.setattr(sandbox, "_isolate_linux_network", lambda: False)
    monkeypatch.setattr(sandbox, "apply_linux_landlock", lambda *a, **kw: True)
    launch = prepare_sandboxed_command(
        [sys.executable], SandboxPolicy(workspace_dir=tmp_path, allow_network=False, mode="auto")
    )
    with pytest.raises(RuntimeError, match="network isolation"):
        launch.preexec_fn()
    assert launch.status["enforced"] is False
    assert launch.status["network_isolated"] is False


@pytest.mark.parametrize("result", [0, -1])
def test_linux_network_namespace_result(monkeypatch, result):
    flags = []
    libc = SimpleNamespace(unshare=lambda flag: flags.append(flag.value) or result)
    monkeypatch.setattr(sandbox.ctypes, "CDLL", lambda *a, **kw: libc)
    assert sandbox._isolate_linux_network() is (result == 0)
    expected = [sandbox._CLONE_NEWNET] if result == 0 else [sandbox._CLONE_NEWNET, sandbox._CLONE_NEWUSER | sandbox._CLONE_NEWNET]
    assert flags == expected


def test_linux_network_namespace_unavailable(monkeypatch):
    monkeypatch.setattr(sandbox.ctypes, "CDLL", lambda *a, **kw: SimpleNamespace())
    assert sandbox._isolate_linux_network() is False


def test_required_containment_cannot_be_disabled_by_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAFORGE_SANDBOX_MODE", "off")
    monkeypatch.setattr(sandbox.sys, "platform", "unsupported")
    with pytest.raises(RuntimeError, match="sandbox is unavailable"):
        prepare_sandboxed_command([sys.executable], SandboxPolicy(workspace_dir=tmp_path, mode="enforce"))


@pytest.mark.skipif(os.name != "posix", reason="POSIX preexec hook")
def test_local_reports_enforced_only_after_successful_child_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    monkeypatch.setattr(sandbox, "apply_linux_landlock", lambda *a, **kw: True)
    result = run_local_script(
        script="print('sandbox-test')", uploads=[], work_dir=tmp_path / "run",
        python_executable=sys.executable, workspace_dir=tmp_path, timeout_s=15,
    )
    assert result["sandbox"]["enforced"] is True


@pytest.mark.skipif(os.name != "posix", reason="POSIX preexec hook")
def test_failed_linux_setup_never_executes_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    monkeypatch.setattr(sandbox, "apply_linux_landlock", lambda *a, **kw: False)
    marker = tmp_path / "executed"
    launch = prepare_sandboxed_command(
        [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()"],
        SandboxPolicy(workspace_dir=tmp_path, allow_network=True),
    )
    with pytest.raises(subprocess.SubprocessError):
        subprocess.run(launch.argv, preexec_fn=launch.preexec_fn, check=True)
    assert not marker.exists()
    assert launch.status["enforced"] is False
