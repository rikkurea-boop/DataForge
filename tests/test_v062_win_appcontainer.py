from __future__ import annotations

import ctypes
import io
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dataforge_workbench.security import sandbox
from dataforge_workbench.security import windows_appcontainer as win


def _write_pointer(pointer, value):
    pointer._obj.value = value


class MockWin32:
    def __init__(self):
        self.calls = []
        self.profile_result = 0
        self.fail_at = ""
        self.running = True
        self.descendant_running = False
        self.exit_code = 0
        self.pipes = [(100, 101), (102, 103), (104, 105)]
        self.acl_changes = []
        self.attributes = {}
        self.libs = {}

    def load(self, name, *, use_last_error):
        assert use_last_error
        library = self.libs.setdefault(name, SimpleNamespace())
        for symbol in dir(self):
            if symbol.startswith("_") or not symbol[:1].isupper():
                continue
            setattr(library, symbol, Mock(side_effect=self._wrap(symbol)))
        return library

    def _wrap(self, symbol):
        def invoke(*args):
            self.calls.append((symbol, *args))
            if self.fail_at == symbol:
                return 0
            return getattr(self, symbol)(*args)

        return invoke

    @property
    def names(self):
        return [symbol for symbol, *_ in self.calls]

    def CreateAppContainerProfile(self, name, display, description, capabilities, count, output):
        assert name == display and name.startswith("DataForge.Sandbox.")
        assert bool(capabilities) == bool(count)
        if self.profile_result == 0:
            _write_pointer(output, 700)
        return self.profile_result

    def DeriveAppContainerSidFromAppContainerName(self, name, output):
        _write_pointer(output, 701)
        return 0

    def DeleteAppContainerProfile(self, name):
        return 0

    def FreeSid(self, sid):
        return None

    def ConvertStringSidToSidW(self, string, output):
        _write_pointer(output, 702)
        return 1

    def GetNamedSecurityInfoW(self, path, kind, info, owner, group, dacl, sacl, descriptor):
        assert kind == win.SE_FILE_OBJECT and info == win.DACL_SECURITY_INFORMATION
        self.acl_path = path
        _write_pointer(dacl, 800)
        _write_pointer(descriptor, 801)
        return 0

    def SetEntriesInAclW(self, count, entry_pointer, old, output):
        entry = entry_pointer._obj
        assert count == 1 and old.value == 800 and entry.Trustee.TrusteeForm == 0
        self.acl_changes.append((
            Path(self.acl_path), entry.grfAccessMode, entry.grfAccessPermissions,
            entry.grfInheritance, entry.Trustee.ptstrName,
        ))
        _write_pointer(output, 802)
        return 0

    def SetNamedSecurityInfoW(self, path, kind, info, owner, group, dacl, sacl):
        assert path == self.acl_path and dacl.value == 802
        return 0

    def LocalFree(self, allocation):
        return None

    def CreateMutexW(self, attributes, owner, name):
        assert not owner and name == r"Local\DataForge.Sandbox.Dacl"
        return 404

    def ReleaseMutex(self, mutex):
        assert mutex == 404
        return 1

    def CreatePipe(self, read, write, security, size):
        assert security._obj.bInheritHandle == 1
        read_handle, write_handle = self.pipes.pop(0)
        _write_pointer(read, read_handle)
        _write_pointer(write, write_handle)
        return 1

    def SetHandleInformation(self, handle, mask, flags):
        assert (mask, flags) == (win.HANDLE_FLAG_INHERIT, 0)
        return 1

    def GetCurrentProcess(self):
        return 500

    def DuplicateHandle(self, source, source_handle, target, output, access, inheritable, options):
        assert not inheritable
        _write_pointer(output, 450)
        return 1

    def InitializeProcThreadAttributeList(self, attributes, count, flags, size):
        assert count == 2
        _write_pointer(size, 256)
        return bool(attributes)

    def UpdateProcThreadAttribute(self, attributes, flags, attribute, pointer, size, prev, result):
        data = pointer._obj
        if attribute == win.PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES:
            capabilities = [(cap.Sid, cap.Attributes) for cap in data.Capabilities[:data.CapabilityCount]] if data.Capabilities else []
            self.attributes[attribute] = (data.AppContainerSid, data.CapabilityCount, bool(data.Capabilities), capabilities)
        else:
            assert attribute == win.PROC_THREAD_ATTRIBUTE_HANDLE_LIST
            self.attributes[attribute] = list(data)
        return 1

    def DeleteProcThreadAttributeList(self, attributes):
        return None

    def CreateProcessW(self, exe, argv, proc, thread, inherit, flags, env, cwd, startup, process):
        assert inherit
        assert startup._obj.StartupInfo.cb == ctypes.sizeof(win.STARTUPINFOEXW)
        data = startup._obj.StartupInfo
        assert data.dwFlags == win.STARTF_USESTDHANDLES
        assert self.attributes[win.PROC_THREAD_ATTRIBUTE_HANDLE_LIST] == list(
            dict.fromkeys((data.hStdInput, data.hStdOutput, data.hStdError))
        )
        assert argv.value.startswith(subprocess.list2cmdline([exe]))
        assert flags & win.CREATE_UNICODE_ENVIRONMENT
        self.last_env = env[:].rstrip("\x00").split("\x00")
        process._obj.dwProcessId = 1200
        process._obj.hProcess = 401
        process._obj.hThread = 402
        return 1

    def CreateJobObjectW(self, security, name):
        return 403

    def SetInformationJobObject(self, job, info, limits, size):
        assert job == 403 and info == win.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION
        assert limits._obj.BasicLimitInformation.LimitFlags == win.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        return 1

    def AssignProcessToJobObject(self, job, process):
        assert (job, process) == (403, 401)
        return 1

    def QueryInformationJobObject(self, job, info, accounting, size, used):
        assert info == win.JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION
        accounting._obj.ActiveProcesses = int(self.running) + int(self.descendant_running)
        return 1

    def ResumeThread(self, thread):
        assert thread == 402
        return 1

    def WaitForSingleObject(self, handle, milliseconds):
        if handle == 404:
            return win.WAIT_OBJECT_0
        assert handle in {401, 450}
        return win.WAIT_TIMEOUT if self.running else win.WAIT_OBJECT_0

    def GetExitCodeProcess(self, handle, output):
        _write_pointer(output, self.exit_code)
        return 1

    def TerminateProcess(self, process, code):
        assert process == 401
        self.running = False
        self.exit_code = code
        return 1

    def TerminateJobObject(self, job, code):
        assert job == 403
        self.running = self.descendant_running = False
        self.exit_code = code
        return 1

    def CloseHandle(self, handle):
        return 1


@pytest.fixture
def mocked_windows(monkeypatch, tmp_path):
    # Patch the sandbox's platform view without changing pathlib or pytest's OS.
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    monkeypatch.setenv("PATHEXT", os.pathsep.join((".COM", ".EXE", ".BAT", ".CMD")))
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    fake = MockWin32()
    monkeypatch.setattr(ctypes, "WinDLL", fake.load, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: win.ERROR_INSUFFICIENT_BUFFER, raising=False)
    pipe_streams = {}

    def stream_from_handle(api, handle, mode, buffering, encoding, errors):
        data = {102: b"out\n", 104: b"err\n"}.get(handle, b"")
        stream = io.BytesIO(data) if "b" in mode else io.StringIO(data.decode())
        pipe_streams[handle] = stream
        return stream

    monkeypatch.setattr(win, "_stream_from_handle", stream_from_handle)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    exe = tmp_path / "runtime" / "python.exe"
    exe.parent.mkdir()
    exe.touch(mode=0o755)
    return fake, exe, home, pipe_streams


def _spawn(launch, **kwargs):
    return sandbox.spawn_sandboxed_process(
        launch, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs,
    )


@pytest.mark.parametrize("allow_network", [False, True])
@pytest.mark.parametrize("existing_profile", [False, True])
def test_profile_and_capabilities(mocked_windows, tmp_path, allow_network, existing_profile):
    fake, exe, _, _ = mocked_windows
    if existing_profile:
        fake.profile_result = ctypes.c_int32(0x800700B7).value
    launch = sandbox.prepare_sandboxed_command(
        [str(exe), "-c", "pass"], sandbox.SandboxPolicy(tmp_path, allow_network=allow_network),
    )
    with _spawn(launch) as process:
        assert process.pid == 1200
        assert ("DeriveAppContainerSidFromAppContainerName" in fake.names) is existing_profile
        sid, count, pointer_is_set, capabilities = fake.attributes[win.PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES]
        assert sid == (701 if existing_profile else 700)
        assert (count, pointer_is_set) == (int(allow_network), allow_network)
        assert capabilities == ([(702, win.SE_GROUP_ENABLED)] if allow_network else [])
        converted = [value for symbol, value, *_ in fake.calls if symbol == "ConvertStringSidToSidW"]
        assert converted == (["S-1-15-3-1"] if allow_network else [])
        fake.running = False
    assert fake.names.count("DeleteAppContainerProfile") == 1
    freed_sid = [allocation.value for name, allocation, *_ in fake.calls if name == "FreeSid"]
    assert freed_sid == [sid]
    local_frees = [allocation.value for name, allocation, *_ in fake.calls if name == "LocalFree"]
    assert (702 in local_frees) is allow_network


def test_acl_scoping_and_revocation(mocked_windows, tmp_path):
    fake, exe, home, _ = mocked_windows
    readable, writable = tmp_path / "readable", tmp_path / "writable"
    ssh, aws = home / ".ssh", home / ".aws"
    denied = readable / "blocked"
    for path in (readable, writable, ssh, aws, denied):
        path.mkdir()
    allowed_child = readable / "allowed"
    allowed_child.mkdir()
    launch = sandbox.prepare_sandboxed_command(
        [str(exe), "-c", "pass"],
        sandbox.SandboxPolicy(
            tmp_path, readable_dirs=(readable, home, ssh, aws, denied),
            writable_dirs=(writable, home), denied_paths=(denied,),
        ),
    )
    process = _spawn(launch)
    expected = {
        exe.parent: (win.READ_ACCESS, 3), readable: (win.READ_ACCESS, 0),
        allowed_child: (win.READ_ACCESS, 3), writable: (win.WRITE_ACCESS, 3),
    }
    assert {path: (mask, inheritance) for path, mode, mask, inheritance, _ in fake.acl_changes} == expected
    assert all(mode == win.GRANT_ACCESS for _, mode, *_ in fake.acl_changes)
    launch.cleanup()
    assert process.returncode == 1
    assert {path for path, mode, *_ in fake.acl_changes if mode == win.REVOKE_ACCESS} == set(expected)
    assert {path for name, path, *_ in fake.calls if name == "GetNamedSecurityInfoW"} == {
        str(path) for path in expected
    }
    local_frees = [allocation.value for name, allocation, *_ in fake.calls if name == "LocalFree"]
    assert local_frees.count(801) == local_frees.count(802) == 2 * len(expected)


def test_acl_never_inherits_onto_linked_files(mocked_windows, tmp_path):
    _, exe, home, _ = mocked_windows
    readable = tmp_path / "readable"
    readable.mkdir()
    secret = home / ".netrc"
    secret.touch()
    os.link(secret, readable / "alias")
    policy = sandbox.SandboxPolicy(tmp_path, readable_dirs=(readable,))
    assert win._grant_paths(policy, [exe]) == {
        readable: (win.READ_ACCESS, 0), exe.parent: (win.READ_ACCESS, 3),
    }


def test_launch_order_and_process_lifecycle(mocked_windows, tmp_path):
    fake, exe, _, streams = mocked_windows
    launch = sandbox.prepare_sandboxed_command([str(exe), "-c", "pass"], sandbox.SandboxPolicy(tmp_path))
    assert launch.status == {
        "engine": "windows_appcontainer", "enforced": True, "network_isolated": True,
        "allow_network": False, "job_object": True, "writable_roots": [],
    }
    assert launch.argv == [] and launch.preexec_fn is None
    process = _spawn(launch, text=True, encoding="utf-8")
    assert isinstance(process, win.AppContainerProcess)
    create = next(call for call in fake.calls if call[0] == "CreateProcessW")
    assert create[6] & win.CREATE_SUSPENDED and create[6] & win.EXTENDED_STARTUPINFO_PRESENT
    ordered = ("CreateProcessW", "SetInformationJobObject", "AssignProcessToJobObject", "ResumeThread")
    assert [event for event in fake.names if event in ordered] == list(ordered)
    assert fake.attributes[win.PROC_THREAD_ATTRIBUTE_HANDLE_LIST] == [100, 103, 105]
    assert process.poll() is None
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(timeout=0.01)
    with pytest.raises(subprocess.TimeoutExpired):
        process.communicate("input", timeout=0.01)
    fake.running = False
    fake.descendant_running = True
    fake.exit_code = 17
    assert process.communicate(timeout=2) == ("out\n", "err\n")
    assert process.poll() == process.wait() == process.returncode == 17
    assert not fake.descendant_running
    assert all(stream.closed for stream in streams.values())
    process.kill()
    launch.cleanup()
    assert fake.names.count("DeleteAppContainerProfile") == 1
    job_closed = next(i for i, call in enumerate(fake.calls) if call == ("CloseHandle", 403))
    assert fake.names.index("TerminateJobObject") < job_closed < fake.names.index("DeleteAppContainerProfile")


@pytest.mark.parametrize("mode,allow_network", [("enforce", True), ("auto", False)])
@pytest.mark.parametrize("failed_call", ["CreateProcessW", "AssignProcessToJobObject", "ResumeThread"])
def test_win32_failure_is_closed(mocked_windows, tmp_path, mode, allow_network, failed_call):
    fake, exe, _, streams = mocked_windows
    fake.fail_at = failed_call
    fallback = Mock(side_effect=AssertionError("unconfined Popen called"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sandbox.subprocess, "Popen", fallback)
        launch = sandbox.prepare_sandboxed_command(
            [str(exe), "-c", "pass"], sandbox.SandboxPolicy(tmp_path, allow_network=allow_network, mode=mode),
        )
        with pytest.raises(RuntimeError, match=failed_call):
            _spawn(launch)
    assert all(stream.closed for stream in streams.values())
    assert fake.names.count("DeleteAppContainerProfile") == 1
    assert any(mode == win.REVOKE_ACCESS for _, mode, *_ in fake.acl_changes)
    if failed_call == "AssignProcessToJobObject":
        assert "ResumeThread" not in fake.names and "TerminateProcess" in fake.names
    if failed_call == "ResumeThread":
        assert "TerminateJobObject" in fake.names
    fallback.assert_not_called()


def test_disabled_windows_launch_uses_regular_popen(mocked_windows, monkeypatch, tmp_path):
    _, exe, _, _ = mocked_windows
    popen = Mock()
    monkeypatch.setattr(sandbox.subprocess, "Popen", popen)
    policy = sandbox.SandboxPolicy(tmp_path, mode="off")
    launch = sandbox.prepare_sandboxed_command([str(exe)], policy)
    assert launch.status["engine"] == "disabled"
    assert sandbox.spawn_sandboxed_process(launch, stdout=subprocess.PIPE) == popen.return_value
    popen.assert_called_once_with([str(exe)], preexec_fn=None, stdout=subprocess.PIPE)


@pytest.mark.skipif(os.name != "nt", reason="Windows AppContainer live isolation test requires Windows")
def test_live_appcontainer_file_and_network_isolation(tmp_path, monkeypatch):
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    output = tmp_path / "output"
    output.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("private", encoding="utf-8")
    readable = tmp_path / "readable"
    readable.mkdir()
    (readable / "input.txt").write_text("input", encoding="utf-8")
    code = """
import pathlib, socket, sys
output, outside, readable = map(pathlib.Path, sys.argv[1:])
output.write_text("allowed", encoding="utf-8")
assert output.read_text(encoding="utf-8") == "allowed"
assert readable.read_text(encoding="utf-8") == "input"
for action in (lambda: outside.read_bytes(), lambda: outside.write_bytes(b"unexpected"),
               lambda: readable.write_bytes(b"unexpected")):
    try:
        action()
    except PermissionError:
        pass
    else:
        raise AssertionError("unexpected filesystem access")
with socket.socket() as sock:
    sock.settimeout(3)
    try:
        sock.connect(("1.1.1.1", 443))
    except OSError as exc:
        assert exc.winerror == 10013, repr(exc)
    else:
        raise AssertionError("unexpected outbound connection")
print("isolated")
"""
    policy = sandbox.SandboxPolicy(
        tmp_path, writable_dirs=(output,), readable_dirs=(readable,), mode="enforce",
    )
    launch = sandbox.prepare_sandboxed_command(
        [sys.executable, "-I", "-S", "-c", code, str(output / "new.txt"), str(outside), str(readable / "input.txt")],
        policy,
    )
    try:
        process = _spawn(launch, cwd=output, text=True)
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 0, stderr
        assert stdout.strip() == "isolated"
        assert outside.read_text(encoding="utf-8") == "private"
        assert (output / "new.txt").read_text(encoding="utf-8") == "allowed"
    finally:
        launch.cleanup()


@pytest.mark.skipif(os.name != "nt", reason="Windows AppContainer live isolation test requires Windows")
def test_live_appcontainer_job_and_profile_cleanup(tmp_path, monkeypatch):
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = win.PTR
    kernel.OpenProcess.argtypes = [win.DWORD, win.BOOL, win.DWORD]
    code = """
import subprocess, sys
child = subprocess.Popen([sys.executable, "-I", "-S", "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
sys.stdin.readline()
"""
    policy = sandbox.SandboxPolicy(tmp_path, writable_dirs=(tmp_path,), mode="enforce")
    launch = sandbox.prepare_sandboxed_command([sys.executable, "-I", "-S", "-c", code], policy)
    api = win._load_win32()
    child = None
    try:
        process = _spawn(launch, cwd=tmp_path, text=True)
        lines = queue.Queue()
        threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True).start()
        child = kernel.OpenProcess(0x00100000, False, int(lines.get(timeout=10)))
        assert child
        assert api["WaitForSingleObject"](child, 0) == win.WAIT_TIMEOUT
        process.stdin.write("\n")
        process.stdin.flush()
        assert process.wait(timeout=10) == 0
        assert api["WaitForSingleObject"](child, 5000) == win.WAIT_OBJECT_0
        sid = win.PTR()
        result = api["CreateAppContainerProfile"](
            process.profile_name, process.profile_name, "DataForge cleanup test", None, 0, ctypes.byref(sid),
        )
        assert result == 0, f"Expected a new profile, HRESULT 0x{result & 0xFFFFFFFF:08X}"
        try:
            assert sid
        finally:
            api["FreeSid"](sid)
            assert api["DeleteAppContainerProfile"](process.profile_name) == 0
    finally:
        launch.cleanup()
        if child:
            api["CloseHandle"](child)


def test_studio_local_and_plugin_host_route_custom_launcher(tmp_path, monkeypatch):
    from dataforge_workbench.plugins import host as host_module
    from dataforge_workbench.studio import local as local_module

    launched: list[tuple[str, dict[str, object]]] = []

    class FakeProc:
        def __init__(self, label: str, kwargs: dict[str, object]) -> None:
            self.pid = 4242
            self.returncode = 0
            self.stdout = io.StringIO("")
            self.stderr = io.StringIO("")
            launched.append((label, kwargs))

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def terminate(self) -> None:
            return None

        def kill(self) -> None:
            return None

    host_launch = sandbox.SandboxedLaunch(
        argv=[],
        launcher=lambda **kw: FakeProc("host", kw),
        status={"engine": "windows_appcontainer", "enforced": True},
    )
    monkeypatch.setattr(host_module, "prepare_sandboxed_command", lambda *_a, **_kw: host_launch)
    monkeypatch.setattr(host_module.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("host Popen bypassed launcher"))
    host_proc = host_module.PluginHost._spawn_process(
        [sys.executable, "-c", "pass"],
        cwd=tmp_path,
        sandbox_policy=sandbox.SandboxPolicy(tmp_path, mode="enforce"),
    )
    assert host_proc.pid == 4242

    local_launch = sandbox.SandboxedLaunch(
        argv=[],
        launcher=lambda **kw: FakeProc("local", kw),
        status={"engine": "windows_appcontainer", "enforced": True},
    )
    monkeypatch.setattr(local_module, "resolve_local_python", lambda *_a, **_kw: sys.executable)
    monkeypatch.setattr(local_module, "prepare_sandboxed_command", lambda *_a, **_kw: local_launch)
    monkeypatch.setattr(local_module.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("local Popen bypassed launcher"))
    local_res = local_module.run_local_script(
        script="print('ok')\n",
        work_dir=tmp_path,
        uploads=(),
        workspace_dir=tmp_path,
    )
    assert local_res["sandbox"]["engine"] == "windows_appcontainer"
    assert [tag for tag, _ in launched] == ["host", "local"]


@pytest.mark.parametrize("isolated", [False, True])
def test_venv_launcher_resolves_base_python_and_preserves_prefix(mocked_windows, tmp_path, isolated):
    fake, _, _, _ = mocked_windows
    base = tmp_path / "base"
    base.mkdir()
    base_py = base / "python.exe"
    base_py.touch(mode=0o755)
    venv = tmp_path / "venv"
    venv_py = venv / "Scripts" / "python.exe"
    venv_py.parent.mkdir(parents=True)
    venv_py.touch(mode=0o755)
    (venv / "pyvenv.cfg").write_text(f"home = {base}\n", encoding="utf-8")

    argv = [str(venv_py), "-I", "-c", "pass"] if isolated else [str(venv_py), "-c", "pass"]
    launch = sandbox.prepare_sandboxed_command(argv, sandbox.SandboxPolicy(tmp_path))
    with _spawn(launch) as process:
        fake.running = False
        assert process.wait() == 0
    create = next(call for call in fake.calls if call[0] == "CreateProcessW")
    assert Path(create[1]) == base_py.resolve()
    launcher_entries = [item for item in fake.last_env if item.startswith("__PYVENV_LAUNCHER__=")]
    if isolated:
        assert launcher_entries == []
    else:
        assert launcher_entries == [f"__PYVENV_LAUNCHER__={venv_py.resolve()}"]
