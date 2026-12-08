"""Win32 AppContainer launches with temporary filesystem grants and job containment."""

from __future__ import annotations

import contextlib
import ctypes as C
import hashlib
import itertools
import math
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .sandbox import SandboxPolicy

DWORD = C.c_uint32
BOOL = C.c_int32
HRESULT = C.c_int32
PTR = C.c_void_p
SIZE_T = C.c_size_t
WSTRING = C.c_wchar_p

ERROR_ALREADY_EXISTS_HRESULT = 0x800700B7
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_FILE_NOT_FOUND = 2
ERROR_PATH_NOT_FOUND = 3
SE_GROUP_ENABLED = 4
SE_FILE_OBJECT = 1
DACL_SECURITY_INFORMATION = 4
GRANT_ACCESS = 1
REVOKE_ACCESS = 4
OBJECT_AND_CONTAINER_INHERIT = 3
FILE_GENERIC_READ = 0x00120089
FILE_GENERIC_WRITE = 0x00120116
FILE_GENERIC_EXECUTE = 0x001200A0
DELETE = 0x00010000
READ_ACCESS = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE
WRITE_ACCESS = READ_ACCESS | FILE_GENERIC_WRITE | DELETE

PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
CREATE_SUSPENDED = 4
CREATE_UNICODE_ENVIRONMENT = 0x400
CREATE_NO_WINDOW = 0x08000000
STARTF_USESTDHANDLES = 0x100
HANDLE_FLAG_INHERIT = 1
DUPLICATE_SAME_ACCESS = 2
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION = 1
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
WAIT_OBJECT_0 = 0
WAIT_ABANDONED = 128
WAIT_TIMEOUT = 258
INFINITE = 0xFFFFFFFF

_PROFILE_SEQUENCE = itertools.count()
_HOST_STARTED = time.time_ns()


class SID_AND_ATTRIBUTES(C.Structure):
    _fields_ = [("Sid", PTR), ("Attributes", DWORD)]


class SECURITY_CAPABILITIES(C.Structure):
    _fields_ = [
        ("AppContainerSid", PTR),
        ("Capabilities", C.POINTER(SID_AND_ATTRIBUTES)),
        ("CapabilityCount", DWORD),
        ("Reserved", DWORD),
    ]


class TRUSTEE_W(C.Structure):
    _fields_ = [
        ("pMultipleTrustee", PTR), ("MultipleTrusteeOperation", DWORD),
        ("TrusteeForm", DWORD), ("TrusteeType", DWORD), ("ptstrName", PTR),
    ]


class EXPLICIT_ACCESS_W(C.Structure):
    _fields_ = [
        ("grfAccessPermissions", DWORD), ("grfAccessMode", DWORD),
        ("grfInheritance", DWORD), ("Trustee", TRUSTEE_W),
    ]


class SECURITY_ATTRIBUTES(C.Structure):
    _fields_ = [("nLength", DWORD), ("lpSecurityDescriptor", PTR), ("bInheritHandle", BOOL)]


class STARTUPINFOW(C.Structure):
    _fields_ = [
        ("cb", DWORD), ("lpReserved", WSTRING), ("lpDesktop", WSTRING), ("lpTitle", WSTRING),
        ("dwX", DWORD), ("dwY", DWORD), ("dwXSize", DWORD), ("dwYSize", DWORD),
        ("dwXCountChars", DWORD), ("dwYCountChars", DWORD), ("dwFillAttribute", DWORD),
        ("dwFlags", DWORD), ("wShowWindow", C.c_uint16), ("cbReserved2", C.c_uint16),
        ("lpReserved2", PTR), ("hStdInput", PTR), ("hStdOutput", PTR), ("hStdError", PTR),
    ]


class STARTUPINFOEXW(C.Structure):
    _fields_ = [("StartupInfo", STARTUPINFOW), ("lpAttributeList", PTR)]


class PROCESS_INFORMATION(C.Structure):
    _fields_ = [("hProcess", PTR), ("hThread", PTR), ("dwProcessId", DWORD), ("dwThreadId", DWORD)]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(C.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", C.c_int64), ("PerJobUserTimeLimit", C.c_int64),
        ("LimitFlags", DWORD), ("MinimumWorkingSetSize", SIZE_T), ("MaximumWorkingSetSize", SIZE_T),
        ("ActiveProcessLimit", DWORD), ("Affinity", SIZE_T), ("PriorityClass", DWORD),
        ("SchedulingClass", DWORD),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(C.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", C.c_uint64 * 6),
        ("ProcessMemoryLimit", SIZE_T), ("JobMemoryLimit", SIZE_T),
        ("PeakProcessMemoryUsed", SIZE_T), ("PeakJobMemoryUsed", SIZE_T),
    ]


class JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(C.Structure):
    _fields_ = [
        ("TotalUserTime", C.c_int64), ("TotalKernelTime", C.c_int64),
        ("ThisPeriodTotalUserTime", C.c_int64), ("ThisPeriodTotalKernelTime", C.c_int64),
        ("TotalPageFaultCount", DWORD), ("TotalProcesses", DWORD), ("ActiveProcesses", DWORD),
        ("TotalTerminatedProcesses", DWORD),
    ]


def _load_win32() -> dict[str, Any]:
    # Resolve Windows-only entry points lazily so importing this module is portable.
    load = getattr(C, "WinDLL", None)
    if load is None:
        raise RuntimeError("Windows AppContainer requires the Win32 API")
    pp = C.POINTER(PTR)
    pd = C.POINTER(DWORD)
    libraries = {
        "userenv": (
            ("CreateAppContainerProfile", HRESULT, WSTRING, WSTRING, WSTRING, PTR, DWORD, pp),
            ("DeriveAppContainerSidFromAppContainerName", HRESULT, WSTRING, pp),
            ("DeleteAppContainerProfile", HRESULT, WSTRING),
        ),
        "advapi32": (
            ("FreeSid", PTR, PTR),
            ("ConvertStringSidToSidW", BOOL, WSTRING, pp),
            ("GetNamedSecurityInfoW", DWORD, WSTRING, DWORD, DWORD, pp, pp, pp, pp, pp),
            ("SetEntriesInAclW", DWORD, DWORD, C.POINTER(EXPLICIT_ACCESS_W), PTR, pp),
            ("SetNamedSecurityInfoW", DWORD, WSTRING, DWORD, DWORD, PTR, PTR, PTR, PTR),
        ),
        "kernel32": (
            ("LocalFree", PTR, PTR),
            ("CreateMutexW", PTR, PTR, BOOL, WSTRING),
            ("ReleaseMutex", BOOL, PTR),
            ("CreatePipe", BOOL, pp, pp, C.POINTER(SECURITY_ATTRIBUTES), DWORD),
            ("SetHandleInformation", BOOL, PTR, DWORD, DWORD),
            ("GetCurrentProcess", PTR),
            ("DuplicateHandle", BOOL, PTR, PTR, PTR, pp, DWORD, BOOL, DWORD),
            ("InitializeProcThreadAttributeList", BOOL, PTR, DWORD, DWORD, C.POINTER(SIZE_T)),
            ("UpdateProcThreadAttribute", BOOL, PTR, DWORD, SIZE_T, PTR, SIZE_T, PTR, PTR),
            ("DeleteProcThreadAttributeList", None, PTR),
            ("CreateProcessW", BOOL, WSTRING, WSTRING, PTR, PTR, BOOL, DWORD, PTR, WSTRING,
             C.POINTER(STARTUPINFOEXW), C.POINTER(PROCESS_INFORMATION)),
            ("CreateJobObjectW", PTR, PTR, WSTRING),
            ("SetInformationJobObject", BOOL, PTR, DWORD, PTR, DWORD),
            ("AssignProcessToJobObject", BOOL, PTR, PTR),
            ("QueryInformationJobObject", BOOL, PTR, DWORD, PTR, DWORD, pd),
            ("ResumeThread", DWORD, PTR),
            ("WaitForSingleObject", DWORD, PTR, DWORD),
            ("GetExitCodeProcess", BOOL, PTR, pd),
            ("TerminateProcess", BOOL, PTR, DWORD),
            ("TerminateJobObject", BOOL, PTR, DWORD),
            ("CloseHandle", BOOL, PTR),
        ),
    }
    functions = {}
    for name, signatures in libraries.items():
        dll = load(name, use_last_error=True)
        for symbol, result, *args in signatures:
            function = getattr(dll, symbol)
            function.restype = result
            function.argtypes = args
            functions[symbol] = function
    return functions


def _last_error() -> int:
    return getattr(C, "get_last_error", lambda: 0)()


def _check(value: Any, function: str) -> Any:
    if not value:
        raise RuntimeError(f"{function} failed (Win32 error {_last_error()})")
    return value


def _hresult(result: int, function: str) -> None:
    result &= 0xFFFFFFFF
    if result & 0x80000000:
        raise RuntimeError(f"{function} failed (HRESULT 0x{result:08X})")


def _security_error(result: int, function: str, path: Path) -> None:
    if result:
        raise RuntimeError(f"{function} failed for {path} (Win32 error {result})")


def _free(api: dict[str, Any], function: str, allocation: PTR) -> None:
    if allocation:
        _check(not api[function](allocation), function)


def _venv_base_python(executable: Path) -> Path | None:
    if executable.name.lower() not in {"python.exe", "pythonw.exe"}:
        return None
    folder = executable.parent
    venv = folder.parent if folder.name.lower() == "scripts" else folder
    config = venv / "pyvenv.cfg"
    if not config.is_file():
        return None
    for line in config.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "home":
            base = Path(value.strip())
            if base.is_absolute():
                for candidate in (base / executable.name, base / "python.exe"):
                    if candidate.is_file():
                        return candidate.resolve(strict=True)
            break
    return None


def _runtime_roots(executables: Sequence[Path]) -> set[Path]:
    roots = set()
    for executable in executables:
        executable = executable.resolve(strict=True)
        folder = executable.parent
        if not executable.name.lower().startswith("python"):
            roots.update((executable, folder))
            continue
        venv = folder.parent if folder.name.lower() == "scripts" else folder
        config = venv / "pyvenv.cfg"
        if config.is_file():
            roots.add(venv)
            base_python = _venv_base_python(executable)
            if base_python is not None:
                roots.add(base_python.parent)
        else:
            roots.add(folder)
    return roots


def _grant_paths(policy: SandboxPolicy, executables: Sequence[Path]) -> dict[Path, tuple[int, int]]:
    from .sandbox import DEFAULT_DENIED_HOME_SUBPATHS

    home = Path.home()
    home_paths = {home, home.resolve()}
    denied = {item for path in policy.effective_denied_paths() for item in (path.absolute(), path.resolve())}
    system_root = os.environ.get("SystemRoot")
    windows = Path(system_root).resolve() if system_root else None
    grants: dict[Path, tuple[int, int]] = {}

    def excluded(path: Path) -> bool:
        return (
            path == path.parent
            or any(blocked.is_relative_to(path) for blocked in home_paths)
            or any(path.is_relative_to(blocked) for blocked in denied)
            or any(part.casefold() in DEFAULT_DENIED_HOME_SUBPATHS for part in path.parts)
        )

    def scan(path: Path, metadata: os.stat_result, tree: dict[Path, int]) -> bool:
        if excluded(path):
            return False
        if stat.S_ISLNK(metadata.st_mode) or (
            getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            return False
        if stat.S_ISREG(metadata.st_mode):
            # Inheriting onto a hardlink also changes the target's DACL.
            nlink = metadata.st_nlink
            if nlink == 0:
                nlink = os.lstat(path).st_nlink
            if nlink != 1:
                return False
            tree[path] = 0
            return True
        if not stat.S_ISDIR(metadata.st_mode):
            return False
        checkpoint = len(tree)
        whole_tree = not any(blocked.is_relative_to(path) for blocked in denied)
        with os.scandir(path) as children:
            for child in children:
                child_path = Path(child.path)
                if excluded(child_path) or not scan(child_path, child.stat(follow_symlinks=False), tree):
                    whole_tree = False
        if whole_tree:
            while len(tree) > checkpoint:
                tree.popitem()
        tree[path] = OBJECT_AND_CONTAINER_INHERIT if whole_tree else 0
        return whole_tree

    for candidates, mask in (
        (set(policy.readable_dirs) | _runtime_roots(executables), READ_ACCESS),
        (set(policy.writable_dirs), WRITE_ACCESS),
    ):
        for candidate in sorted(candidates):
            path = candidate.resolve()
            if excluded(candidate.absolute()) or excluded(path):
                continue
            if windows is not None and path.is_relative_to(windows):
                if mask == WRITE_ACCESS:
                    raise RuntimeError(f"Cannot grant writable access to Windows system path {path}")
                continue
            try:
                metadata = path.stat()
            except FileNotFoundError:
                continue
            tree: dict[Path, int] = {}
            scan(path, metadata, tree)
            for target, inheritance in tree.items():
                previous_mask, _ = grants.get(target, (0, 0))
                grants[target] = (previous_mask | mask, inheritance)
    return grants


@contextlib.contextmanager
def _acl_lock(api: dict[str, Any]):
    # Serialize DACL read/modify/write across launchers in the desktop session.
    mutex = _check(api["CreateMutexW"](None, False, r"Local\DataForge.Sandbox.Dacl"), "CreateMutexW")
    with contextlib.ExitStack() as resources:
        resources.callback(_close_handle, api, mutex)
        result = api["WaitForSingleObject"](mutex, 10_000)
        if result not in {WAIT_OBJECT_0, WAIT_ABANDONED}:
            raise RuntimeError(f"Could not acquire the AppContainer DACL mutex (wait result {result})")
        try:
            yield
        finally:
            _check(api["ReleaseMutex"](mutex), "ReleaseMutex")


def _acl(
    api: dict[str, Any], path: Path, sid: PTR, mask: int, inheritance: int,
    *, rollback: contextlib.ExitStack | None = None,
) -> None:
    descriptor, old_acl, new_acl = PTR(), PTR(), PTR()
    mode = REVOKE_ACCESS if rollback is None else GRANT_ACCESS
    entry = EXPLICIT_ACCESS_W(mask, mode, inheritance, TRUSTEE_W(None, 0, 0, 1, sid))
    with _acl_lock(api), contextlib.ExitStack() as allocations:
        allocations.callback(_free, api, "LocalFree", descriptor)
        allocations.callback(_free, api, "LocalFree", new_acl)
        result = api["GetNamedSecurityInfoW"](
            str(path), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, None, None,
            C.byref(old_acl), None, C.byref(descriptor),
        )
        if rollback is None and result in {ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND}:
            return
        _security_error(result, "GetNamedSecurityInfoW", path)
        if not old_acl:
            if rollback is None:
                return
            raise RuntimeError(f"Cannot safely add AppContainer access to a null DACL on {path}")
        _security_error(
            api["SetEntriesInAclW"](1, C.byref(entry), old_acl, C.byref(new_acl)),
            "SetEntriesInAclW", path,
        )
        _check(new_acl, "SetEntriesInAclW DACL allocation")
        if rollback is not None:
            rollback.callback(_acl, api, path, sid, 0, 0)
        _security_error(
            api["SetNamedSecurityInfoW"](
                str(path), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, None, None, new_acl, None,
            ),
            "SetNamedSecurityInfoW", path,
        )


def _close_handle(api: dict[str, Any], handle: int) -> None:
    _check(api["CloseHandle"](handle), "CloseHandle")


def _duplicate_handle(api: dict[str, Any], handle: int, *, inheritable: bool) -> int:
    current = api["GetCurrentProcess"]()
    duplicate = PTR()
    _check(
        api["DuplicateHandle"](current, handle, current, C.byref(duplicate), 0, inheritable, DUPLICATE_SAME_ACCESS),
        "DuplicateHandle",
    )
    return duplicate.value


def _stream_from_handle(
    api: dict[str, Any], handle: int, mode: str, buffering: int, encoding: str | None, errors: str | None,
) -> Any:
    import msvcrt

    try:
        flags = os.O_BINARY | os.O_NOINHERIT | (os.O_WRONLY if "w" in mode else os.O_RDONLY)
        fd = msvcrt.open_osfhandle(handle, flags)
    except BaseException:
        _close_handle(api, handle)
        raise
    try:
        return os.fdopen(fd, mode, buffering=buffering, encoding=encoding, errors=errors)
    except BaseException:
        os.close(fd)
        raise


def _stdio(
    api: dict[str, Any], streams: contextlib.ExitStack, handles: contextlib.ExitStack,
    index: int, value: Any, buffering: int, text: bool, encoding: str | None, errors: str | None,
) -> tuple[int, Any]:
    if value == subprocess.PIPE:
        read, write = PTR(), PTR()
        security = SECURITY_ATTRIBUTES(C.sizeof(SECURITY_ATTRIBUTES), None, 1)
        _check(api["CreatePipe"](C.byref(read), C.byref(write), C.byref(security), 0), "CreatePipe")
        child, parent = (read.value, write.value) if index == 0 else (write.value, read.value)
        handles.callback(_close_handle, api, child)
        try:
            _check(api["SetHandleInformation"](parent, HANDLE_FLAG_INHERIT, 0), "SetHandleInformation")
        except RuntimeError:
            _close_handle(api, parent)
            raise
        mode = ("w" if index == 0 else "r") + ("" if text else "b")
        stream = streams.enter_context(_stream_from_handle(api, parent, mode, buffering, encoding, errors))
        return child, stream

    import msvcrt

    # Use isolated null streams by default; the sandbox never borrows the host console.
    if value is None or value == subprocess.DEVNULL:
        flags = os.O_RDONLY if index == 0 else os.O_WRONLY
        fd = os.open(os.devnull, flags)
        try:
            handle = _duplicate_handle(api, msvcrt.get_osfhandle(fd), inheritable=True)
        finally:
            os.close(fd)
    else:
        fd = value if isinstance(value, int) else value.fileno()
        handle = _duplicate_handle(api, msvcrt.get_osfhandle(fd), inheritable=True)
    handles.callback(_close_handle, api, handle)
    return handle, None


def _environment(env: Mapping[str, str] | None) -> Any:
    if env is None:
        from .sandbox import sanitized_subprocess_env

        env = sanitized_subprocess_env()
    parts = []
    for key, value in sorted(env.items(), key=lambda item: item[0].upper()):
        if not key or "=" in key or "\x00" in key or "\x00" in value:
            raise RuntimeError("Invalid Windows sandbox environment entry")
        parts.append(f"{key}={value}")
    return C.create_unicode_buffer("\x00".join(parts) + "\x00")


def _wait_handle(api: dict[str, Any], handle: int, milliseconds: int) -> bool:
    result = api["WaitForSingleObject"](handle, milliseconds)
    if result == WAIT_OBJECT_0:
        return True
    if result == WAIT_TIMEOUT:
        return False
    raise RuntimeError(f"WaitForSingleObject failed (Win32 error {_last_error()})")


def _stop_job(api: dict[str, Any], job: int) -> None:
    accounting = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
    deadline = time.monotonic() + 5
    terminated = False
    while True:
        _check(
            api["QueryInformationJobObject"](
                job, JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION, C.byref(accounting), C.sizeof(accounting), None,
            ),
            "QueryInformationJobObject",
        )
        if not accounting.ActiveProcesses:
            return
        if not terminated:
            _check(api["TerminateJobObject"](job, 1), "TerminateJobObject")
            terminated = True
        if time.monotonic() >= deadline:
            raise RuntimeError("Timed out waiting for the AppContainer job to exit")
        time.sleep(0.01)


class AppContainerProcess:
    """Popen-style Win32 process with a job and profile owned by its lifetime."""

    def __init__(
        self, api: dict[str, Any], info: PROCESS_INFORMATION, job: int,
        resources: contextlib.ExitStack, argv: list[str], profile_name: str, stdio: tuple[Any, Any, Any],
    ) -> None:
        self.pid = info.dwProcessId
        self.args = argv
        self.profile_name = profile_name
        self.stdin, self.stdout, self.stderr = stdio
        self.returncode: int | None = None
        self._process, self._job = info.hProcess, job
        self._api, self._resources = api, resources
        self._lock = threading.Lock()
        self._workers: list[threading.Thread] | None = None
        self._output: list[Any] = [None, None]
        self._io_error: Exception | None = None

    def _reap(self) -> int:
        code = DWORD()
        _check(self._api["GetExitCodeProcess"](self._process, C.byref(code)), "GetExitCodeProcess")
        self.returncode = code.value
        self._resources.close()
        return self.returncode

    def poll(self) -> int | None:
        with self._lock:
            if self.returncode is None and _wait_handle(self._api, self._process, 0):
                return self._reap()
            return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        with self._lock:
            if self.returncode is not None:
                return self.returncode
            if _wait_handle(self._api, self._process, 0):
                return self._reap()
            handle = _duplicate_handle(self._api, self._process, inheritable=False)
        try:
            milliseconds = INFINITE if timeout is None else min(INFINITE - 1, math.ceil(max(0, timeout) * 1000))
            if not _wait_handle(self._api, handle, milliseconds):
                raise subprocess.TimeoutExpired(self.args, timeout)
        finally:
            _close_handle(self._api, handle)
        with self._lock:
            return self._reap() if self.returncode is None else self.returncode

    def terminate(self) -> None:
        with self._lock:
            if self.returncode is None:
                _check(self._api["TerminateJobObject"](self._job, 1), "TerminateJobObject")

    kill = terminate

    def _transfer(self, stream: Any, output_index: int | None, data: bytes | str | None) -> None:
        try:
            with stream:
                if output_index is not None:
                    self._output[output_index] = stream.read()
                elif data is not None:
                    stream.write(data)
        except Exception as exc:  # noqa: BLE001 - capture pipe I/O failure from background thread.
            if output_index is not None or not isinstance(exc, BrokenPipeError):
                self._io_error = exc

    def communicate(self, input: bytes | str | None = None, timeout: float | None = None) -> tuple[Any, Any]:
        if input is not None and self._workers is not None:
            raise ValueError("Cannot send input after communication has started")
        if self._workers is None:
            self._workers = []
            for stream, index in ((self.stdout, 0), (self.stderr, 1), (self.stdin, None)):
                if stream is not None and not stream.closed:
                    worker = threading.Thread(target=self._transfer, args=(stream, index, input), daemon=True)
                    worker.start()
                    self._workers.append(worker)
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            self.wait(timeout)
            for worker in self._workers:
                remaining = None if deadline is None else max(0, deadline - time.monotonic())
                worker.join(remaining)
                if worker.is_alive():
                    raise subprocess.TimeoutExpired(self.args, timeout)
        except subprocess.TimeoutExpired:
            raise subprocess.TimeoutExpired(self.args, timeout, *self._output) from None
        if self._io_error is not None:
            raise self._io_error
        return tuple(self._output)

    def __enter__(self) -> AppContainerProcess:  # noqa: PYI034
        return self

    def _close_streams(self) -> None:
        with contextlib.ExitStack() as streams:
            for stream in (self.stdin, self.stderr, self.stdout):
                if stream is not None:
                    streams.callback(stream.close)

    def __exit__(self, *exc_info: object) -> None:
        try:
            self._close_streams()
        finally:
            self.wait()

    def _cleanup(self) -> None:
        try:
            self.terminate()
            self.wait()
        finally:
            try:
                # Closing the job is the final kill path if terminate or wait failed.
                with self._lock:
                    self._resources.close()
            finally:
                self._close_streams()


class WindowsSandbox:
    """Resources for one prepared AppContainer launch."""

    def __init__(self, argv: list[str], policy: SandboxPolicy, executable_paths: Sequence[Path]) -> None:
        self._argv = argv
        self._policy = policy
        self._executable_paths = executable_paths
        # Each launch needs a different package SID, even for identical policies.
        identity = f"{policy.workspace_dir.resolve()}:{os.getpid()}:{_HOST_STARTED}:{next(_PROFILE_SEQUENCE)}"
        self.profile_name = f"DataForge.Sandbox.{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:20]}"
        self._process: AppContainerProcess | None = None
        self._used = False
        self._lock = threading.Lock()

    def cleanup(self) -> None:
        with self._lock:
            self._used = True
            if self._process is not None:
                process, self._process = self._process, None
                process._cleanup()

    def launch(self, **kwargs: Any) -> AppContainerProcess:
        with self._lock:
            if self._used:
                raise RuntimeError("This AppContainer launch has already been used or cleaned up")
            self._used = True
            try:
                self._process = self._launch(**kwargs)
                return self._process
            except (AttributeError, OSError, ValueError) as exc:
                raise RuntimeError(f"Windows AppContainer setup failed: {exc}") from exc

    def _launch(
        self, *, stdin: Any = None, stdout: Any = None, stderr: Any = None,
        cwd: str | os.PathLike[str] | None = None, env: Mapping[str, str] | None = None,
        text: bool = False, encoding: str | None = None, errors: str | None = None,
        universal_newlines: bool = False, bufsize: int = -1, creationflags: int = 0,
        start_new_session: bool = False, close_fds: bool = True,
    ) -> AppContainerProcess:
        if creationflags & ~CREATE_NO_WINDOW or start_new_session or not close_fds:
            raise RuntimeError("Unsupported Windows AppContainer process options")
        if not self._argv:
            raise RuntimeError("An AppContainer launch requires an executable")
        executable = shutil.which(self._argv[0])
        if executable is None:
            raise RuntimeError(f"AppContainer executable not found: {self._argv[0]}")
        launch_exe = Path(executable).resolve(strict=True)
        grants = _grant_paths(self._policy, (launch_exe, *self._executable_paths[1:]))
        venv_base = _venv_base_python(launch_exe)
        if venv_base is not None:
            application = str(venv_base)
            if "-I" not in self._argv[1:]:
                from .sandbox import sanitized_subprocess_env

                env_map = dict(sanitized_subprocess_env() if env is None else env)
                env_map.setdefault("__PYVENV_LAUNCHER__", str(launch_exe))
                env = env_map
        else:
            application = str(launch_exe)
        api = _load_win32()
        argv = [application, *self._argv[1:]]
        command = C.create_unicode_buffer(subprocess.list2cmdline(argv))
        environment = _environment(env)
        sid, capability_sid = PTR(), PTR()
        capabilities = None
        process_info = PROCESS_INFORMATION()

        with contextlib.ExitStack() as resources, contextlib.ExitStack() as streams:
            with contextlib.ExitStack() as setup:
                if self._policy.allow_network:
                    _check(api["ConvertStringSidToSidW"]("S-1-15-3-1", C.byref(capability_sid)), "ConvertStringSidToSidW")
                    setup.callback(_free, api, "LocalFree", capability_sid)
                    capabilities = (SID_AND_ATTRIBUTES * 1)(SID_AND_ATTRIBUTES(capability_sid, SE_GROUP_ENABLED))
                capability_count = 0 if capabilities is None else len(capabilities)
                result = api["CreateAppContainerProfile"](
                    self.profile_name, self.profile_name, "DataForge subprocess sandbox",
                    capabilities, capability_count, C.byref(sid),
                )
                existing = result & 0xFFFFFFFF == ERROR_ALREADY_EXISTS_HRESULT
                if not existing:
                    _hresult(result, "CreateAppContainerProfile")

                def delete_profile() -> None:
                    _hresult(api["DeleteAppContainerProfile"](self.profile_name), "DeleteAppContainerProfile")

                resources.callback(delete_profile)
                if existing:
                    _hresult(
                        api["DeriveAppContainerSidFromAppContainerName"](self.profile_name, C.byref(sid)),
                        "DeriveAppContainerSidFromAppContainerName",
                    )
                _check(sid, "AppContainer SID allocation")
                resources.callback(_free, api, "FreeSid", sid)

                for path, (mask, inheritance) in grants.items():
                    _acl(api, path, sid, mask, inheritance, rollback=resources)

                text_mode = bool(text or encoding or errors or universal_newlines)
                if text_mode:
                    encoding = encoding or ("utf-8" if sys.flags.utf8_mode else None)
                    if bufsize == 1:
                        bufsize = -1
                child_in, parent_in = _stdio(api, streams, setup, 0, stdin, bufsize, text_mode, encoding, errors)
                child_out, parent_out = _stdio(api, streams, setup, 1, stdout, bufsize, text_mode, encoding, errors)
                if stderr == subprocess.STDOUT:
                    child_err, parent_err = child_out, None
                else:
                    child_err, parent_err = _stdio(api, streams, setup, 2, stderr, bufsize, text_mode, encoding, errors)

                security = SECURITY_CAPABILITIES(sid, capabilities, capability_count, 0)
                std_handles = tuple(dict.fromkeys((child_in, child_out, child_err)))
                handle_list = (PTR * len(std_handles))(*std_handles)
                size = SIZE_T()
                result = api["InitializeProcThreadAttributeList"](None, 2, 0, C.byref(size))
                if result or not size.value or _last_error() != ERROR_INSUFFICIENT_BUFFER:
                    raise RuntimeError("InitializeProcThreadAttributeList failed to size the attribute list")
                attr_buffer = C.create_string_buffer(size.value)
                attributes = C.cast(attr_buffer, PTR)
                _check(
                    api["InitializeProcThreadAttributeList"](attributes, 2, 0, C.byref(size)),
                    "InitializeProcThreadAttributeList",
                )
                setup.callback(api["DeleteProcThreadAttributeList"], attributes)
                for attribute, value in (
                    (PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, security),
                    (PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handle_list),
                ):
                    _check(
                        api["UpdateProcThreadAttribute"](
                            attributes, 0, attribute, C.byref(value), C.sizeof(value), None, None,
                        ),
                        "UpdateProcThreadAttribute",
                    )
                startup = STARTUPINFOEXW()
                startup.StartupInfo.cb = C.sizeof(startup)
                startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES
                startup.StartupInfo.hStdInput = child_in
                startup.StartupInfo.hStdOutput = child_out
                startup.StartupInfo.hStdError = child_err
                startup.lpAttributeList = attributes
                flags = EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT
                _check(
                    api["CreateProcessW"](
                        application, command, None, None, True, flags | creationflags,
                        environment, os.fspath(cwd) if cwd is not None else str(Path(application).parent),
                        C.byref(startup), C.byref(process_info),
                    ),
                    "CreateProcessW",
                )
                resources.callback(_close_handle, api, process_info.hProcess)
                setup.callback(_close_handle, api, process_info.hThread)

                assigned = False

                def stop_unassigned() -> None:
                    if not assigned:
                        _check(api["TerminateProcess"](process_info.hProcess, 1), "TerminateProcess")
                        _wait_handle(api, process_info.hProcess, INFINITE)

                resources.callback(stop_unassigned)
                job = _check(api["CreateJobObjectW"](None, None), "CreateJobObjectW")
                resources.callback(_close_handle, api, job)
                limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                _check(
                    api["SetInformationJobObject"](
                        job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, C.byref(limits), C.sizeof(limits),
                    ),
                    "SetInformationJobObject",
                )
                _check(api["AssignProcessToJobObject"](job, process_info.hProcess), "AssignProcessToJobObject")
                assigned = True
                resources.callback(_stop_job, api, job)

                if api["ResumeThread"](process_info.hThread) != 1:
                    raise RuntimeError(f"ResumeThread failed (Win32 error {_last_error()})")
            process = AppContainerProcess(
                api, process_info, job, resources.pop_all(), argv, self.profile_name,
                (parent_in, parent_out, parent_err),
            )
            streams.pop_all()
            return process
