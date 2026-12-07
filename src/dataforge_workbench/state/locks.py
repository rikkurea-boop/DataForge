from __future__ import annotations

import errno
import hashlib
import os
import time
from pathlib import Path
from types import TracebackType
from typing import Self

from .repository import StateBusyError

try:
    import fcntl
except ImportError:  # pragma: no cover - exercised on non-POSIX hosts
    fcntl = None

try:
    import msvcrt
except ImportError:  # pragma: no cover - exercised on Windows hosts
    msvcrt = None


class RunLockBusyError(StateBusyError):
    """Another local process owns the requested run lock."""


def _is_msvcrt_busy(exc: OSError) -> bool:
    if isinstance(exc, (BlockingIOError, PermissionError)):
        return True
    return exc.errno in {
        errno.EACCES,
        errno.EAGAIN,
        getattr(errno, "EDEADLK", errno.EACCES),
        getattr(errno, "EDEADLOCK", errno.EACCES),
    }


class LocalFileLock:
    """Exclusive local advisory lock; never silently degrades to a no-op."""

    def __init__(self, path: str | Path, *, timeout: float = 0.0, poll_interval: float = 0.02):
        self.path = Path(path)
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._file = None

    def acquire(self) -> Self:
        if fcntl is None and msvcrt is None:
            raise StateBusyError(
                "unsupported-lock-backend: no supported local file lock backend available"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        file = self.path.open("a+b")
        if fcntl is None and msvcrt is not None:
            file.seek(0, os.SEEK_END)
            if file.tell() == 0:
                file.write(b"\x00")
                file.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                if fcntl is not None:
                    fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    assert msvcrt is not None
                    file.seek(0)
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                self._file = file
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    file.close()
                    raise RunLockBusyError(f"local lock is busy: {self.path.name}")
                time.sleep(self.poll_interval)
            except OSError as exc:
                if fcntl is None and msvcrt is not None and _is_msvcrt_busy(exc):
                    if time.monotonic() >= deadline:
                        file.close()
                        raise RunLockBusyError(f"local lock is busy: {self.path.name}")
                    time.sleep(self.poll_interval)
                    continue
                file.close()
                raise

    def release(self) -> None:
        if self._file is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
            elif msvcrt is not None:
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self._file.close()
            self._file = None

    def __enter__(self) -> Self:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


def _lock_path(lock_root: Path, prefix: str, identity: str) -> Path:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return lock_root / f"{prefix}-{digest}.lock"


def run_lock(lock_root: str | Path, run_id: str, *, timeout: float = 0.0) -> LocalFileLock:
    return LocalFileLock(_lock_path(Path(lock_root), "run", run_id), timeout=timeout)


def artifact_lock(
    lock_root: str | Path, artifact_id: str, *, timeout: float = 30.0
) -> LocalFileLock:
    return LocalFileLock(_lock_path(Path(lock_root), "artifact", artifact_id), timeout=timeout)


def source_lock(
    lock_root: str | Path, source_id: str, *, timeout: float = 30.0
) -> LocalFileLock:
    return LocalFileLock(_lock_path(Path(lock_root), "source", source_id), timeout=timeout)
