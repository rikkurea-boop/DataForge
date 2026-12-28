"""Portable validation and descriptor-pinned reads of untrusted file trees."""

import contextlib
import ctypes
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import unicodedata
from pathlib import Path, PurePosixPath, PureWindowsPath

_DEVICE = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", re.IGNORECASE)


def external_relative_path(name: str) -> PurePosixPath:
    normalized = name.replace("\\", "/")
    windows = PureWindowsPath(name)
    path = PurePosixPath(normalized)
    parts = normalized.rstrip("/").split("/")
    if (
        not normalized or any(char in ':<>"|?*' for char in normalized)
        or any(ord(char) < 32 or ord(char) == 127 for char in normalized)
        or windows.drive or windows.root or path.is_absolute()
        or any(part in {"", ".", ".."} or part.endswith((" ", ".")) or _DEVICE.match(part) for part in parts)
        or not path.parts
    ):
        raise ValueError("Unsafe external relative path")
    return path


def destination_key(name: str) -> str:
    """Detect names aliasing on case-insensitive / Unicode-normalizing filesystems."""
    return unicodedata.normalize("NFC", external_relative_path(name).as_posix()).casefold()


def contained_destination(root: Path, name: str) -> Path:
    relative = external_relative_path(name)
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("External path escapes destination")
    return target


def atomic_write_bytes(path: str | Path, data: bytes, *, mode: int | None = None) -> None:
    """Write bytes to a private sibling temp file, then atomically replace the target.

    The temporary name is unpredictable and created exclusively (mkstemp), so a
    pre-planted symlink or hard link in the destination directory can neither be
    followed nor clobbered. ``os.replace`` swaps the directory entry itself and
    never follows a symlink at the final path component.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: str | Path, text: str) -> None:
    """Atomically write UTF-8 text using :func:`atomic_write_bytes`."""
    atomic_write_bytes(path, text.encode("utf-8"))


def is_link_metadata(metadata: os.stat_result) -> bool:
    # Reparse points include junctions and name-surrogate links on Windows.
    return stat.S_ISLNK(metadata.st_mode) or bool(getattr(metadata, "st_file_attributes", 0) & 0x400)


def reject_link_ancestors(path: Path) -> None:
    for entry in (path.absolute(), *path.absolute().parents):
        if is_link_metadata(entry.lstat()):
            raise ValueError("Symlinks and reparse points are forbidden in artifact paths")


def regular_artifact_mode(metadata: os.stat_result) -> int:
    if is_link_metadata(metadata) or not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
        raise ValueError("Symlinks and special files are forbidden in artifacts")
    return metadata.st_mode


@contextlib.contextmanager
def open_artifact(path: Path, *, root_fd: int | None = None):
    """Open every component without following links; retain all ancestor descriptors."""
    if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        raise OSError("Descriptor-based artifact isolation is unavailable on this platform")
    path = Path(path)
    if root_fd is not None:
        parts = external_relative_path(path.as_posix()).parts
    else:
        path = path.absolute()
        parts = path.parts[1:]
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    # Linux O_PATH pins ancestors without requiring permission to list them.
    # Landlock still checks the real read open on the final artifact.
    ancestor_flags = getattr(os, "O_PATH", flags) | os.O_NOFOLLOW | os.O_DIRECTORY
    with contextlib.ExitStack() as stack:
        parent = (os.dup(root_fd) if root_fd is not None else
                  os.open(path.anchor, ancestor_flags if parts else flags | os.O_DIRECTORY))
        stack.callback(os.close, parent)
        regular_artifact_mode(os.fstat(parent))
        for index, part in enumerate(parts):
            fd = os.open(part, ancestor_flags if index < len(parts) - 1 else flags, dir_fd=parent)
            stack.callback(os.close, fd)
            regular_artifact_mode(os.fstat(fd))
            parent = fd
        yield parent


def snapshot_artifact_fd(fd: int, destination: Path | None) -> None:
    """Copy only from pinned handles into a caller-owned, private destination."""
    mode = regular_artifact_mode(os.fstat(fd))
    if stat.S_ISREG(mode):
        if destination is not None:
            with os.fdopen(os.dup(fd), "rb") as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
        return
    if destination is not None:
        destination.mkdir()
    names = set()
    with os.scandir(fd) as entries:
        for entry in entries:
            key = destination_key(entry.name)
            if key in names:
                raise ValueError("Duplicate normalized artifact destination")
            names.add(key)
            before = entry.stat(follow_symlinks=False)
            mode = regular_artifact_mode(before)
            flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
            if stat.S_ISDIR(mode):
                flags |= os.O_DIRECTORY
            child = os.open(entry.name, flags, dir_fd=fd)
            try:
                after = os.fstat(child)
                regular_artifact_mode(after)
                if (before.st_dev, before.st_ino, before.st_mode) != (after.st_dev, after.st_ino, after.st_mode):
                    raise ValueError("Artifact changed while opening")
                snapshot_artifact_fd(child, destination / entry.name if destination is not None else None)
            finally:
                os.close(child)


def _is_windows() -> bool:
    return os.name == "nt"


def snapshot_artifact(source: Path, destination: Path | None, *, directory: bool | None = None) -> None:
    """Validate a pinned artifact tree and, when requested, copy it to a private destination."""
    if _is_windows():
        _snapshot_windows_artifact(source, destination, directory=directory)
        return
    with open_artifact(source) as fd:
        _require_artifact_type(stat.S_ISDIR(os.fstat(fd).st_mode), directory)
        snapshot_artifact_fd(fd, destination)


def _require_artifact_type(is_directory: bool, expected: bool | None) -> None:
    if expected is not None and is_directory != expected:
        raise ValueError("Artifact must be a directory" if expected else "Artifact must be a regular file")


def _normalize_darwin_root_alias(path: Path) -> Path:
    # macOS owns these root aliases; normalize only these, never user links.
    if sys.platform == "darwin" and path.is_absolute() and len(path.parts) > 1 and path.parts[1] in {"var", "tmp", "etc"}:
        return Path("/private").joinpath(*path.parts[1:])
    return path


def validate_local_destination(path: str | Path) -> Path:
    """Validate an absolute local file destination without following links.

    Used by RPCs that accept an arbitrary local destination path (such as
    ``studio.colab.download_file``). Rejects relative paths, NUL bytes,
    traversal components, symlink/reparse-point ancestors, and existing
    non-regular targets. Returns the normalized path without resolving it.
    """
    raw = str(path)
    if not raw or "\x00" in raw or len(raw) > 4096:
        raise ValueError("destination must be a non-empty absolute path without NUL bytes")
    candidate = Path(raw)
    if not candidate.is_absolute():
        raise ValueError("destination must be an absolute path")
    if any(part in {"", ".", ".."} for part in candidate.parts[1:]):
        raise ValueError("destination must not contain traversal components")
    candidate = _normalize_darwin_root_alias(candidate)
    current = candidate
    first = True
    while True:
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            metadata = None
        if metadata is not None:
            if is_link_metadata(metadata):
                raise ValueError("destination must not contain symlinks or reparse points")
            if first and not stat.S_ISREG(metadata.st_mode):
                raise ValueError("destination must be a regular file path")
            if not first and not stat.S_ISDIR(metadata.st_mode):
                raise ValueError("destination parent must be a directory")
        if current == current.parent:
            break
        current = current.parent
        first = False
    return candidate


@contextlib.contextmanager
def pin_artifact_directory(path: Path):
    """Keep a directory anchored during a worker run and subsequent artifact collection."""
    if _is_windows():
        # Allow reading and creating files inside the pinned directory while still blocking delete/rename sharing.
        with _pin_windows_path(path, share_mode=3) as (_, directory, _, _):
            _require_artifact_type(directory, True)
            yield None  # Windows keeps the anchored pathname stable through Win32 sharing rules.
        return
    with open_artifact(_normalize_darwin_root_alias(Path(path))) as fd:
        _require_artifact_type(stat.S_ISDIR(os.fstat(fd).st_mode), True)
        yield fd


@contextlib.contextmanager
def _windows_artifact_handles(*, share_mode: int = 1):
    """Pin Windows paths without delete sharing."""
    from ctypes import wintypes

    default_share_mode = share_mode
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    info = kernel.GetFileInformationByHandle
    info.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    info.restype = wintypes.BOOL
    file_type = kernel.GetFileType
    file_type.argtypes = [wintypes.HANDLE]
    file_type.restype = wintypes.DWORD
    read = kernel.ReadFile
    read.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                     ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    read.restype = wintypes.BOOL
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL

    @contextlib.contextmanager
    def pin(path, *, share_mode: int | None = None):
        effective_share = default_share_mode if share_mode is None else share_mode
        if effective_share & 0x4:
            raise ValueError("FILE_SHARE_DELETE is forbidden in artifact handle pinning")
        invalid_handle = ctypes.c_void_p(-1).value
        handle = invalid_handle
        for attempt in range(5):
            # GENERIC_READ, caller-selected sharing (never FILE_SHARE_DELETE), OPEN_EXISTING, OPEN_REPARSE_POINT | BACKUP_SEMANTICS.
            handle = create(str(path), 0x80000000, effective_share, None, 3, 0x02200000, None)
            if handle != invalid_handle:
                break
            err = ctypes.get_last_error()
            if err != 32 or attempt == 4:
                if err in (2, 3):  # ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND
                    raise FileNotFoundError(err, "Cannot pin Windows artifact handle", str(path))
                raise OSError(f"Cannot pin Windows artifact handle (Win32 error {err})")
            time.sleep(0.01 * (attempt + 1))
        try:
            metadata = (wintypes.DWORD * 13)()
            if not info(handle, metadata) or file_type(handle) != 1:
                raise OSError("Cannot inspect Windows artifact handle")
            if metadata[0] & 0x400:
                raise ValueError("Symlinks and reparse points are forbidden in artifact paths")
            yield handle, bool(metadata[0] & 0x10)
        finally:
            close(handle)

    yield pin, read


@contextlib.contextmanager
def _pin_windows_path(path: Path, *, share_mode: int = 1, ancestor_share_mode: int | None = None):
    path = path.absolute()
    ancestor_share = (share_mode | 2) if ancestor_share_mode is None else ancestor_share_mode
    with _windows_artifact_handles(share_mode=share_mode) as (pin, read), contextlib.ExitStack() as stack:
        for ancestor in reversed(path.parents):
            _, directory = stack.enter_context(pin(ancestor, share_mode=ancestor_share))
            if not directory:
                raise ValueError("Artifact ancestor must be a directory")
        handle, directory = stack.enter_context(pin(path))
        yield handle, directory, pin, read


def open_artifact_file(path: Path):
    """Return a regular-file stream pinned without following any symlink/junction."""
    path = Path(path)
    if _is_windows():
        path = path.absolute()
        with _pin_windows_path(path, share_mode=3) as (_, directory, _, _):
            _require_artifact_type(directory, False)
            # The pinned ancestors and file cannot be renamed/replaced during open.
            return path.open("rb")
    with open_artifact(_normalize_darwin_root_alias(path)) as fd:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Artifact must be a regular file")
        return os.fdopen(os.dup(fd), "rb")


def _snapshot_windows_artifact(source: Path, destination: Path | None, *, directory: bool | None) -> None:
    """Pin Windows ancestors without delete/write sharing, then copy from handles."""
    from ctypes import wintypes

    def copy(handle, is_directory, path, output):
        if is_directory:
            if output is not None:
                output.mkdir()
            names = set()
            with os.scandir(path) as entries:
                for entry in entries:
                    key = destination_key(entry.name)
                    if key in names:
                        raise ValueError("Duplicate normalized artifact destination")
                    names.add(key)
                    with pin(path / entry.name) as (child, child_directory):
                        copy(child, child_directory, path / entry.name, output / entry.name if output is not None else None)
        elif output is not None:
            buffer = ctypes.create_string_buffer(1024 * 1024)
            count = wintypes.DWORD()
            with output.open("xb") as target:
                while True:
                    if not read(handle, buffer, len(buffer), ctypes.byref(count), None):
                        raise OSError("Cannot read pinned Windows artifact")
                    if not count.value:
                        break
                    target.write(buffer.raw[:count.value])

    source = source.absolute()
    with _pin_windows_path(source) as (handle, is_directory, pin, read):
        _require_artifact_type(is_directory, directory)
        copy(handle, is_directory, source, destination)


def artifact_tree_entries(root):
    # Inspect junctions before descending; pathlib.rglob may traverse them on Windows.
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in [*dirs, *files]:
            entry = Path(directory) / name
            yield entry
            if name in dirs and is_link_metadata(entry.lstat()):
                dirs.remove(name)
