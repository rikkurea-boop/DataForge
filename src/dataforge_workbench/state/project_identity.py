from __future__ import annotations

import errno
import json
import os
import re
import shutil
import stat
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from dataforge_workbench.security.paths import atomic_write_bytes, is_link_metadata

from .locks import LocalFileLock, RunLockBusyError
from .repository import StateError

PROJECT_SCHEMA_VERSION = 1
PROJECT_METADATA_DIR_NAME = ".dataforge"
PROJECT_METADATA_FILE_NAME = "project.json"
PROJECT_LOCK_FILE_NAME = "project.lock"
MAX_DISPLAY_NAME_LENGTH = 120
MAX_METADATA_BYTES = 64 * 1024
VALID_ORIGINS = frozenset({"created", "opened_legacy", "cloned"})
DuplicateAction = Literal["reattach", "fork_new_id"]

_SAFE_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{7,127}$")
_LEGACY_STATE_RELATIVE = Path("state") / "dataforge.sqlite"
_LEGACY_ARTIFACTS_RELATIVE = Path("artifacts")
_GRANT_METADATA_KEYS = frozenset(
    {
        "agent_grants",
        "grants",
        "tokens",
        "credentials",
        "auth",
        "secrets",
        "session_token",
    }
)


class ProjectIdentityError(StateError):
    """Structured project identity error with a safe DiagnosticCatalog mapping."""

    def __init__(self, code: str, message: str, *, diagnostic_code: str = "DF003") -> None:
        self.code = code
        self.diagnostic_code = diagnostic_code
        super().__init__(message)


@dataclass(frozen=True)
class ProjectIdentity:
    """Minimal stable identity for one DataForge project mapped 1:1 to a workspace."""

    project_id: str | None
    display_name: str
    schema_version: int
    created_at: str | None
    updated_at: str | None
    origin: str
    persisted: bool
    location_changed: bool = False
    reauth_required: bool = False
    duplicate_detected: bool = False

    def to_persisted_dict(self) -> dict[str, Any]:
        if not self.project_id:
            raise ProjectIdentityError(
                "PROJECT_METADATA_INVALID",
                "Cannot persist project identity without a project_id",
            )
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "display_name": self.display_name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "origin": self.origin,
        }

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "display_name": self.display_name,
            "schema_version": self.schema_version,
            "origin": self.origin,
            "has_identity": self.persisted,
            "location_changed": self.location_changed,
            "reauth_required": self.reauth_required,
            "duplicate_detected": self.duplicate_detected,
        }


@dataclass(frozen=True)
class KnownProjectLocation:
    """Caller-supplied known project registry entry for move/duplicate detection."""

    project_id: str
    workspace_path: str


@dataclass(frozen=True)
class ProjectConflict:
    """Describes a moved workspace or duplicated project_id across directories."""

    kind: Literal["moved", "duplicate_id"]
    project_id: str
    known_paths: tuple[str, ...]
    reauth_required: bool = True


@dataclass(frozen=True)
class DuplicateResolutionResult:
    """Outcome of resolving a duplicate project_id explicitly."""

    action: DuplicateAction
    identity: ProjectIdentity
    previous_project_id: str
    location_changed: bool
    reauth_required: bool
    grants_cleared: bool
    scrubbed_grants: tuple[str, ...] = ()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def project_metadata_dir(workspace: str | Path) -> Path:
    return Path(workspace) / PROJECT_METADATA_DIR_NAME


def project_metadata_path(workspace: str | Path) -> Path:
    return project_metadata_dir(workspace) / PROJECT_METADATA_FILE_NAME


def _project_lock_path(workspace: str | Path) -> Path:
    return project_metadata_dir(workspace) / PROJECT_LOCK_FILE_NAME


def _default_display_name(root: Path) -> str:
    raw = root.name.strip()
    cleaned = "".join(ch for ch in raw if ord(ch) >= 32 and ord(ch) != 127)
    cleaned = cleaned.replace("/", " ").replace("\\", " ").strip()
    if not cleaned or cleaned in {".", ".."}:
        return "workspace"
    return cleaned[:MAX_DISPLAY_NAME_LENGTH]


def validate_display_name(display_name: Any, *, allow_path_like: bool = False) -> str:
    """Validate a user-facing project display name.

    Display names are purely metadata labels and are never used as filesystem
    path segments. When ``allow_path_like`` is False (default for create/rename),
    path separators, traversal sequences, and Windows drive prefixes are rejected.
    """
    if not isinstance(display_name, str):
        raise ProjectIdentityError(
            "PROJECT_DISPLAY_NAME_INVALID",
            "Display name must be a string",
            diagnostic_code="DF618",
        )
    if "\x00" in display_name or any(ord(ch) < 32 or ord(ch) == 127 for ch in display_name):
        raise ProjectIdentityError(
            "PROJECT_DISPLAY_NAME_INVALID",
            "Display name must not contain control characters",
            diagnostic_code="DF618",
        )
    normalized = display_name.strip()
    if not normalized:
        raise ProjectIdentityError(
            "PROJECT_DISPLAY_NAME_INVALID",
            "Display name must not be empty",
            diagnostic_code="DF618",
        )
    if len(normalized) > MAX_DISPLAY_NAME_LENGTH:
        raise ProjectIdentityError(
            "PROJECT_DISPLAY_NAME_INVALID",
            f"Display name must be at most {MAX_DISPLAY_NAME_LENGTH} characters",
            diagnostic_code="DF618",
        )
    if not allow_path_like:
        if "/" in normalized or "\\" in normalized:
            raise ProjectIdentityError(
                "PROJECT_DISPLAY_NAME_INVALID",
                "Display name must not contain path separators",
                diagnostic_code="DF618",
            )
        if normalized in {".", ".."} or ".." in normalized:
            raise ProjectIdentityError(
                "PROJECT_DISPLAY_NAME_INVALID",
                "Display name must not contain traversal sequences",
                diagnostic_code="DF618",
            )
        win = PureWindowsPath(normalized)
        if win.drive or win.root:
            raise ProjectIdentityError(
                "PROJECT_DISPLAY_NAME_INVALID",
                "Display name must not look like a filesystem path",
                diagnostic_code="DF618",
            )
    return normalized


def _validate_project_id(value: Any) -> str:
    if not isinstance(value, str) or not _SAFE_PROJECT_ID_RE.fullmatch(value):
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            "Stored project_id is missing or invalid",
            diagnostic_code="DF003",
        )
    return value


def _validate_optional_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > 64:
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            "Stored timestamp is invalid",
            diagnostic_code="DF003",
        )
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            "Stored timestamp is not valid ISO-8601",
            diagnostic_code="DF003",
        ) from exc
    return value


def _normalize_darwin_alias(path: Path) -> Path:
    if (
        sys.platform == "darwin"
        and path.is_absolute()
        and len(path.parts) > 1
        and path.parts[1] in {"var", "tmp", "etc"}
    ):
        return Path("/private").joinpath(*path.parts[1:])
    return path


def _canonical_path_key(path: str | Path) -> str:
    candidate = _normalize_darwin_alias(Path(path).expanduser().absolute())
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        resolved = candidate
    return os.path.normcase(str(resolved))


def _translate_os_error(exc: OSError, *, write: bool = True) -> ProjectIdentityError:
    if isinstance(exc, PermissionError) or exc.errno in {
        errno.EACCES,
        errno.EPERM,
        errno.EROFS,
    }:
        return ProjectIdentityError(
            "PROJECT_PERMISSION_DENIED",
            "Permission denied accessing project metadata",
            diagnostic_code="DF002",
        )
    return ProjectIdentityError(
        "PROJECT_WRITE_FAILED" if write else "PROJECT_PATH_INVALID",
        "Failed to access project metadata on disk",
        diagnostic_code="DF002" if write else "DF003",
    )


def _validate_workspace_root(
    workspace: str | Path,
    *,
    require_absolute: bool = False,
    allow_missing: bool = False,
) -> Path | None:
    raw = str(workspace)
    if not raw or "\x00" in raw or len(raw) > 4096:
        raise ProjectIdentityError(
            "PROJECT_PATH_INVALID",
            "Workspace path is empty or invalid",
            diagnostic_code="DF618" if require_absolute else "DF003",
        )
    candidate = Path(raw)
    if require_absolute and (not candidate.is_absolute() or ".." in candidate.parts):
        raise ProjectIdentityError(
            "PROJECT_PATH_INVALID",
            "Workspace path must be absolute without traversal components",
            diagnostic_code="DF618",
        )
    if not candidate.is_absolute():
        candidate = candidate.expanduser().absolute()
    try:
        metadata = candidate.lstat()
    except FileNotFoundError:
        if allow_missing:
            return None
        raise ProjectIdentityError(
            "PROJECT_PATH_INVALID",
            "Workspace directory does not exist",
            diagnostic_code="DF003",
        ) from None
    except OSError as exc:
        raise _translate_os_error(exc, write=False) from exc
    if is_link_metadata(metadata):
        raise ProjectIdentityError(
            "PROJECT_SYMLINK_FORBIDDEN",
            "Workspace directory must not be a symlink or reparse point",
            diagnostic_code="DF003",
        )
    if not stat.S_ISDIR(metadata.st_mode):
        raise ProjectIdentityError(
            "PROJECT_PATH_INVALID",
            "Workspace path must be a directory",
            diagnostic_code="DF003",
        )
    return candidate


def _validate_internal_component(root: Path, relative: Path, *, expect_dir: bool | None) -> Path | None:
    """Validate an internal workspace component without following symlinks.

    Returns the path if it exists and passes validation, or None if missing.
    """
    component = root / relative
    try:
        resolved_root = root.resolve(strict=True)
    except OSError as exc:
        raise _translate_os_error(exc, write=False) from exc

    current = root
    for index, part in enumerate(relative.parts):
        current = current / part
        is_last = index == len(relative.parts) - 1
        try:
            meta = current.lstat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise _translate_os_error(exc, write=False) from exc
        if is_link_metadata(meta):
            raise ProjectIdentityError(
                "PROJECT_SYMLINK_FORBIDDEN",
                f"Workspace metadata component must not be a symlink: {relative.as_posix()}",
                diagnostic_code="DF003",
            )
        if not is_last:
            if not stat.S_ISDIR(meta.st_mode):
                raise ProjectIdentityError(
                    "PROJECT_METADATA_INVALID",
                    f"Workspace metadata parent is not a directory: {relative.as_posix()}",
                    diagnostic_code="DF003",
                )
        else:
            if expect_dir is True and not stat.S_ISDIR(meta.st_mode):
                raise ProjectIdentityError(
                    "PROJECT_METADATA_INVALID",
                    f"Expected directory at {relative.as_posix()}",
                    diagnostic_code="DF003",
                )
            if expect_dir is False and not stat.S_ISREG(meta.st_mode):
                raise ProjectIdentityError(
                    "PROJECT_METADATA_INVALID",
                    f"Expected regular file at {relative.as_posix()}",
                    diagnostic_code="DF003",
                )
        try:
            resolved_current = current.resolve(strict=True)
        except OSError as exc:
            raise _translate_os_error(exc, write=False) from exc
        if not resolved_current.is_relative_to(resolved_root):
            raise ProjectIdentityError(
                "PROJECT_SYMLINK_FORBIDDEN",
                f"Workspace metadata component escapes workspace root: {relative.as_posix()}",
                diagnostic_code="DF003",
            )
    return component


def _read_bytes_nofollow(path: Path, *, max_bytes: int = MAX_METADATA_BYTES) -> bytes:
    """Read a regular file without following symlinks and enforcing a size cap."""
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ProjectIdentityError(
                "PROJECT_SYMLINK_FORBIDDEN",
                "Project metadata file must not be a symlink",
                diagnostic_code="DF003",
            ) from exc
        raise _translate_os_error(exc, write=False) from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ProjectIdentityError(
                "PROJECT_METADATA_INVALID",
                "Project metadata path is not a regular file",
                diagnostic_code="DF003",
            )
        if info.st_size > max_bytes:
            raise ProjectIdentityError(
                "PROJECT_METADATA_INVALID",
                "Project metadata file exceeds maximum allowed size",
                diagnostic_code="DF003",
            )
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read(max_bytes + 1)
    except ProjectIdentityError:
        raise
    except OSError as exc:
        raise _translate_os_error(exc, write=False) from exc
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            "Project metadata file exceeds maximum allowed size",
            diagnostic_code="DF003",
        )
    return data


def _parse_metadata_bytes(data: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            "Project metadata file is not valid UTF-8 JSON",
            diagnostic_code="DF003",
        ) from exc
    if not isinstance(payload, dict):
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            "Project metadata must be a JSON object",
            diagnostic_code="DF003",
        )
    version = payload.get("schema_version")
    if type(version) is not int or version != PROJECT_SCHEMA_VERSION:
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            f"Unsupported project schema_version: {version!r}",
            diagnostic_code="DF003",
        )
    project_id = _validate_project_id(payload.get("project_id"))
    display_name = validate_display_name(payload.get("display_name"), allow_path_like=True)
    origin = payload.get("origin")
    if not isinstance(origin, str) or origin not in VALID_ORIGINS:
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            "Stored project origin is invalid",
            diagnostic_code="DF003",
        )
    created_at = _validate_optional_timestamp(payload.get("created_at"))
    updated_at = _validate_optional_timestamp(payload.get("updated_at"))
    return {
        "schema_version": version,
        "project_id": project_id,
        "display_name": display_name,
        "created_at": created_at,
        "updated_at": updated_at,
        "origin": origin,
    }


def _read_persisted_identity(root: Path) -> ProjectIdentity | None:
    _validate_internal_component(root, Path(PROJECT_METADATA_DIR_NAME), expect_dir=True)
    meta_path = _validate_internal_component(
        root,
        Path(PROJECT_METADATA_DIR_NAME) / PROJECT_METADATA_FILE_NAME,
        expect_dir=False,
    )
    if meta_path is None:
        return None
    parsed = _parse_metadata_bytes(_read_bytes_nofollow(meta_path))
    return ProjectIdentity(
        project_id=parsed["project_id"],
        display_name=parsed["display_name"],
        schema_version=parsed["schema_version"],
        created_at=parsed["created_at"],
        updated_at=parsed["updated_at"],
        origin=parsed["origin"],
        persisted=True,
    )


def _has_legacy_layout(root: Path) -> bool:
    state_db = _validate_internal_component(root, _LEGACY_STATE_RELATIVE, expect_dir=False)
    artifacts = _validate_internal_component(root, _LEGACY_ARTIFACTS_RELATIVE, expect_dir=True)
    return state_db is not None or artifacts is not None


def _evaluate_conflict(
    root: Path,
    project_id: str,
    known_projects: Sequence[KnownProjectLocation],
) -> ProjectConflict | None:
    if not known_projects:
        return None
    current_key = _canonical_path_key(root)
    same_id_entries = [entry for entry in known_projects if entry.project_id == project_id]
    if not same_id_entries:
        return None
    other_paths: list[str] = []
    for entry in same_id_entries:
        entry_key = _canonical_path_key(entry.workspace_path)
        if entry_key != current_key and entry.workspace_path not in other_paths:
            other_paths.append(entry.workspace_path)
    if not other_paths:
        return None

    # Check if any other known path still exists on disk carrying the same project_id.
    for other in other_paths:
        try:
            other_root = _validate_workspace_root(other, allow_missing=True)
            if other_root is None:
                continue
            other_identity = _read_persisted_identity(other_root)
        except ProjectIdentityError:
            continue
        if other_identity is not None and other_identity.project_id == project_id:
            return ProjectConflict(
                kind="duplicate_id",
                project_id=project_id,
                known_paths=tuple(other_paths),
                reauth_required=True,
            )

    return ProjectConflict(
        kind="moved",
        project_id=project_id,
        known_paths=tuple(other_paths),
        reauth_required=True,
    )


def _serialize_identity(identity: ProjectIdentity) -> bytes:
    return (
        json.dumps(identity.to_persisted_dict(), ensure_ascii=False, indent=2, sort_keys=False)
        + "\n"
    ).encode("utf-8")


def _write_identity_atomic(root: Path, identity: ProjectIdentity) -> None:
    _validate_internal_component(root, Path(PROJECT_METADATA_DIR_NAME), expect_dir=True)
    meta_path = project_metadata_path(root)
    try:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        _validate_internal_component(root, Path(PROJECT_METADATA_DIR_NAME), expect_dir=True)
        _validate_internal_component(
            root,
            Path(PROJECT_METADATA_DIR_NAME) / PROJECT_METADATA_FILE_NAME,
            expect_dir=False,
        )
        atomic_write_bytes(meta_path, _serialize_identity(identity), mode=0o600)
    except ProjectIdentityError:
        raise
    except OSError as exc:
        raise _translate_os_error(exc, write=True) from exc


def _acquire_project_lock(root: Path, *, timeout: float = 5.0) -> LocalFileLock:
    _validate_internal_component(root, Path(PROJECT_METADATA_DIR_NAME), expect_dir=True)
    _validate_internal_component(
        root,
        Path(PROJECT_METADATA_DIR_NAME) / PROJECT_LOCK_FILE_NAME,
        expect_dir=False,
    )
    lock = LocalFileLock(_project_lock_path(root), timeout=timeout)
    try:
        return lock.acquire()
    except RunLockBusyError as exc:
        raise ProjectIdentityError(
            "PROJECT_LOCK_BUSY",
            "Another operation is currently updating this project identity",
            diagnostic_code="DF629",
        ) from exc
    except OSError as exc:
        raise _translate_os_error(exc, write=True) from exc


def _remove_created_entries(root: Path, pre_existing: set[str]) -> None:
    """Best-effort cleanup of entries created inside a previously empty workspace."""
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.name in pre_existing:
            continue
        try:
            meta = entry.lstat()
            if stat.S_ISDIR(meta.st_mode) and not is_link_metadata(meta):
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
        except OSError:
            continue


def _verify_dir_writable(root: Path) -> None:
    probe_name = f".dataforge-write-probe-{uuid.uuid4().hex}.tmp"
    probe_path = root / probe_name
    try:
        fd = os.open(
            str(probe_path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        os.close(fd)
    except OSError as exc:
        raise _translate_os_error(exc, write=True) from exc
    finally:
        try:
            probe_path.unlink(missing_ok=True)
        except OSError:
            pass


def inspect_project_identity(
    workspace: str | Path,
    *,
    known_projects: Sequence[KnownProjectLocation] = (),
    require_absolute: bool = False,
) -> ProjectIdentity | None:
    """Read-only inspection of a workspace's project identity.

    Writes NOTHING to disk (never creates directories, lock files, or metadata).
    For legacy 1.4.x workspaces without ``.dataforge/project.json``, returns an
    unpersisted descriptor with ``project_id=None`` and ``origin='opened_legacy'``.
    """
    root = _validate_workspace_root(
        workspace,
        require_absolute=require_absolute,
        allow_missing=True,
    )
    if root is None:
        return None
    persisted = _read_persisted_identity(root)
    if persisted is not None:
        conflict = _evaluate_conflict(root, persisted.project_id or "", known_projects)
        if conflict is not None:
            return ProjectIdentity(
                project_id=persisted.project_id,
                display_name=persisted.display_name,
                schema_version=persisted.schema_version,
                created_at=persisted.created_at,
                updated_at=persisted.updated_at,
                origin=persisted.origin,
                persisted=True,
                location_changed=True,
                reauth_required=True,
                duplicate_detected=(conflict.kind == "duplicate_id"),
            )
        return persisted
    if not _has_legacy_layout(root):
        return None
    return ProjectIdentity(
        project_id=None,
        display_name=_default_display_name(root),
        schema_version=PROJECT_SCHEMA_VERSION,
        created_at=None,
        updated_at=None,
        origin="opened_legacy",
        persisted=False,
    )


def detect_project_conflict(
    workspace: str | Path,
    *,
    known_projects: Sequence[KnownProjectLocation] = (),
    require_absolute: bool = False,
) -> ProjectConflict | None:
    """Read-only check for moved workspace or duplicate project_id conflict."""
    root = _validate_workspace_root(
        workspace,
        require_absolute=require_absolute,
        allow_missing=True,
    )
    if root is None:
        return None
    persisted = _read_persisted_identity(root)
    if persisted is None or not persisted.project_id:
        return None
    return _evaluate_conflict(root, persisted.project_id, known_projects)


def ensure_project_identity(
    workspace: str | Path,
    *,
    display_name: str | None = None,
    origin: str = "opened_legacy",
    known_projects: Sequence[KnownProjectLocation] = (),
    require_absolute: bool = False,
    allow_uninitialized: bool = False,
    lock_timeout: float = 5.0,
) -> ProjectIdentity:
    """Persist minimal project identity if absent; preserve existing identity untouched.

    Serialized with an exclusive local file lock so concurrent opens never mint
    conflicting ``project_id`` values. Raises ``PROJECT_DUPLICATE_ID`` when
    ``known_projects`` shows another live directory with the same ``project_id``.
    """
    if origin not in VALID_ORIGINS:
        raise ProjectIdentityError(
            "PROJECT_METADATA_INVALID",
            f"Invalid project origin: {origin!r}",
            diagnostic_code="DF618",
        )
    validated_name = validate_display_name(display_name) if display_name is not None else None
    root = _validate_workspace_root(workspace, require_absolute=require_absolute)
    assert root is not None

    if not allow_uninitialized and not _has_legacy_layout(root):
        existing = _read_persisted_identity(root)
        if existing is None:
            raise ProjectIdentityError(
                "PROJECT_PATH_INVALID",
                "Workspace is not initialized",
                diagnostic_code="DF003",
            )

    lock = _acquire_project_lock(root, timeout=lock_timeout)
    try:
        existing = _read_persisted_identity(root)
        if existing is not None:
            conflict = _evaluate_conflict(root, existing.project_id or "", known_projects)
            if conflict is not None:
                if conflict.kind == "duplicate_id":
                    raise ProjectIdentityError(
                        "PROJECT_DUPLICATE_ID",
                        "Duplicate project_id detected across multiple workspace directories",
                        diagnostic_code="DF618",
                    )
                return ProjectIdentity(
                    project_id=existing.project_id,
                    display_name=existing.display_name,
                    schema_version=existing.schema_version,
                    created_at=existing.created_at,
                    updated_at=existing.updated_at,
                    origin=existing.origin,
                    persisted=True,
                    location_changed=True,
                    reauth_required=True,
                )
            return existing

        now = _utc_now()
        identity = ProjectIdentity(
            project_id=str(uuid.uuid4()),
            display_name=validated_name or _default_display_name(root),
            schema_version=PROJECT_SCHEMA_VERSION,
            created_at=now,
            updated_at=now,
            origin=origin,
            persisted=True,
        )
        _write_identity_atomic(root, identity)
        return identity
    finally:
        lock.release()


def create_project(
    workspace: str | Path,
    *,
    display_name: str | None = None,
    initializer: Callable[[Path], Any] | None = None,
    require_absolute: bool = False,
) -> ProjectIdentity:
    """Create a new DataForge project inside an existing empty directory.

    Rejects non-empty directories, symlinks, invalid display names, and
    unwritable paths. Rolls back any files created during a failed or cancelled
    creation attempt so no bogus project metadata remains on disk.
    """
    validated_name = validate_display_name(display_name) if display_name is not None else None
    root = _validate_workspace_root(workspace, require_absolute=require_absolute)
    assert root is not None

    try:
        existing_entries = {entry.name for entry in root.iterdir()}
    except OSError as exc:
        raise _translate_os_error(exc, write=False) from exc
    if existing_entries:
        raise ProjectIdentityError(
            "PROJECT_DIR_NOT_EMPTY",
            "Target directory must be empty to create a new project",
            diagnostic_code="DF003",
        )

    _verify_dir_writable(root)
    resolved_name = validated_name or _default_display_name(root)

    try:
        if initializer is not None:
            initializer(root)
        now = _utc_now()
        identity = ProjectIdentity(
            project_id=str(uuid.uuid4()),
            display_name=resolved_name,
            schema_version=PROJECT_SCHEMA_VERSION,
            created_at=now,
            updated_at=now,
            origin="created",
            persisted=True,
        )
        _write_identity_atomic(root, identity)
        return identity
    except BaseException:
        _remove_created_entries(root, existing_entries)
        raise


def rename_project(
    workspace: str | Path,
    display_name: str,
    *,
    require_absolute: bool = False,
    lock_timeout: float = 5.0,
) -> ProjectIdentity:
    """Rename a project's display_name without renaming its folder or changing project_id."""
    new_name = validate_display_name(display_name)
    root = _validate_workspace_root(workspace, require_absolute=require_absolute)
    assert root is not None

    lock = _acquire_project_lock(root, timeout=lock_timeout)
    try:
        existing = _read_persisted_identity(root)
        if existing is None or not existing.project_id:
            raise ProjectIdentityError(
                "PROJECT_METADATA_INVALID",
                "Project identity has not been persisted yet",
                diagnostic_code="DF003",
            )
        updated = ProjectIdentity(
            project_id=existing.project_id,
            display_name=new_name,
            schema_version=existing.schema_version,
            created_at=existing.created_at,
            updated_at=_utc_now(),
            origin=existing.origin,
            persisted=True,
        )
        _write_identity_atomic(root, updated)
        return updated
    finally:
        lock.release()


def resolve_duplicate_project_id(
    workspace: str | Path,
    *,
    action: DuplicateAction | None,
    known_projects: Sequence[KnownProjectLocation] = (),
    display_name: str | None = None,
    existing_grants: Mapping[str, Any] | Sequence[str] | None = None,
    require_absolute: bool = False,
    lock_timeout: float = 5.0,
) -> DuplicateResolutionResult:
    """Resolve a duplicated ``project_id`` using an explicit caller choice.

    - ``"reattach"`` keeps ``project_id`` and flags ``location_changed=True``,
      ``reauth_required=True``, and ``grants_cleared=True`` so callers detach
      the old location and re-verify agent credentials/grants.
    - ``"fork_new_id"`` atomically writes a brand-new ``project_id`` with
      ``origin="cloned"``, strips any unexpected grant/token fields from
      ``project.json``, and never reuses existing agent grants or tokens.
    """
    if action not in {"reattach", "fork_new_id"}:
        raise ProjectIdentityError(
            "PROJECT_DUPLICATE_ID",
            "Explicit choice 'reattach' or 'fork_new_id' is required for duplicate project_id",
            diagnostic_code="DF618",
        )
    validated_name = validate_display_name(display_name) if display_name is not None else None
    root = _validate_workspace_root(workspace, require_absolute=require_absolute)
    assert root is not None

    scrubbed: tuple[str, ...]
    if isinstance(existing_grants, Mapping):
        scrubbed = tuple(sorted(str(k) for k in existing_grants))
    elif existing_grants is not None:
        scrubbed = tuple(sorted(str(item) for item in existing_grants))
    else:
        scrubbed = ()

    lock = _acquire_project_lock(root, timeout=lock_timeout)
    try:
        meta_path = _validate_internal_component(
            root,
            Path(PROJECT_METADATA_DIR_NAME) / PROJECT_METADATA_FILE_NAME,
            expect_dir=False,
        )
        if meta_path is None:
            raise ProjectIdentityError(
                "PROJECT_METADATA_INVALID",
                "Project identity metadata not found",
                diagnostic_code="DF003",
            )
        raw_bytes = _read_bytes_nofollow(meta_path)
        parsed = _parse_metadata_bytes(raw_bytes)
        old_id = parsed["project_id"]

        # Detect any extra grant/token fields if present in raw metadata JSON.
        try:
            raw_obj = json.loads(raw_bytes.decode("utf-8"))
        except Exception:  # noqa: BLE001
            raw_obj = {}
        raw_grant_keys = tuple(sorted(k for k in raw_obj if k in _GRANT_METADATA_KEYS))
        all_scrubbed = tuple(sorted(set(scrubbed) | set(raw_grant_keys)))

        conflict = _evaluate_conflict(root, old_id, known_projects)
        if action == "reattach":
            identity = ProjectIdentity(
                project_id=old_id,
                display_name=validated_name or parsed["display_name"],
                schema_version=parsed["schema_version"],
                created_at=parsed["created_at"],
                updated_at=parsed["updated_at"],
                origin=parsed["origin"],
                persisted=True,
                location_changed=(conflict is not None),
                reauth_required=True,
                duplicate_detected=False,
            )
            return DuplicateResolutionResult(
                action="reattach",
                identity=identity,
                previous_project_id=old_id,
                location_changed=(conflict is not None),
                reauth_required=True,
                grants_cleared=True,
                scrubbed_grants=all_scrubbed,
            )

        now = _utc_now()
        forked = ProjectIdentity(
            project_id=str(uuid.uuid4()),
            display_name=validated_name or parsed["display_name"],
            schema_version=PROJECT_SCHEMA_VERSION,
            created_at=now,
            updated_at=now,
            origin="cloned",
            persisted=True,
            location_changed=True,
            reauth_required=True,
            duplicate_detected=False,
        )
        _write_identity_atomic(root, forked)
        return DuplicateResolutionResult(
            action="fork_new_id",
            identity=forked,
            previous_project_id=old_id,
            location_changed=True,
            reauth_required=True,
            grants_cleared=True,
            scrubbed_grants=all_scrubbed,
        )
    finally:
        lock.release()
