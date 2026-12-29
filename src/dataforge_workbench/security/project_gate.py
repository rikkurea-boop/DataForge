"""Pure-stdlib destination-time project gating and A-B-A isolation helpers (DF-123).

Reuses DF-121 project identity (`.dataforge/project.json`) rather than introducing
a competing project registry. All checks fail closed with structured codes:
- ``project_required``: no valid project selected, missing expected target, or unpersisted identity.
- ``project_mismatch``: expected project_id does not match the actual resolved workspace project_id.
- ``stale_session``: session/generation token captured at request start no longer matches.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dataforge_workbench.security.paths import (
    atomic_write_bytes,
    is_link_metadata,
    reject_link_ancestors,
)
from dataforge_workbench.state import (
    PROJECT_METADATA_DIR_NAME,
    LocalFileLock,
    ProjectIdentity,
    ProjectIdentityError,
    inspect_project_identity,
)

ProjectGateCode = Literal["project_required", "project_mismatch", "stale_session"]

MODEL_REFS_FILE_NAME = "model_refs.json"
MODEL_REFS_LOCK_NAME = "model_refs.lock"
MODEL_REFS_SCHEMA_VERSION = 1

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ProjectGateError(ValueError):
    """Structured fail-closed project target verification error."""

    def __init__(
        self,
        code: ProjectGateCode,
        message: str,
        *,
        expected_project_id: str | None = None,
        actual_project_id: str | None = None,
        expected_generation: int | None = None,
        actual_generation: int | None = None,
    ) -> None:
        self.code: ProjectGateCode = code
        self.diagnostic_code = "DF003" if code == "project_required" else "DF618"
        self.expected_project_id = expected_project_id
        self.actual_project_id = actual_project_id
        self.expected_generation = expected_generation
        self.actual_generation = actual_generation
        super().__init__(message)

    def to_wire_dict(self) -> dict[str, Any]:
        """Return a safe structured error payload without filesystem paths or secrets."""
        payload: dict[str, Any] = {
            "code": self.code,
            "diagnostic_code": self.diagnostic_code,
            "message": str(self),
        }
        if self.expected_project_id is not None:
            payload["expected_project_id"] = self.expected_project_id
        if self.actual_project_id is not None:
            payload["actual_project_id"] = self.actual_project_id
        if self.expected_generation is not None:
            payload["expected_generation"] = self.expected_generation
        if self.actual_generation is not None:
            payload["actual_generation"] = self.actual_generation
        return payload


@dataclass(frozen=True)
class SessionToken:
    """Immutable session scope captured when a project-scoped operation begins."""

    project_id: str
    generation: int


@dataclass(frozen=True)
class SharedModelRef:
    """Read-only reference to a shared base model without copying or mutation."""

    ref_id: str
    project_id: str
    model_path: str
    access: Literal["read_only"] = "read_only"
    shared: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "project_id": self.project_id,
            "model_path": self.model_path,
            "access": self.access,
            "shared": self.shared,
        }


def _normalize_optional_id(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _validate_safe_segment(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise ProjectGateError(
            "project_mismatch",
            f"Invalid {label} identifier",
        )
    return value


def _check_safe_workspace_dir(workspace: str | Path | None) -> Path:
    if workspace is None:
        raise ProjectGateError("project_required", "A valid project must be selected before this operation.")
    raw = str(workspace).strip()
    if not raw or "\x00" in raw:
        raise ProjectGateError("project_required", "A valid project must be selected before this operation.")
    root = Path(raw)
    if not root.is_absolute():
        raise ProjectGateError("project_required", "Project path must be absolute.")
    try:
        meta = root.lstat()
    except OSError:
        raise ProjectGateError("project_required", "Selected project directory does not exist.") from None
    if is_link_metadata(meta) or not root.is_dir():
        raise ProjectGateError("project_required", "Selected project path is not a valid directory.")
    try:
        reject_link_ancestors(root)
    except (OSError, ValueError):
        raise ProjectGateError("project_required", "Selected project path contains forbidden symlinks.") from None
    return root


def verify_project_target(
    workspace: str | Path | None,
    *,
    expected_project_id: str | None = None,
    require_expected: bool = False,
    expected_generation: int | None = None,
    actual_generation: int | None = None,
    require_persisted_identity: bool = False,
) -> ProjectIdentity:
    """Verify at execution/write time that the resolved workspace matches the authorized target."""
    if (
        expected_generation is not None
        and actual_generation is not None
        and expected_generation != actual_generation
    ):
        raise ProjectGateError(
            "stale_session",
            "Project session changed while the request was in flight.",
            expected_project_id=_normalize_optional_id(expected_project_id),
            expected_generation=expected_generation,
            actual_generation=actual_generation,
        )

    root = _check_safe_workspace_dir(workspace)
    norm_expected = _normalize_optional_id(expected_project_id)
    if require_expected and norm_expected is None:
        raise ProjectGateError(
            "project_required",
            "An explicit expected_project_id is required for this write operation.",
        )

    try:
        identity = inspect_project_identity(root)
    except ProjectIdentityError as exc:
        raise ProjectGateError(
            "project_required",
            f"Project identity could not be verified ({exc.code}).",
            expected_project_id=norm_expected,
        ) from None

    if identity is None:
        raise ProjectGateError(
            "project_required",
            "No initialized DataForge project found at the target location.",
            expected_project_id=norm_expected,
        )

    actual_pid = _normalize_optional_id(identity.project_id)
    if (require_persisted_identity or norm_expected is not None) and (not identity.persisted or actual_pid is None):
        if norm_expected is not None:
            raise ProjectGateError(
                "project_mismatch",
                "Target workspace does not have a persisted project_id matching the authorized target.",
                expected_project_id=norm_expected,
                actual_project_id=actual_pid,
            )
        raise ProjectGateError(
            "project_required",
            "Target workspace must have a persisted project identity.",
        )

    if norm_expected is not None and actual_pid != norm_expected:
        raise ProjectGateError(
            "project_mismatch",
            "Authorized project_id does not match the resolved target workspace.",
            expected_project_id=norm_expected,
            actual_project_id=actual_pid,
        )

    return identity


def assert_session_current(
    token: SessionToken,
    *,
    current_project_id: str | None,
    current_generation: int,
) -> None:
    """Fail closed if active project or generation changed since ``token`` was captured."""
    if current_generation != token.generation:
        raise ProjectGateError(
            "stale_session",
            "Session generation is stale; refusing to commit late result into another view.",
            expected_project_id=token.project_id,
            actual_project_id=_normalize_optional_id(current_project_id),
            expected_generation=token.generation,
            actual_generation=current_generation,
        )
    actual_pid = _normalize_optional_id(current_project_id)
    if actual_pid is None:
        raise ProjectGateError(
            "project_required",
            "No active project is currently selected.",
            expected_project_id=token.project_id,
            expected_generation=token.generation,
            actual_generation=current_generation,
        )
    if actual_pid != token.project_id:
        raise ProjectGateError(
            "project_mismatch",
            "Active project changed; refusing cross-project state mutation.",
            expected_project_id=token.project_id,
            actual_project_id=actual_pid,
            expected_generation=token.generation,
            actual_generation=current_generation,
        )


def resolve_shared_base_model_ref(
    workspace: str | Path | None,
    base_model_path: str | Path,
    *,
    expected_project_id: str,
    ref_id: str,
) -> SharedModelRef:
    """Resolve a read-only shared base model reference scoped to ``expected_project_id``.

    Never copies, downloads, or mutates the shared base model file.
    """
    identity = verify_project_target(
        workspace,
        expected_project_id=expected_project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    clean_ref_id = _validate_safe_segment(ref_id, "ref_id")
    model_path = Path(base_model_path)
    if not model_path.is_absolute() or ".." in model_path.parts:
        raise ProjectGateError("project_mismatch", "Shared base model path must be absolute and traversal-free.")
    try:
        meta = model_path.lstat()
    except OSError:
        raise ProjectGateError("project_mismatch", "Shared base model does not exist.") from None
    if is_link_metadata(meta) or not (model_path.is_file() or model_path.is_dir()):
        raise ProjectGateError("project_mismatch", "Shared base model path is not a regular file or directory.")
    reject_link_ancestors(model_path)
    return SharedModelRef(
        ref_id=clean_ref_id,
        project_id=identity.project_id,
        model_path=os.fspath(model_path.resolve(strict=True)),
        access="read_only",
        shared=True,
    )


def project_private_output_dir(
    workspace: str | Path | None,
    *,
    expected_project_id: str,
    run_id: str,
    create: bool = False,
) -> Path:
    """Return the project-private fine-tuned output path under ``workspace``."""
    identity = verify_project_target(
        workspace,
        expected_project_id=expected_project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    assert identity.project_id is not None
    root = Path(workspace).resolve(strict=True)  # type: ignore[arg-type]
    pid = _validate_safe_segment(identity.project_id, "project_id")
    clean_run_id = _validate_safe_segment(run_id, "run_id")
    output_dir = root / "studio" / "outputs" / pid / clean_run_id
    if create:
        output_dir.mkdir(parents=True, exist_ok=True)
        reject_link_ancestors(output_dir)
    return output_dir


def _refs_paths(workspace: Path) -> tuple[Path, Path]:
    meta_dir = workspace / PROJECT_METADATA_DIR_NAME
    return meta_dir / MODEL_REFS_FILE_NAME, meta_dir / MODEL_REFS_LOCK_NAME


def _read_model_refs_unlocked(refs_file: Path) -> list[dict[str, Any]]:
    if not refs_file.exists() and not refs_file.is_symlink():
        return []
    meta = refs_file.lstat()
    if is_link_metadata(meta) or not refs_file.is_file():
        raise ProjectGateError("project_mismatch", "Model reference index is not a regular file.")
    raw = json.loads(refs_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != MODEL_REFS_SCHEMA_VERSION:
        raise ProjectGateError("project_mismatch", "Model reference index is invalid.")
    refs = raw.get("refs")
    if not isinstance(refs, list):
        raise ProjectGateError("project_mismatch", "Model reference index is malformed.")
    return [item for item in refs if isinstance(item, dict)]


def _write_model_refs_unlocked(refs_file: Path, refs: list[dict[str, Any]]) -> None:
    refs_file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"schema_version": MODEL_REFS_SCHEMA_VERSION, "refs": refs},
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
    ).encode("utf-8")
    atomic_write_bytes(refs_file, payload)


def link_project_model_ref(
    workspace: str | Path | None,
    base_model_path: str | Path,
    *,
    expected_project_id: str,
    ref_id: str,
) -> SharedModelRef:
    """Register a read-only reference to a shared base model inside this project only."""
    ref = resolve_shared_base_model_ref(
        workspace,
        base_model_path,
        expected_project_id=expected_project_id,
        ref_id=ref_id,
    )
    root = Path(workspace).resolve(strict=True)  # type: ignore[arg-type]
    refs_file, lock_file = _refs_paths(root)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with LocalFileLock(lock_file, timeout=10):
        refs = [r for r in _read_model_refs_unlocked(refs_file) if r.get("ref_id") != ref.ref_id]
        refs.append(ref.to_dict())
        _write_model_refs_unlocked(refs_file, refs)
    return ref


def list_project_model_refs(
    workspace: str | Path | None,
    *,
    expected_project_id: str,
) -> list[dict[str, Any]]:
    """List read-only base model references belonging to ``expected_project_id``."""
    identity = verify_project_target(
        workspace,
        expected_project_id=expected_project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    root = Path(workspace).resolve(strict=True)  # type: ignore[arg-type]
    refs_file, _lock_file = _refs_paths(root)
    return [r for r in _read_model_refs_unlocked(refs_file) if r.get("project_id") == identity.project_id]


def unlink_project_model_ref(
    workspace: str | Path | None,
    *,
    expected_project_id: str,
    ref_id: str,
) -> bool:
    """Safely remove a model reference from this project ONLY.

    Never deletes or modifies the underlying shared base model or any other project.
    """
    identity = verify_project_target(
        workspace,
        expected_project_id=expected_project_id,
        require_expected=True,
        require_persisted_identity=True,
    )
    clean_ref_id = _validate_safe_segment(ref_id, "ref_id")
    root = Path(workspace).resolve(strict=True)  # type: ignore[arg-type]
    refs_file, lock_file = _refs_paths(root)
    if not refs_file.exists() and not refs_file.is_symlink():
        return False
    with LocalFileLock(lock_file, timeout=10):
        existing = _read_model_refs_unlocked(refs_file)
        remaining = [
            r
            for r in existing
            if not (r.get("ref_id") == clean_ref_id and r.get("project_id") == identity.project_id)
        ]
        if len(remaining) == len(existing):
            return False
        _write_model_refs_unlocked(refs_file, remaining)
        return True
