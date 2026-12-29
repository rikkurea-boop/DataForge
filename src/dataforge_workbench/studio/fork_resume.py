"""Fail-closed binding between DF-148 Fork checkpoints and training resume contracts (DF-149).

Reuses ``resume_contract`` for local checkpoint manifest verification, ``ModelGitStore`` for
project-scoped immutable checkpoints and idempotent branch updates, and ``LocalFileLock`` for
exclusive per-branch execution locking. Never creates a competing checkpoint store.
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from dataforge_workbench.labs.model_git import (
    CheckpointIntegrityError,
    HeadConflictError,
    ModelGitStore,
    ProjectScopeError,
)
from dataforge_workbench.security.paths import open_artifact_file, reject_link_ancestors
from dataforge_workbench.state.locks import LocalFileLock, RunLockBusyError

from .checkpoint_manifest import CHECKPOINT_MANIFEST_FILENAME
from .models import StudioError, _workspace_dir
from .resume_contract import (
    ResumeDecision,
    ResumeExpectation,
    resolve_resume_decision,
)

ForkRunMode = Literal["resume_run", "new_run_from_weights"]
VALID_FORK_RUN_MODES: tuple[str, ...] = ("resume_run", "new_run_from_weights")

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_OP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_MAX_RESUMABLE_JSON_BYTES = 16 * 1024 * 1024
_MAX_BRANCH_NAME_LEN = 128
_UNSET: Any = object()


class ForkResumeError(StudioError):
    """Structured fail-closed error for DF-149 fork training resume and isolation guards."""

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        code: str = "DF618",
        suggested_mode: ForkRunMode | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message)
        self.reason = reason
        self.suggested_mode = suggested_mode
        self.details: dict[str, Any] = dict(details or {})


@dataclass(frozen=True)
class AccessGrant:
    """Scoped authorization grant checked at dispatch, finalization, and context scoping."""

    principal_id: str
    project_id: str
    scopes: frozenset[str] = frozenset()
    expires_at: datetime | str | None = None
    allowed_branches: frozenset[str] | None = None


@dataclass(frozen=True)
class BoundExecutionTarget:
    """Immutable execution target bound at dispatch time for a fork training operation."""

    project_id: str
    branch_id: str
    branch_name: str
    source_checkpoint_id: str
    expected_head_checkpoint_id: str | None
    operation_id: str
    run_id: str
    mode: ForkRunMode
    output_dir: str
    parent_run_id: str | None
    parent_output_dir: str | None
    expected_start_step: int | None
    base_model_id: str
    base_model_sha256: str
    dataset_sha256: str
    resumable_state_sha256: str | None
    resume_decision: ResumeDecision | None
    lock_path: str
    bound_at: str


@dataclass
class ForkDispatchSession:
    """Active locked execution session pairing a bound target with its exclusive branch lock."""

    target: BoundExecutionTarget
    _lock: LocalFileLock
    _store: ModelGitStore
    _closed: bool = False

    def finalize(self, **kwargs: Any) -> dict[str, Any]:
        """Finalize the bound run while holding its exclusive branch lock."""
        if self._closed:
            raise ForkResumeError("branch_busy", "Fork dispatch session is already closed")
        return finalize_fork_training(self._store, self.target, _lock_held=True, **kwargs)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lock.release()


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def _parse_iso_utc(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return _utc_now(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expires_at must be a datetime or ISO-8601 string")
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    return _utc_now(parsed)


def _normalize_sha256_hex(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise ForkResumeError("invalid_digest", f"{label} must be a SHA-256 string")
    norm = value.strip().lower().removeprefix("sha256:")
    if not _SHA256_HEX_RE.fullmatch(norm):
        raise ForkResumeError("invalid_digest", f"Invalid {label}: expected 64-character hex SHA-256")
    return norm


def _validate_operation_id(operation_id: str) -> str:
    if not isinstance(operation_id, str) or not _SAFE_OP_ID_RE.fullmatch(operation_id.strip()):
        raise ForkResumeError("invalid_operation_id", f"Invalid operation_id: {operation_id!r}")
    return operation_id.strip()


def _validate_mode(mode: str) -> ForkRunMode:
    if mode not in VALID_FORK_RUN_MODES:
        raise ForkResumeError(
            "invalid_mode",
            f"Unsupported fork run mode {mode!r}; expected one of {VALID_FORK_RUN_MODES}",
        )
    return mode  # type: ignore[return-value]


def _resolve_safe_output_dir(raw_path: str | Path) -> Path:
    try:
        resolved = _workspace_dir(raw_path)
        if resolved.is_symlink():
            raise ValueError(f"Output directory must not be a symlink: {resolved}")
        reject_link_ancestors(_nearest_existing_dir(resolved))
    except (OSError, ValueError) as exc:
        raise ForkResumeError("unsafe_output_dir", f"Unsafe output_dir: {exc}") from exc
    return resolved


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def _verify_access_grant(
    grant: AccessGrant | None,
    *,
    project_id: str,
    branch_name: str,
    required_scope: str,
    now: datetime | None = None,
) -> AccessGrant:
    if grant is None:
        raise ForkResumeError(
            "permission_denied",
            f"Missing access grant for scope '{required_scope}' on project '{project_id}'",
        )
    if not isinstance(grant, AccessGrant) or not grant.principal_id.strip():
        raise ForkResumeError("permission_denied", "Invalid access grant principal")
    if grant.project_id != project_id:
        raise ForkResumeError(
            "project_scope_violation",
            f"Access grant is scoped to project '{grant.project_id}', not '{project_id}'",
            details={"grant_project_id": grant.project_id, "target_project_id": project_id},
        )
    if grant.expires_at is not None:
        try:
            expiry = _parse_iso_utc(grant.expires_at)
        except ValueError as exc:
            raise ForkResumeError("permission_denied", f"Invalid access grant expiration: {exc}") from exc
        current = _utc_now(now)
        if expiry <= current:
            raise ForkResumeError(
                "permission_expired",
                f"Access grant for '{grant.principal_id}' expired at {expiry.isoformat()}",
                details={"expires_at": expiry.isoformat(), "checked_at": current.isoformat()},
            )
    if "*" not in grant.scopes and required_scope not in grant.scopes:
        raise ForkResumeError(
            "permission_denied",
            f"Principal '{grant.principal_id}' lacks required scope '{required_scope}'",
            details={"required_scope": required_scope, "granted_scopes": sorted(grant.scopes)},
        )
    if grant.allowed_branches is not None and branch_name not in grant.allowed_branches:
        raise ForkResumeError(
            "permission_denied",
            f"Principal '{grant.principal_id}' is not authorized for branch '{branch_name}'",
            details={"branch_name": branch_name},
        )
    return grant


def _nearest_existing_dir(path: Path) -> Path:
    current = path
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def check_disk_space(
    target_dir: str | Path,
    *,
    required_bytes: int,
    disk_free_bytes: int | None = None,
) -> int:
    """Fail closed when available disk space is below ``required_bytes``."""
    if isinstance(required_bytes, bool) or not isinstance(required_bytes, int) or required_bytes < 0:
        raise ForkResumeError("invalid_argument", "required_bytes must be a non-negative integer")
    if disk_free_bytes is not None:
        if isinstance(disk_free_bytes, bool) or not isinstance(disk_free_bytes, int) or disk_free_bytes < 0:
            raise ForkResumeError("invalid_argument", "disk_free_bytes must be a non-negative integer")
        free_bytes = disk_free_bytes
    else:
        probe = _nearest_existing_dir(Path(target_dir))
        try:
            free_bytes = int(shutil.disk_usage(probe).free)
        except OSError as exc:
            raise ForkResumeError(
                "insufficient_disk_space",
                f"Unable to determine free disk space for '{probe}': {exc}",
            ) from exc
    if free_bytes < required_bytes:
        raise ForkResumeError(
            "insufficient_disk_space",
            f"Insufficient disk space: need {required_bytes} bytes, only {free_bytes} bytes free",
            details={"required_bytes": required_bytes, "free_bytes": free_bytes},
        )
    return free_bytes


def _branch_lock_path(store: ModelGitStore, lock_root: Path | None, project_id: str, branch_id: str) -> Path:
    root = Path(lock_root) if lock_root is not None else store.db_path.parent / ".fork_locks"
    safe_key = f"{project_id}__{branch_id}"
    return root / f"branch-{safe_key}.lock"


def _acquire_branch_lock(
    store: ModelGitStore,
    lock_root: Path | None,
    project_id: str,
    branch_id: str,
    *,
    timeout: float = 0.0,
) -> LocalFileLock:
    lock_path = _branch_lock_path(store, lock_root, project_id, branch_id)
    lock = LocalFileLock(lock_path, timeout=timeout)
    try:
        return lock.acquire()
    except RunLockBusyError as exc:
        raise ForkResumeError(
            "branch_busy",
            f"Branch '{branch_id}' in project '{project_id}' already has an active run lock",
            details={"project_id": project_id, "branch_id": branch_id, "lock_path": str(lock_path)},
        ) from exc


@contextmanager
def _hold_branch_lock(
    store: ModelGitStore,
    lock_root: Path | None,
    project_id: str,
    branch_id: str,
    *,
    timeout: float = 0.0,
) -> Iterator[LocalFileLock]:
    lock = _acquire_branch_lock(store, lock_root, project_id, branch_id, timeout=timeout)
    try:
        yield lock
    finally:
        lock.release()


def _resolve_blob_or_external_path(store: ModelGitStore, ref: Mapping[str, Any]) -> Path | None:
    storage = ref.get("storage")
    if storage == "managed_blob" or ref.get("blob_digest"):
        digest = str(ref.get("blob_digest") or ref.get("sha256") or "").lower()
        if _SHA256_HEX_RE.fullmatch(digest):
            _, blob_path = store._blob_path(digest)
            return blob_path
    elif storage == "external_ref" and ref.get("ref"):
        return Path(str(ref["ref"]))
    return None


def _inspect_resumable_state(store: ModelGitStore, ckpt: Mapping[str, Any]) -> dict[str, Any]:
    ref = ckpt.get("resumable_state_ref")
    if not isinstance(ref, Mapping):
        return {
            "present": False,
            "step": None,
            "has_optimizer_state": False,
            "has_scheduler_state": None,
            "has_data_progress": None,
            "sha256": None,
        }

    step: int | None = None
    raw_step = ref.get("step")
    if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step >= 0:
        step = raw_step

    def _opt_bool(mapping: Mapping[str, Any], flag_key: str, *obj_keys: str) -> bool | None:
        if flag_key in mapping and isinstance(mapping[flag_key], bool):
            return mapping[flag_key]
        for key in obj_keys:
            if key in mapping:
                return mapping[key] is not None
        return None

    has_opt = _opt_bool(ref, "has_optimizer_state", "optimizer_state", "optimizer")
    has_sched = _opt_bool(ref, "has_scheduler_state", "scheduler_state", "scheduler")
    has_data = _opt_bool(ref, "has_data_progress", "data_progress", "data_state")

    blob_path = _resolve_blob_or_external_path(store, ref)
    if blob_path is not None and blob_path.is_file():
        size = blob_path.stat().st_size
        if 0 < size <= _MAX_RESUMABLE_JSON_BYTES:
            try:
                with open_artifact_file(blob_path) as handle:
                    prefix = handle.read(64)
                    if prefix.lstrip().startswith(b"{"):
                        handle.seek(0)
                        payload = json.load(handle)
                        if isinstance(payload, Mapping):
                            if step is None:
                                p_step = payload.get("step")
                                if isinstance(p_step, int) and not isinstance(p_step, bool) and p_step >= 0:
                                    step = p_step
                            p_opt = _opt_bool(payload, "has_optimizer_state", "optimizer_state", "optimizer")
                            if p_opt is not None:
                                has_opt = p_opt
                            elif has_opt is None and any(
                                k in payload
                                for k in (
                                    "step",
                                    "scheduler_state",
                                    "scheduler",
                                    "has_scheduler_state",
                                    "data_progress",
                                    "data_state",
                                    "has_data_progress",
                                )
                            ):
                                has_opt = False
                            p_sched = _opt_bool(payload, "has_scheduler_state", "scheduler_state", "scheduler")
                            if p_sched is not None:
                                has_sched = p_sched
                            p_data = _opt_bool(payload, "has_data_progress", "data_progress", "data_state")
                            if p_data is not None:
                                has_data = p_data
            except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
                # Non-JSON binary state blobs are verified via SHA-256 in verify_checkpoint_integrity.
                pass

    return {
        "present": True,
        "step": step,
        "has_optimizer_state": True if has_opt is None else has_opt,
        "has_scheduler_state": has_sched,
        "has_data_progress": has_data,
        "sha256": str(ref.get("sha256") or "") or None,
    }


def _collect_parent_output_dirs(ckpt: Mapping[str, Any], parent_output_dir: str | Path | None) -> list[Path]:
    dirs: list[Path] = []
    if parent_output_dir is not None:
        dirs.append(_resolve_safe_output_dir(parent_output_dir))
    for container_key in ("environment", "config"):
        container = ckpt.get(container_key)
        if isinstance(container, Mapping):
            raw_dir = container.get("output_dir")
            if isinstance(raw_dir, str) and raw_dir.strip():
                with_dir = Path(raw_dir).absolute()
                dirs.append(with_dir)
    return dirs


def _derive_resume_expectation(
    *,
    checkpoint_dir: Path,
    base_expectation: ResumeExpectation | None,
    expected_base_model: str | None,
    expected_dataset_sha256: str | None,
) -> ResumeExpectation:
    has_manifest = (checkpoint_dir / CHECKPOINT_MANIFEST_FILENAME).is_file()
    if base_expectation is not None:
        exp = base_expectation
        if exp.base_model is None and expected_base_model is not None:
            exp = replace(exp, base_model=expected_base_model)
        if exp.dataset_digest is None and expected_dataset_sha256 is not None:
            exp = replace(exp, dataset_digest=f"sha256:{expected_dataset_sha256}")
        return exp
    return ResumeExpectation(
        base_model=expected_base_model if has_manifest else None,
        dataset_digest=f"sha256:{expected_dataset_sha256}" if (has_manifest and expected_dataset_sha256) else None,
        require_manifest=has_manifest,
    )


def _prepare_locked(
    store: ModelGitStore,
    *,
    project_id: str,
    branch_name: str,
    source_checkpoint_id: str,
    mode: ForkRunMode,
    operation_id: str,
    output_dir: str | Path,
    access_grant: AccessGrant | None,
    run_id: str | None,
    parent_output_dir: str | Path | None,
    expected_base_model: str | None,
    expected_base_model_sha256: str | None,
    expected_dataset_sha256: str | None,
    expected_head_checkpoint_id: Any,
    checkpoint_dir: str | Path | None,
    resume_expectation: ResumeExpectation | None,
    required_free_bytes: int,
    disk_free_bytes: int | None,
    require_optimizer_state: bool,
    require_scheduler_state: bool,
    require_data_progress: bool,
    expected_step: int | None,
    lock_path: Path,
    now: datetime | None,
) -> BoundExecutionTarget:
    current_time = _utc_now(now)
    # 1. Verify branch exists within project scope and bind head checkpoint.
    try:
        branch = store.get_branch(project_id, branch_name)
    except ProjectScopeError as exc:
        raise ForkResumeError("project_scope_violation", str(exc)) from exc
    except KeyError as exc:
        raise ForkResumeError("branch_not_found", str(exc)) from exc

    bound_head = branch["head_checkpoint_id"]
    if expected_head_checkpoint_id is not _UNSET and bound_head != expected_head_checkpoint_id:
        raise ForkResumeError(
            "branch_head_conflict",
            f"Branch '{branch_name}' head changed (expected {expected_head_checkpoint_id!r}, got {bound_head!r})",
            details={
                "expected_head_checkpoint_id": expected_head_checkpoint_id,
                "actual_head_checkpoint_id": bound_head,
            },
        )

    # 2. Load source checkpoint strictly inside project scope.
    try:
        ckpt = store.get_checkpoint(project_id, source_checkpoint_id)
    except ProjectScopeError as exc:
        raise ForkResumeError("project_scope_violation", str(exc)) from exc
    except KeyError as exc:
        raise ForkResumeError(
            "missing_checkpoint",
            f"Source checkpoint '{source_checkpoint_id}' not found; refusing silent restart from scratch",
        ) from exc

    # 3. Verify artifact & blob integrity (fail closed, never silent fallback).
    try:
        integrity = store.verify_checkpoint_integrity(project_id, source_checkpoint_id, check_hashes=True)
    except (CheckpointIntegrityError, OSError) as exc:
        raise ForkResumeError("artifact_integrity_failed", str(exc)) from exc

    if not integrity["ok"]:
        missing = integrity.get("missing") or []
        mismatched = integrity.get("mismatched") or []
        if mismatched:
            raise ForkResumeError(
                "artifact_integrity_failed",
                f"Checkpoint '{source_checkpoint_id}' failed integrity check",
                details=integrity,
            )
        missing_components = {str(item.get("component") or "") for item in missing}
        if mode == "resume_run" and missing_components == {"resumable_state_ref"}:
            raise ForkResumeError(
                "missing_optimizer_state",
                f"Checkpoint '{source_checkpoint_id}' is missing resumable optimizer state",
                suggested_mode="new_run_from_weights",
                details=integrity,
            )
        raise ForkResumeError(
            "missing_checkpoint",
            f"Checkpoint '{source_checkpoint_id}' is missing required files: {sorted(missing_components)}",
            details=integrity,
        )

    # 4. Base model and dataset digest compatibility checks.
    base_model_info = ckpt["base_model"]
    dataset_info = ckpt["dataset"]
    ckpt_base_id = str(base_model_info.get("model_id") or "")
    ckpt_base_sha = _normalize_sha256_hex(str(base_model_info.get("sha256") or ""), "checkpoint.base_model.sha256")
    ckpt_ds_sha = _normalize_sha256_hex(str(dataset_info.get("sha256") or ""), "checkpoint.dataset.sha256")

    if expected_base_model is not None and str(expected_base_model).strip() != ckpt_base_id:
        raise ForkResumeError(
            "base_model_mismatch",
            f"Base model mismatch (expected {expected_base_model!r}, checkpoint has {ckpt_base_id!r})",
            details={"expected": expected_base_model, "actual": ckpt_base_id},
        )
    if expected_base_model_sha256 is not None:
        exp_bsha = _normalize_sha256_hex(expected_base_model_sha256, "expected_base_model_sha256")
        if exp_bsha != ckpt_base_sha:
            raise ForkResumeError(
                "base_model_mismatch",
                f"Base model SHA-256 mismatch (expected {exp_bsha}, checkpoint has {ckpt_base_sha})",
                details={"expected_sha256": exp_bsha, "actual_sha256": ckpt_base_sha},
            )
    norm_expected_ds_sha: str | None = None
    if expected_dataset_sha256 is not None:
        norm_expected_ds_sha = _normalize_sha256_hex(expected_dataset_sha256, "expected_dataset_sha256")
        if norm_expected_ds_sha != ckpt_ds_sha:
            raise ForkResumeError(
                "dataset_digest_mismatch",
                f"Dataset SHA-256 mismatch (expected {norm_expected_ds_sha}, checkpoint has {ckpt_ds_sha})",
                details={"expected_sha256": norm_expected_ds_sha, "actual_sha256": ckpt_ds_sha},
            )

    # 5. Resolve safe output directory & isolate from parent run / blob store.
    resolved_output = _resolve_safe_output_dir(output_dir)
    parent_run_id = ckpt.get("run_id")
    parent_dirs = _collect_parent_output_dirs(ckpt, parent_output_dir)

    blob_root_resolved = _workspace_dir(store.blob_root)
    if _paths_overlap(resolved_output, blob_root_resolved):
        raise ForkResumeError(
            "output_dir_collision",
            "Training output_dir must not overlap immutable ModelGitStore blob storage",
        )

    # 6. Mode-specific contracts: resume_run vs new_run_from_weights.
    resume_state = _inspect_resumable_state(store, ckpt)
    resolved_run_id: str
    resolved_step: int | None = resume_state["step"]

    if mode == "resume_run":
        if not resume_state["present"] or (require_optimizer_state and not resume_state["has_optimizer_state"]):
            raise ForkResumeError(
                "missing_optimizer_state",
                (
                    f"Checkpoint '{source_checkpoint_id}' lacks compatible optimizer state for resume_run; "
                    "use explicit mode='new_run_from_weights' to start a new run from weights"
                ),
                suggested_mode="new_run_from_weights",
                details={"resumable_state": resume_state},
            )
        if require_scheduler_state and resume_state["has_scheduler_state"] is not True:
            raise ForkResumeError(
                "incomplete_resumable_state",
                "Checkpoint lacks scheduler state required for resume_run",
                suggested_mode="new_run_from_weights",
                details={"resumable_state": resume_state},
            )
        if require_data_progress and resume_state["has_data_progress"] is not True:
            raise ForkResumeError(
                "incomplete_resumable_state",
                "Checkpoint lacks data-progress state required for resume_run",
                suggested_mode="new_run_from_weights",
                details={"resumable_state": resume_state},
            )
        if run_id is not None and run_id.strip():
            cleaned_run_id = run_id.strip()
            if parent_run_id is not None and cleaned_run_id != parent_run_id:
                raise ForkResumeError(
                    "run_id_mismatch",
                    (
                        f"resume_run run_id {cleaned_run_id!r} does not match checkpoint run_id {parent_run_id!r}; "
                        "use mode='new_run_from_weights' to start a fresh run"
                    ),
                    suggested_mode="new_run_from_weights",
                )
            resolved_run_id = cleaned_run_id
        else:
            resolved_run_id = str(parent_run_id or f"resume_{source_checkpoint_id}")
    else:
        # new_run_from_weights: MUST start a fresh run ID and isolated output dir.
        if run_id is not None and run_id.strip():
            cleaned_run_id = run_id.strip()
            if parent_run_id is not None and cleaned_run_id == parent_run_id:
                raise ForkResumeError(
                    "run_id_reused",
                    f"new_run_from_weights must not reuse parent run_id {parent_run_id!r}",
                )
            resolved_run_id = cleaned_run_id
        else:
            fresh = f"run_{uuid.uuid4().hex[:16]}"
            while fresh == parent_run_id:
                fresh = f"run_{uuid.uuid4().hex[:16]}"
            resolved_run_id = fresh

        for pdir in parent_dirs:
            if _paths_overlap(resolved_output, pdir):
                raise ForkResumeError(
                    "output_dir_collision",
                    f"new_run_from_weights output_dir '{resolved_output}' overlaps parent directory '{pdir}'",
                    details={"output_dir": str(resolved_output), "parent_output_dir": str(pdir)},
                )
        raw_rs_ref = ckpt.get("resumable_state_ref")
        if isinstance(raw_rs_ref, Mapping) and raw_rs_ref.get("storage") == "external_ref" and raw_rs_ref.get("ref"):
            rs_path = Path(str(raw_rs_ref["ref"])).absolute()
            if _paths_overlap(resolved_output, rs_path):
                raise ForkResumeError(
                    "output_dir_collision",
                    "new_run_from_weights output_dir must not overwrite parent optimizer state",
                )

    # 7. Optional local checkpoint manifest verification via resume_contract.py.
    decision: ResumeDecision | None = None
    if checkpoint_dir is not None:
        ckpt_dir_path = _resolve_safe_output_dir(checkpoint_dir)
        exp = _derive_resume_expectation(
            checkpoint_dir=ckpt_dir_path,
            base_expectation=resume_expectation,
            expected_base_model=expected_base_model,
            expected_dataset_sha256=norm_expected_ds_sha or ckpt_ds_sha,
        )
        try:
            decision = resolve_resume_decision(str(ckpt_dir_path), expectation=exp)
        except StudioError as exc:
            raise ForkResumeError(
                "manifest_verification_failed",
                exc.message,
                suggested_mode="new_run_from_weights" if mode == "resume_run" else None,
            ) from exc
        if decision.manifest is not None and resolved_step is None:
            resolved_step = decision.manifest.step

    if mode == "resume_run" and expected_step is not None:
        if isinstance(expected_step, bool) or not isinstance(expected_step, int) or expected_step < 0:
            raise ForkResumeError("invalid_argument", "expected_step must be a non-negative integer")
        if resolved_step is None or resolved_step != expected_step:
            raise ForkResumeError(
                "step_mismatch",
                f"Checkpoint resume step mismatch (expected {expected_step}, got {resolved_step!r})",
                details={"expected_step": expected_step, "actual_step": resolved_step},
            )

    # 8. Disk space check before dispatch.
    check_disk_space(
        resolved_output,
        required_bytes=required_free_bytes,
        disk_free_bytes=disk_free_bytes,
    )

    resolved_parent_dir_str = str(parent_dirs[0]) if parent_dirs else None
    return BoundExecutionTarget(
        project_id=project_id,
        branch_id=branch["branch_id"],
        branch_name=branch["branch_name"],
        source_checkpoint_id=source_checkpoint_id,
        expected_head_checkpoint_id=bound_head,
        operation_id=operation_id,
        run_id=resolved_run_id,
        mode=mode,
        output_dir=str(resolved_output),
        parent_run_id=str(parent_run_id) if parent_run_id is not None else None,
        parent_output_dir=resolved_parent_dir_str,
        expected_start_step=resolved_step,
        base_model_id=ckpt_base_id,
        base_model_sha256=ckpt_base_sha,
        dataset_sha256=ckpt_ds_sha,
        resumable_state_sha256=resume_state["sha256"],
        resume_decision=decision,
        lock_path=str(lock_path),
        bound_at=current_time.isoformat(),
    )


def prepare_fork_training(
    store: ModelGitStore,
    *,
    project_id: str,
    branch_name: str,
    source_checkpoint_id: str,
    mode: ForkRunMode,
    operation_id: str,
    output_dir: str | Path,
    access_grant: AccessGrant | None,
    run_id: str | None = None,
    parent_output_dir: str | Path | None = None,
    expected_base_model: str | None = None,
    expected_base_model_sha256: str | None = None,
    expected_dataset_sha256: str | None = None,
    expected_head_checkpoint_id: Any = _UNSET,
    checkpoint_dir: str | Path | None = None,
    resume_expectation: ResumeExpectation | None = None,
    required_free_bytes: int = 1,
    disk_free_bytes: int | None = None,
    require_optimizer_state: bool = True,
    require_scheduler_state: bool = False,
    require_data_progress: bool = False,
    expected_step: int | None = None,
    lock_root: Path | None = None,
    now: datetime | None = None,
) -> BoundExecutionTarget:
    """Validate all fail-closed guards and return an immutable bound execution target."""
    validated_mode = _validate_mode(mode)
    op_id = _validate_operation_id(operation_id)
    _verify_access_grant(
        access_grant,
        project_id=project_id,
        branch_name=branch_name,
        required_scope="train",
        now=now,
    )
    try:
        branch = store.get_branch(project_id, branch_name)
    except ProjectScopeError as exc:
        raise ForkResumeError("project_scope_violation", str(exc)) from exc
    except KeyError as exc:
        raise ForkResumeError("branch_not_found", str(exc)) from exc

    lock_path = _branch_lock_path(store, lock_root, project_id, branch["branch_id"])
    with _hold_branch_lock(store, lock_root, project_id, branch["branch_id"]):
        return _prepare_locked(
            store,
            project_id=project_id,
            branch_name=branch_name,
            source_checkpoint_id=source_checkpoint_id,
            mode=validated_mode,
            operation_id=op_id,
            output_dir=output_dir,
            access_grant=access_grant,
            run_id=run_id,
            parent_output_dir=parent_output_dir,
            expected_base_model=expected_base_model,
            expected_base_model_sha256=expected_base_model_sha256,
            expected_dataset_sha256=expected_dataset_sha256,
            expected_head_checkpoint_id=expected_head_checkpoint_id,
            checkpoint_dir=checkpoint_dir,
            resume_expectation=resume_expectation,
            required_free_bytes=required_free_bytes,
            disk_free_bytes=disk_free_bytes,
            require_optimizer_state=require_optimizer_state,
            require_scheduler_state=require_scheduler_state,
            require_data_progress=require_data_progress,
            expected_step=expected_step,
            lock_path=lock_path,
            now=now,
        )


@contextmanager
def open_fork_dispatch(
    store: ModelGitStore,
    *,
    project_id: str,
    branch_name: str,
    source_checkpoint_id: str,
    mode: ForkRunMode,
    operation_id: str,
    output_dir: str | Path,
    access_grant: AccessGrant | None,
    lock_root: Path | None = None,
    now: datetime | None = None,
    **kwargs: Any,
) -> Iterator[ForkDispatchSession]:
    """Acquire an exclusive per-branch lock across prepare, execution, and finalization."""
    validated_mode = _validate_mode(mode)
    op_id = _validate_operation_id(operation_id)
    _verify_access_grant(
        access_grant,
        project_id=project_id,
        branch_name=branch_name,
        required_scope="train",
        now=now,
    )
    try:
        branch = store.get_branch(project_id, branch_name)
    except ProjectScopeError as exc:
        raise ForkResumeError("project_scope_violation", str(exc)) from exc
    except KeyError as exc:
        raise ForkResumeError("branch_not_found", str(exc)) from exc

    lock_path = _branch_lock_path(store, lock_root, project_id, branch["branch_id"])
    lock = _acquire_branch_lock(store, lock_root, project_id, branch["branch_id"])
    try:
        target = _prepare_locked(
            store,
            project_id=project_id,
            branch_name=branch_name,
            source_checkpoint_id=source_checkpoint_id,
            mode=validated_mode,
            operation_id=op_id,
            output_dir=output_dir,
            access_grant=access_grant,
            run_id=kwargs.get("run_id"),
            parent_output_dir=kwargs.get("parent_output_dir"),
            expected_base_model=kwargs.get("expected_base_model"),
            expected_base_model_sha256=kwargs.get("expected_base_model_sha256"),
            expected_dataset_sha256=kwargs.get("expected_dataset_sha256"),
            expected_head_checkpoint_id=kwargs.get("expected_head_checkpoint_id", _UNSET),
            checkpoint_dir=kwargs.get("checkpoint_dir"),
            resume_expectation=kwargs.get("resume_expectation"),
            required_free_bytes=kwargs.get("required_free_bytes", 1),
            disk_free_bytes=kwargs.get("disk_free_bytes"),
            require_optimizer_state=kwargs.get("require_optimizer_state", True),
            require_scheduler_state=kwargs.get("require_scheduler_state", False),
            require_data_progress=kwargs.get("require_data_progress", False),
            expected_step=kwargs.get("expected_step"),
            lock_path=lock_path,
            now=now,
        )
    except BaseException:
        lock.release()
        raise

    session = ForkDispatchSession(target=target, _lock=lock, _store=store)
    try:
        yield session
    finally:
        session.close()


def _sanitize_quarantine_branch_name(prefix: str, branch_name: str, operation_id: str) -> str:
    clean_prefix = re.sub(r"[^A-Za-z0-9._-]", "-", prefix.strip()) or "quarantine"
    clean_op = re.sub(r"[^A-Za-z0-9._-]", "-", operation_id.strip())
    clean_br = re.sub(r"[^A-Za-z0-9._-]", "-", branch_name.strip())
    candidate = f"{clean_prefix}/{clean_br}/{clean_op}"
    if len(candidate) <= _MAX_BRANCH_NAME_LEN:
        return candidate
    budget = _MAX_BRANCH_NAME_LEN - len(clean_prefix) - len(clean_op) - 2
    return f"{clean_prefix}/{clean_br[:max(1, budget)]}/{clean_op}"[:_MAX_BRANCH_NAME_LEN]


def _lookup_branch_by_id(store: ModelGitStore, project_id: str, branch_id: str) -> dict[str, Any]:
    for branch in store.list_branches(project_id):
        if branch["branch_id"] == branch_id:
            return branch
    raise ForkResumeError(
        "branch_not_found",
        f"Bound branch_id '{branch_id}' not found in project '{project_id}'",
    )


def _finalize_locked(
    store: ModelGitStore,
    target: BoundExecutionTarget,
    *,
    active_branch_name: str | None,
    dataset: Mapping[str, Any],
    base_model: Mapping[str, Any] | Path | str,
    adapter_path: Path | str | None,
    adapter_ref: Mapping[str, Any] | None,
    output_files: Sequence[Path | str] | None,
    output_artifacts: Sequence[Mapping[str, Any]] | None,
    resumable_state_path: Path | str | None,
    resumable_state_ref: Mapping[str, Any] | None,
    config: Mapping[str, Any] | None,
    environment: Mapping[str, Any] | None,
    eval_evidence_ref: Mapping[str, Any] | None,
    name: str | None,
    message: str | None,
    quarantine_branch_prefix: str,
) -> dict[str, Any]:
    bound_branch = _lookup_branch_by_id(store, target.project_id, target.branch_id)
    branch_switched = active_branch_name is not None and active_branch_name != bound_branch["branch_name"]

    merged_env = dict(environment or {})
    merged_env.update(
        {
            "operation_id": target.operation_id,
            "output_dir": target.output_dir,
            "run_mode": target.mode,
            "bound_branch_id": target.branch_id,
            "source_checkpoint_id": target.source_checkpoint_id,
        }
    )

    try:
        saved = store.save_checkpoint(
            target.project_id,
            bound_branch["branch_name"],
            dataset=dataset,
            base_model=base_model,
            adapter_path=adapter_path,
            adapter_ref=adapter_ref,
            config=config,
            run_id=target.run_id,
            output_files=output_files,
            output_artifacts=output_artifacts,
            resumable_state_path=resumable_state_path,
            resumable_state_ref=resumable_state_ref,
            environment=merged_env,
            eval_evidence_ref=eval_evidence_ref,
            name=name,
            message=message,
            expected_head_checkpoint_id=target.expected_head_checkpoint_id,
            idempotency_key=f"df149:{target.operation_id}",
        )
        return {
            "status": "committed",
            "quarantined": False,
            "quarantine_reason": None,
            "project_id": target.project_id,
            "bound_branch_id": target.branch_id,
            "bound_branch_name": bound_branch["branch_name"],
            "landed_branch_id": target.branch_id,
            "landed_branch_name": bound_branch["branch_name"],
            "branch_switched": branch_switched,
            "expected_head_checkpoint_id": target.expected_head_checkpoint_id,
            "actual_head_checkpoint_id": target.expected_head_checkpoint_id,
            "operation_id": target.operation_id,
            "run_id": target.run_id,
            "checkpoint": saved,
        }
    except HeadConflictError:
        current_head = store.get_branch(target.project_id, bound_branch["branch_name"])["head_checkpoint_id"]
        q_branch_name = _sanitize_quarantine_branch_name(
            quarantine_branch_prefix,
            bound_branch["branch_name"],
            target.operation_id,
        )
        q_branch = store.fork_branch(
            target.project_id,
            q_branch_name,
            target.source_checkpoint_id,
            idempotency_key=f"df149-qbr:{target.operation_id}",
        )
        q_env = {
            **merged_env,
            "quarantined": True,
            "quarantine_reason": "branch_head_drifted",
            "original_branch_head_checkpoint_id": current_head,
            "expected_head_checkpoint_id": target.expected_head_checkpoint_id,
        }
        saved_q = store.save_checkpoint(
            target.project_id,
            q_branch_name,
            dataset=dataset,
            base_model=base_model,
            adapter_path=adapter_path,
            adapter_ref=adapter_ref,
            config=config,
            run_id=target.run_id,
            output_files=output_files,
            output_artifacts=output_artifacts,
            resumable_state_path=resumable_state_path,
            resumable_state_ref=resumable_state_ref,
            environment=q_env,
            eval_evidence_ref=eval_evidence_ref,
            name=name or f"Quarantined ({target.operation_id})",
            message=message or f"Quarantined result after branch head drifted on {bound_branch['branch_name']}",
            is_draft=True,
            idempotency_key=f"df149-qck:{target.operation_id}",
        )
        return {
            "status": "quarantined",
            "quarantined": True,
            "quarantine_reason": "branch_head_drifted",
            "project_id": target.project_id,
            "bound_branch_id": target.branch_id,
            "bound_branch_name": bound_branch["branch_name"],
            "landed_branch_id": q_branch["branch_id"],
            "landed_branch_name": q_branch_name,
            "branch_switched": branch_switched,
            "expected_head_checkpoint_id": target.expected_head_checkpoint_id,
            "actual_head_checkpoint_id": current_head,
            "operation_id": target.operation_id,
            "run_id": target.run_id,
            "checkpoint": saved_q,
        }


def finalize_fork_training(
    store: ModelGitStore,
    target: BoundExecutionTarget,
    *,
    access_grant: AccessGrant | None,
    dataset: Mapping[str, Any],
    base_model: Mapping[str, Any] | Path | str,
    active_branch_name: str | None = None,
    adapter_path: Path | str | None = None,
    adapter_ref: Mapping[str, Any] | None = None,
    output_files: Sequence[Path | str] | None = None,
    output_artifacts: Sequence[Mapping[str, Any]] | None = None,
    resumable_state_path: Path | str | None = None,
    resumable_state_ref: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    eval_evidence_ref: Mapping[str, Any] | None = None,
    name: str | None = None,
    message: str | None = None,
    required_free_bytes: int = 1,
    disk_free_bytes: int | None = None,
    quarantine_branch_prefix: str = "quarantine",
    lock_root: Path | None = None,
    now: datetime | None = None,
    _lock_held: bool = False,
) -> dict[str, Any]:
    """Commit run results to the bound branch, or quarantine on head drift without moving head."""
    _verify_access_grant(
        access_grant,
        project_id=target.project_id,
        branch_name=target.branch_name,
        required_scope="train",
        now=now,
    )
    check_disk_space(
        target.output_dir,
        required_bytes=required_free_bytes,
        disk_free_bytes=disk_free_bytes,
    )

    if _lock_held:
        return _finalize_locked(
            store,
            target,
            active_branch_name=active_branch_name,
            dataset=dataset,
            base_model=base_model,
            adapter_path=adapter_path,
            adapter_ref=adapter_ref,
            output_files=output_files,
            output_artifacts=output_artifacts,
            resumable_state_path=resumable_state_path,
            resumable_state_ref=resumable_state_ref,
            config=config,
            environment=environment,
            eval_evidence_ref=eval_evidence_ref,
            name=name,
            message=message,
            quarantine_branch_prefix=quarantine_branch_prefix,
        )

    with _hold_branch_lock(store, lock_root, target.project_id, target.branch_id):
        return _finalize_locked(
            store,
            target,
            active_branch_name=active_branch_name,
            dataset=dataset,
            base_model=base_model,
            adapter_path=adapter_path,
            adapter_ref=adapter_ref,
            output_files=output_files,
            output_artifacts=output_artifacts,
            resumable_state_path=resumable_state_path,
            resumable_state_ref=resumable_state_ref,
            config=config,
            environment=environment,
            eval_evidence_ref=eval_evidence_ref,
            name=name,
            message=message,
            quarantine_branch_prefix=quarantine_branch_prefix,
        )


def build_scoped_branch_context(
    store: ModelGitStore,
    *,
    project_id: str,
    branch_name: str,
    access_grant: AccessGrant | None,
    include_drafts: bool = False,
    required_scope: str = "read",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return ONLY the authorized project and selected branch lineage records."""
    current_time = _utc_now(now)
    grant = _verify_access_grant(
        access_grant,
        project_id=project_id,
        branch_name=branch_name,
        required_scope=required_scope,
        now=current_time,
    )
    try:
        branch = store.get_branch(project_id, branch_name)
        checkpoints = store.list_checkpoints(
            project_id,
            branch_name=branch_name,
            include_drafts=include_drafts,
        )
    except ProjectScopeError as exc:
        raise ForkResumeError("project_scope_violation", str(exc)) from exc
    except KeyError as exc:
        raise ForkResumeError("branch_not_found", str(exc)) from exc

    if branch.get("project_id") != project_id:
        raise ForkResumeError("project_scope_violation", "Branch record leaked across project boundary")
    for ckpt in checkpoints:
        if ckpt.get("project_id") != project_id:
            raise ForkResumeError("project_scope_violation", "Checkpoint record leaked across project boundary")

    return {
        "project_id": project_id,
        "principal_id": grant.principal_id,
        "branch": branch,
        "head_checkpoint": checkpoints[0] if checkpoints else None,
        "checkpoints": checkpoints,
        "checkpoint_count": len(checkpoints),
        "scoped_at": current_time.isoformat(),
    }
