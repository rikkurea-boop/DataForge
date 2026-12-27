"""Automatic Repair on isolated copies with regression checks and lossless undo (DF-053, DF-101)."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataforge_workbench.state.locks import LocalFileLock

_CHUNK_SIZE = 1024 * 1024
_ACTIVE_LOCKS_GUARD = threading.Lock()
_ACTIVE_LOCKS: dict[Path, threading.Lock] = {}


class RepairConflictError(RuntimeError):
    """Raised when the live artifact changed relative to the repair proposal."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_thread_lock(active_path: Path) -> threading.Lock:
    resolved = active_path.resolve()
    with _ACTIVE_LOCKS_GUARD:
        lock = _ACTIVE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _ACTIVE_LOCKS[resolved] = lock
        return lock


def _fsync_directory(directory: Path) -> None:
    if os.name == "nt":
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _atomic_replace_from_file(
    src_path: Path,
    dst_path: Path,
    *,
    expected_src_sha256: str,
    expected_dst_sha256: str | None = None,
    conflict_message: str | None = None,
) -> str:
    """Atomically replace ``dst_path`` with a verified copy of ``src_path``."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst_path.parent,
            prefix=f".{dst_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            written_digest = hashlib.sha256()
            with src_path.open("rb") as src_fh:
                for chunk in iter(lambda: src_fh.read(_CHUNK_SIZE), b""):
                    written_digest.update(chunk)
                    tmp_fh.write(chunk)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())

        written_sha = written_digest.hexdigest()
        if written_sha != expected_src_sha256:
            raise ValueError(
                f"Staged temp file integrity mismatch for '{dst_path.name}': "
                f"expected {expected_src_sha256}, wrote {written_sha}"
            )
        if dst_path.is_file():
            try:
                shutil.copymode(dst_path, tmp_path)
            except OSError:
                pass
        if expected_dst_sha256 is not None:
            if not dst_path.is_file():
                raise RepairConflictError(
                    conflict_message
                    or f"Live artifact disappeared before replace: {dst_path}"
                )
            current_sha = _sha256_file(dst_path)
            if current_sha != expected_dst_sha256:
                raise RepairConflictError(
                    conflict_message
                    or (
                        f"Active artifact changed before replace "
                        f"(expected {expected_dst_sha256}, found {current_sha}); re-diff required"
                    )
                )

        os.replace(tmp_path, dst_path)
        tmp_path = None
        _fsync_directory(dst_path.parent)
        return written_sha
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass
class RepairProposal:
    proposal_id: str
    active_path: Path
    backup_path: Path
    candidate_path: Path
    original_sha256: str
    candidate_sha256: str
    baseline_score: float
    candidate_score: float
    protected_checks_passed: bool
    regression_detected: bool
    promoted: bool = False
    backup_sha256: str = ""
    promoted_sha256: str | None = None


class AutoRepairEngine:
    """Applies candidate repairs strictly to an isolated copy until promoted."""

    def __init__(self, work_dir: Path | str, *, lock_timeout: float = 30.0) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.lock_timeout = lock_timeout
        self._proposals: dict[str, RepairProposal] = {}

    @contextmanager
    def _lock_active(self, active_path: Path) -> Iterator[None]:
        thread_lock = _get_thread_lock(active_path)
        digest = hashlib.sha256(str(active_path.resolve()).encode("utf-8")).hexdigest()
        file_lock = LocalFileLock(
            self.work_dir / ".locks" / f"auto-repair-{digest}.lock",
            timeout=self.lock_timeout,
        )
        with thread_lock, file_lock:
            yield

    def propose_repair(
        self,
        proposal_id: str,
        active_artifact: Path | str,
        repair_fn: Callable[[Path], None],
        regression_check_fn: Callable[[Path, Path], dict[str, Any]],
    ) -> RepairProposal:
        if not proposal_id or proposal_id in {".", ".."} or "/" in proposal_id or "\\" in proposal_id:
            raise ValueError(f"Invalid proposal_id: {proposal_id!r}")
        active_path = Path(active_artifact)
        proposal_dir = self.work_dir / proposal_id
        backup_path = proposal_dir / f"backup_{active_path.name}"
        candidate_path = proposal_dir / f"candidate_{active_path.name}"

        with self._lock_active(active_path):
            if not active_path.is_file():
                raise FileNotFoundError(f"Active artifact not found: {active_path}")
            proposal_dir.mkdir(parents=True, exist_ok=True)
            original_sha = _sha256_file(active_path)
            shutil.copy2(active_path, backup_path)
            backup_sha = _sha256_file(backup_path)
            if backup_sha != original_sha:
                raise ValueError(
                    f"Backup copy mismatch for proposal '{proposal_id}': "
                    f"expected {original_sha}, got {backup_sha}"
                )
            shutil.copy2(backup_path, candidate_path)

        repair_fn(candidate_path)
        candidate_sha = _sha256_file(candidate_path)

        check = regression_check_fn(active_path, candidate_path)
        baseline_score = float(check["baseline_score"])
        candidate_score = float(check["candidate_score"])
        protected_ok = bool(check.get("protected_checks_passed", True))
        regression_detected = (not protected_ok) or (candidate_score < baseline_score)

        proposal = RepairProposal(
            proposal_id=proposal_id,
            active_path=active_path,
            backup_path=backup_path,
            candidate_path=candidate_path,
            original_sha256=original_sha,
            candidate_sha256=candidate_sha,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            protected_checks_passed=protected_ok,
            regression_detected=regression_detected,
            promoted=False,
            backup_sha256=backup_sha,
            promoted_sha256=None,
        )
        self._proposals[proposal_id] = proposal
        return proposal

    def promote(self, proposal_id: str, *, confirm: bool = False) -> dict[str, Any]:
        proposal = self._proposals[proposal_id]
        if not confirm:
            raise PermissionError("Explicit confirm=True is required to promote a repair")
        if proposal.regression_detected:
            raise ValueError("Cannot promote repair proposal with detected regression")

        with self._lock_active(proposal.active_path):
            if not proposal.candidate_path.is_file():
                raise FileNotFoundError(f"Candidate artifact not found: {proposal.candidate_path}")
            candidate_sha = _sha256_file(proposal.candidate_path)
            if candidate_sha != proposal.candidate_sha256:
                raise ValueError(
                    f"Staged candidate integrity check failed for proposal '{proposal_id}': "
                    f"expected {proposal.candidate_sha256}, found {candidate_sha}"
                )
            if not proposal.active_path.is_file():
                raise RepairConflictError(
                    f"Active artifact disappeared since proposal '{proposal_id}'; re-diff required"
                )
            current_sha = _sha256_file(proposal.active_path)
            if current_sha != proposal.original_sha256:
                raise RepairConflictError(
                    f"Active artifact changed since proposal '{proposal_id}' "
                    f"(expected {proposal.original_sha256}, found {current_sha}); re-diff required"
                )

            _atomic_replace_from_file(
                proposal.candidate_path,
                proposal.active_path,
                expected_src_sha256=proposal.candidate_sha256,
                expected_dst_sha256=proposal.original_sha256,
                conflict_message=(
                    f"Active artifact changed during promote for proposal '{proposal_id}'; "
                    "re-diff required"
                ),
            )
            active_sha = _sha256_file(proposal.active_path)
            proposal.promoted = True
            proposal.promoted_sha256 = active_sha
            return {
                "proposal_id": proposal_id,
                "promoted": True,
                "active_sha256": active_sha,
                "original_sha256": proposal.original_sha256,
                "candidate_sha256": proposal.candidate_sha256,
            }

    def undo(
        self,
        proposal_id: str,
        *,
        expected_current_sha256: str | None = None,
    ) -> dict[str, Any]:
        proposal = self._proposals[proposal_id]
        expected_backup_sha = proposal.backup_sha256 or proposal.original_sha256

        with self._lock_active(proposal.active_path):
            if not proposal.backup_path.is_file():
                raise FileNotFoundError(f"Backup artifact not found: {proposal.backup_path}")
            backup_sha = _sha256_file(proposal.backup_path)
            if backup_sha != proposal.original_sha256 or backup_sha != expected_backup_sha:
                raise ValueError(
                    f"Backup integrity check failed for proposal '{proposal_id}': "
                    f"expected {proposal.original_sha256}, found {backup_sha}"
                )

            if not proposal.active_path.is_file():
                raise RepairConflictError(
                    f"Active artifact missing during undo for proposal '{proposal_id}'; "
                    "refusing blind restore"
                )
            current_sha = _sha256_file(proposal.active_path)
            if expected_current_sha256 is not None:
                allowed_current = {expected_current_sha256.strip().lower()}
            else:
                allowed_current = {proposal.original_sha256, proposal.candidate_sha256}
                if proposal.promoted_sha256 is not None:
                    allowed_current.add(proposal.promoted_sha256)
            if current_sha not in allowed_current:
                raise RepairConflictError(
                    f"Refusing to undo proposal '{proposal_id}': active artifact was modified "
                    f"externally (found {current_sha}); re-diff required"
                )

            if current_sha == proposal.original_sha256:
                proposal.promoted = False
                proposal.promoted_sha256 = None
                return {
                    "proposal_id": proposal_id,
                    "restored": True,
                    "restored_sha256": current_sha,
                    "original_sha256": proposal.original_sha256,
                }

            _atomic_replace_from_file(
                proposal.backup_path,
                proposal.active_path,
                expected_src_sha256=proposal.original_sha256,
                expected_dst_sha256=current_sha,
                conflict_message=(
                    f"Refusing to undo proposal '{proposal_id}': active artifact changed "
                    "during rollback; re-diff required"
                ),
            )
            restored_sha = _sha256_file(proposal.active_path)
            proposal.promoted = False
            proposal.promoted_sha256 = None
            return {
                "proposal_id": proposal_id,
                "restored": restored_sha == proposal.original_sha256,
                "restored_sha256": restored_sha,
                "original_sha256": proposal.original_sha256,
            }
