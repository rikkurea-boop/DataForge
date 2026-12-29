"""Model Git 9-entity SQLite lineage store with provenance & lossless undo (DF-059, DF-148)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from dataforge_workbench.security.paths import is_link_metadata
from dataforge_workbench.state.project_identity import inspect_project_identity

ENTITY_TABLES: tuple[str, ...] = (
    "models",
    "datasets",
    "runs",
    "branches",
    "commits",
    "artifacts",
    "evaluations",
    "merges",
    "tags",
)

FORK_TABLES: tuple[str, ...] = (
    "fork_blobs",
    "fork_branches",
    "fork_checkpoints",
    "fork_idempotency",
    "fork_pins",
)

_UNSET: Any = object()
_CHUNK_SIZE = 1024 * 1024
_SAFE_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ACTIVE_RUN_STATUSES = frozenset({"active", "pending", "queued", "running"})
_VALID_PIN_OWNERS = frozenset({"branch", "checkpoint", "manual", "run", "serving_model"})
_VALID_EXTERNAL_DATASET_MODES = frozenset({"ref_conditional", "snapshot"})
_MAX_BRANCH_NAME_LEN = 128


class ModelGitError(RuntimeError):
    """Base error for ModelGitStore fork and checkpoint operations."""


class DuplicateBranchError(ModelGitError):
    """Raised when creating a branch whose name already exists in the project."""


class HeadConflictError(ModelGitError):
    """Raised when optimistic concurrency expected-head verification fails."""


class IdempotencyConflictError(ModelGitError):
    """Raised when an idempotency key is reused with a different request payload."""


class ProjectScopeError(ModelGitError):
    """Raised when an operation attempts to access or link across projects."""


class CheckpointIntegrityError(ModelGitError):
    """Raised when a checkpoint or blob fails integrity or hash verification."""


class CheckpointMutationError(ModelGitError):
    """Raised when attempting to mutate or delete an immutable checkpoint."""

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    base_model TEXT NOT NULL,
    params_b REAL,
    license TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    dataset_id TEXT,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(model_id) REFERENCES models(model_id),
    FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id)
);
CREATE TABLE IF NOT EXISTS branches (
    branch_name TEXT PRIMARY KEY,
    head_commit_id TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS commits (
    commit_id TEXT PRIMARY KEY,
    branch_name TEXT NOT NULL,
    parent_commit_id TEXT,
    model_id TEXT NOT NULL,
    dataset_id TEXT,
    run_id TEXT,
    artifact_id TEXT,
    message TEXT NOT NULL,
    reverted_from_commit_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(branch_name) REFERENCES branches(branch_name),
    FOREIGN KEY(model_id) REFERENCES models(model_id)
);
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    eval_id TEXT PRIMARY KEY,
    commit_id TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL NOT NULL,
    split_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(commit_id) REFERENCES commits(commit_id)
);
CREATE TABLE IF NOT EXISTS merges (
    merge_id TEXT PRIMARY KEY,
    target_commit_id TEXT NOT NULL,
    source_commit_ids_json TEXT NOT NULL,
    method TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tags (
    tag_name TEXT PRIMARY KEY,
    commit_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(commit_id) REFERENCES commits(commit_id)
);
"""


_FORK_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fork_branches (
    branch_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    branch_name TEXT NOT NULL,
    head_checkpoint_id TEXT,
    forked_from_checkpoint_id TEXT,
    forked_from_branch_id TEXT,
    revision INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(project_id, branch_name)
);
CREATE TABLE IF NOT EXISTS fork_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    branch_id TEXT,
    parent_checkpoint_id TEXT,
    commit_id TEXT,
    name TEXT,
    is_draft INTEGER NOT NULL DEFAULT 0,
    content_digest TEXT NOT NULL,
    dataset_json TEXT NOT NULL,
    base_model_json TEXT NOT NULL,
    adapter_ref_json TEXT,
    config_json TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    run_id TEXT,
    output_artifacts_json TEXT NOT NULL,
    resumable_state_ref_json TEXT,
    environment_json TEXT NOT NULL,
    environment_digest TEXT NOT NULL,
    eval_evidence_ref_json TEXT,
    incremental_bytes_written INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fork_checkpoints_project_digest
    ON fork_checkpoints(project_id, content_digest);
CREATE INDEX IF NOT EXISTS idx_fork_checkpoints_project_parent
    ON fork_checkpoints(project_id, parent_checkpoint_id);
CREATE TRIGGER IF NOT EXISTS trg_fork_checkpoints_no_update
BEFORE UPDATE ON fork_checkpoints
BEGIN
    SELECT RAISE(ABORT, 'fork_checkpoints rows are immutable');
END;
CREATE TRIGGER IF NOT EXISTS trg_fork_checkpoints_no_delete
BEFORE DELETE ON fork_checkpoints
BEGIN
    SELECT RAISE(ABORT, 'fork_checkpoints rows are immutable');
END;
CREATE TABLE IF NOT EXISTS fork_blobs (
    sha256 TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    rel_path TEXT NOT NULL,
    kind TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fork_idempotency (
    project_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (project_id, operation, idempotency_key)
);
CREATE TABLE IF NOT EXISTS fork_pins (
    pin_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    blob_digest TEXT NOT NULL,
    owner_kind TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_fork_pins_digest ON fork_pins(blob_digest);
"""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(payload: Any) -> str:
    return _sha256_bytes(_canonical_json(payload).encode("utf-8"))


def _sha256_file(path: Path) -> tuple[str, int]:
    """Stream-hash a regular non-symlink file without buffering it in memory."""
    meta = path.lstat()
    if is_link_metadata(meta) or not stat.S_ISREG(meta.st_mode):
        raise CheckpointIntegrityError(f"Artifact path must be a regular non-symlink file: {path}")
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def _make_id(prefix: str, payload: dict[str, Any]) -> str:
    digest = _sha256_json(payload)
    return f"{prefix}_{digest[:16]}"


def _validate_project_id(project_id: str) -> str:
    if (
        not isinstance(project_id, str)
        or not _SAFE_PROJECT_ID_RE.fullmatch(project_id)
        or ".." in project_id
    ):
        raise ProjectScopeError(f"Invalid project_id: {project_id!r}")
    return project_id


def _validate_branch_name(branch_name: str) -> str:
    if not isinstance(branch_name, str):
        raise TypeError("branch_name must be a string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in branch_name):
        raise ValueError("branch_name must not contain control characters")
    cleaned = branch_name.strip()
    if not cleaned or len(cleaned) > _MAX_BRANCH_NAME_LEN:
        raise ValueError(f"branch_name must be 1..{_MAX_BRANCH_NAME_LEN} non-whitespace characters")
    return cleaned


def _validate_sha256(value: str, label: str = "sha256") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a 64-character hex SHA-256 string")
    norm = value.strip().lower()
    if not _SHA256_RE.fullmatch(norm):
        raise ValueError(f"Invalid {label}: expected 64-character lowercase hex SHA-256")
    return norm


def _validate_idempotency_key(key: str | None) -> str | None:
    if key is None:
        return None
    if not isinstance(key, str):
        raise TypeError("idempotency_key must be a string")
    cleaned = key.strip()
    if not cleaned or len(cleaned) > 256 or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("Invalid idempotency_key")
    return cleaned


def _unlink_force(path: Path) -> None:
    with contextlib.suppress(OSError):
        if path.exists() or path.is_symlink():
            if not is_link_metadata(path.lstat()):
                with contextlib.suppress(OSError):
                    os.chmod(path, 0o644)
            path.unlink(missing_ok=True)


def _check_no_symlink_in_dir(path: Path) -> None:
    if (path.exists() or path.is_symlink()) and is_link_metadata(path.lstat()):
        raise CheckpointIntegrityError(f"Symlink forbidden in blob store path: {path}")


def resolve_project_id_from_workspace(workspace: Path | str) -> str:
    """Resolve the persisted DF-121 stable project_id for ``workspace`` (fail closed)."""
    identity = inspect_project_identity(workspace)
    if not identity.persisted or not identity.project_id:
        raise ProjectScopeError(
            f"Workspace '{workspace}' does not have a persisted DF-121 project identity"
        )
    return _validate_project_id(identity.project_id)


def _collect_managed_digests(record: Mapping[str, Any]) -> set[str]:
    digests: set[str] = set()
    for field in ("adapter_ref", "resumable_state_ref", "dataset"):
        obj = record.get(field)
        if isinstance(obj, Mapping):
            bd = obj.get("blob_digest")
            if isinstance(bd, str) and _SHA256_RE.fullmatch(bd):
                digests.add(bd)
            elif obj.get("storage") == "managed_blob":
                sha = obj.get("sha256")
                if isinstance(sha, str) and _SHA256_RE.fullmatch(sha):
                    digests.add(sha)
    outputs = record.get("output_artifacts")
    if isinstance(outputs, Sequence) and not isinstance(outputs, (str, bytes)):
        for item in outputs:
            if isinstance(item, Mapping):
                bd = item.get("blob_digest")
                if isinstance(bd, str) and _SHA256_RE.fullmatch(bd):
                    digests.add(bd)
                elif item.get("storage") == "managed_blob":
                    sha = item.get("sha256")
                    if isinstance(sha, str) and _SHA256_RE.fullmatch(sha):
                        digests.add(sha)
    return digests


class ModelGitStore:
    """SQLite-backed 9-entity model experiment lineage and provenance store."""

    def __init__(self, db_path: Path | str, *, blob_root: Path | str | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.blob_root = (
            Path(blob_root)
            if blob_root is not None
            else self.db_path.parent / f".{self.db_path.stem}.blobs"
        )
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()
        self._fork_schema_ready = False

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def list_tables(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [row["name"] for row in rows]

    def register_model(
        self,
        model_id: str,
        name: str,
        base_model: str,
        *,
        params_b: float | None = None,
        license_id: str | None = None,
    ) -> str:
        self._conn.execute(
            "INSERT INTO models(model_id, name, base_model, params_b, license, created_at) VALUES(?,?,?,?,?,?)",
            (model_id, name, base_model, params_b, license_id, _utc_now()),
        )
        self._conn.commit()
        return model_id

    def register_dataset(self, dataset_id: str, name: str, sha256: str, row_count: int) -> str:
        self._conn.execute(
            "INSERT INTO datasets(dataset_id, name, sha256, row_count, created_at) VALUES(?,?,?,?,?)",
            (dataset_id, name, sha256, row_count, _utc_now()),
        )
        self._conn.commit()
        return dataset_id

    def register_run(
        self,
        run_id: str,
        model_id: str,
        *,
        dataset_id: str | None = None,
        config: dict[str, Any] | None = None,
        status: str = "completed",
    ) -> str:
        self._conn.execute(
            "INSERT INTO runs(run_id, model_id, dataset_id, config_json, status, created_at) VALUES(?,?,?,?,?,?)",
            (run_id, model_id, dataset_id, json.dumps(config or {}, sort_keys=True), status, _utc_now()),
        )
        self._conn.commit()
        return run_id

    def register_artifact(
        self,
        artifact_id: str,
        *,
        run_id: str | None = None,
        kind: str,
        sha256: str,
        size_bytes: int,
    ) -> str:
        self._conn.execute(
            "INSERT INTO artifacts(artifact_id, run_id, kind, sha256, size_bytes, created_at) VALUES(?,?,?,?,?,?)",
            (artifact_id, run_id, kind, sha256, size_bytes, _utc_now()),
        )
        self._conn.commit()
        return artifact_id

    def ensure_branch(self, branch_name: str, head_commit_id: str | None = None) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO branches(branch_name, head_commit_id, created_at) VALUES(?,?,?)",
            (branch_name, head_commit_id, _utc_now()),
        )
        self._conn.commit()

    def commit(
        self,
        branch_name: str,
        *,
        model_id: str,
        message: str,
        dataset_id: str | None = None,
        run_id: str | None = None,
        artifact_id: str | None = None,
        reverted_from_commit_id: str | None = None,
    ) -> str:
        self.ensure_branch(branch_name)
        branch = self._conn.execute(
            "SELECT head_commit_id FROM branches WHERE branch_name = ?",
            (branch_name,),
        ).fetchone()
        parent = branch["head_commit_id"] if branch else None
        now = _utc_now()
        commit_id = _make_id(
            "cmt",
            {
                "branch": branch_name,
                "parent": parent,
                "model": model_id,
                "dataset": dataset_id,
                "run": run_id,
                "artifact": artifact_id,
                "message": message,
                "at": now,
            },
        )
        self._conn.execute(
            """
            INSERT INTO commits(
                commit_id, branch_name, parent_commit_id, model_id,
                dataset_id, run_id, artifact_id, message, reverted_from_commit_id, created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
            (
                commit_id,
                branch_name,
                parent,
                model_id,
                dataset_id,
                run_id,
                artifact_id,
                message,
                reverted_from_commit_id,
                now,
            ),
        )
        self._conn.execute(
            "UPDATE branches SET head_commit_id = ? WHERE branch_name = ?",
            (commit_id, branch_name),
        )
        self._conn.commit()
        return commit_id

    def record_evaluation(
        self,
        eval_id: str,
        commit_id: str,
        metric_name: str,
        metric_value: float,
        *,
        split_name: str = "held_out",
    ) -> str:
        self._conn.execute(
            "INSERT INTO evaluations(eval_id, commit_id, metric_name, metric_value, split_name, created_at) VALUES(?,?,?,?,?,?)",
            (eval_id, commit_id, metric_name, metric_value, split_name, _utc_now()),
        )
        self._conn.commit()
        return eval_id

    def record_merge(
        self,
        merge_id: str,
        target_commit_id: str,
        source_commit_ids: list[str],
        method: str,
    ) -> str:
        self._conn.execute(
            "INSERT INTO merges(merge_id, target_commit_id, source_commit_ids_json, method, created_at) VALUES(?,?,?,?,?)",
            (merge_id, target_commit_id, json.dumps(source_commit_ids), method, _utc_now()),
        )
        self._conn.commit()
        return merge_id

    def create_tag(self, tag_name: str, commit_id: str) -> str:
        self._conn.execute(
            "INSERT INTO tags(tag_name, commit_id, created_at) VALUES(?,?,?)",
            (tag_name, commit_id, _utc_now()),
        )
        self._conn.commit()
        return tag_name

    def checkout(self, ref: str) -> dict[str, Any]:
        branch = self._conn.execute(
            "SELECT head_commit_id FROM branches WHERE branch_name = ?", (ref,)
        ).fetchone()
        if branch and branch["head_commit_id"]:
            commit_id = branch["head_commit_id"]
        else:
            tag = self._conn.execute(
                "SELECT commit_id FROM tags WHERE tag_name = ?", (ref,)
            ).fetchone()
            commit_id = tag["commit_id"] if tag else ref
        row = self._conn.execute(
            "SELECT * FROM commits WHERE commit_id = ?", (commit_id,)
        ).fetchone()
        if not row:
            raise KeyError(f"Unknown ref '{ref}'")
        return dict(row)

    def trace_provenance(self, commit_id: str) -> list[dict[str, Any]]:
        chain: list[dict[str, Any]] = []
        current: str | None = commit_id
        seen: set[str] = set()
        while current is not None:
            if current in seen:
                raise ValueError(f"Provenance cycle at '{current}'")
            seen.add(current)
            row = self._conn.execute(
                "SELECT * FROM commits WHERE commit_id = ?", (current,)
            ).fetchone()
            if not row:
                raise KeyError(f"Commit '{current}' not found")
            entry = dict(row)
            entry["evaluations"] = [
                dict(e)
                for e in self._conn.execute(
                    "SELECT * FROM evaluations WHERE commit_id = ? ORDER BY eval_id",
                    (current,),
                ).fetchall()
            ]
            chain.append(entry)
            current = row["parent_commit_id"]
        return chain

    def undo_last_commit(self, branch_name: str) -> str:
        """Lossless undo: moves branch head by appending a revert commit (never deletes history)."""
        branch = self._conn.execute(
            "SELECT head_commit_id FROM branches WHERE branch_name = ?",
            (branch_name,),
        ).fetchone()
        if not branch or not branch["head_commit_id"]:
            raise ValueError(f"Branch '{branch_name}' has no commits to undo")
        head_row = self._conn.execute(
            "SELECT * FROM commits WHERE commit_id = ?",
            (branch["head_commit_id"],),
        ).fetchone()
        if not head_row or not head_row["parent_commit_id"]:
            raise ValueError("Cannot undo root commit without a parent")
        parent_row = self._conn.execute(
            "SELECT * FROM commits WHERE commit_id = ?",
            (head_row["parent_commit_id"],),
        ).fetchone()
        return self.commit(
            branch_name,
            model_id=parent_row["model_id"],
            dataset_id=parent_row["dataset_id"],
            run_id=parent_row["run_id"],
            artifact_id=parent_row["artifact_id"],
            message=f"revert {head_row['commit_id']}",
            reverted_from_commit_id=head_row["commit_id"],
        )

    def commit_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM commits").fetchone()
        return int(row["cnt"])

    # ------------------------------------------------------------------
    # DF-148: Project-scoped immutable checkpoints, branches, and GC
    # ------------------------------------------------------------------

    def _ensure_fork_schema(self) -> None:
        if self._fork_schema_ready:
            return
        self._conn.executescript(_FORK_SCHEMA_SQL)
        self._conn.commit()
        self._fork_schema_ready = True

    @contextlib.contextmanager
    def _write_tx(self) -> Iterator[None]:
        if self._conn.in_transaction:
            self._conn.commit()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.execute("ROLLBACK")
            raise

    def _blob_path(self, sha256: str) -> tuple[str, Path]:
        digest = _validate_sha256(sha256)
        rel_path = f"sha256/{digest[:2]}/{digest}"
        return rel_path, self.blob_root / rel_path

    def _verify_existing_blob(self, path: Path, expected_sha256: str, expected_size: int | None = None) -> int:
        _check_no_symlink_in_dir(self.blob_root)
        _check_no_symlink_in_dir(self.blob_root / "sha256")
        _check_no_symlink_in_dir(path.parent)
        _check_no_symlink_in_dir(path)
        actual_sha, actual_size = _sha256_file(path)
        if actual_sha != expected_sha256 or (expected_size is not None and actual_size != expected_size):
            raise CheckpointIntegrityError(
                f"Existing immutable blob failed integrity check: {expected_sha256}"
            )
        return actual_size

    def _store_file_as_blob(
        self,
        src_path: Path | str,
        *,
        kind: str,
        staged_new: list[tuple[str, Path]],
    ) -> tuple[dict[str, Any], int]:
        source = Path(src_path)
        meta = source.lstat()
        if is_link_metadata(meta) or not stat.S_ISREG(meta.st_mode):
            raise CheckpointIntegrityError(
                f"Source artifact must be a regular non-symlink file: {source}"
            )

        _check_no_symlink_in_dir(self.blob_root)
        staging_dir = self.blob_root / ".staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        _check_no_symlink_in_dir(staging_dir)

        fd, tmp_name = tempfile.mkstemp(prefix=".blob.", suffix=".tmp", dir=str(staging_dir))
        tmp_path = Path(tmp_name)
        hasher = hashlib.sha256()
        total = 0
        try:
            with source.open("rb") as src_fh, os.fdopen(fd, "wb") as dst_fh:
                while True:
                    chunk = src_fh.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    dst_fh.write(chunk)
                    hasher.update(chunk)
                    total += len(chunk)
                dst_fh.flush()
                os.fsync(dst_fh.fileno())
            digest = hasher.hexdigest()
            rel_path, target = self._blob_path(digest)
            sha_root = self.blob_root / "sha256"
            _check_no_symlink_in_dir(sha_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            _check_no_symlink_in_dir(target.parent)
            _check_no_symlink_in_dir(target)

            if target.exists():
                self._verify_existing_blob(target, digest, total)
                _unlink_force(tmp_path)
                incremental = 0
            else:
                with contextlib.suppress(OSError):
                    os.chmod(tmp_path, 0o444)
                os.replace(tmp_path, target)
                staged_new.append((digest, target))
                incremental = total

            return (
                {
                    "kind": kind,
                    "name": source.name,
                    "sha256": digest,
                    "blob_digest": digest,
                    "size_bytes": total,
                    "storage": "managed_blob",
                    "rel_path": rel_path,
                    "source_ref": str(source.resolve()),
                },
                incremental,
            )
        except BaseException:
            _unlink_force(tmp_path)
            raise

    def _cleanup_staged_blobs(self, staged_new: list[tuple[str, Path]]) -> None:
        if not staged_new:
            return
        for digest, path in staged_new:
            row = None
            with contextlib.suppress(sqlite3.Error):
                row = self._conn.execute(
                    "SELECT 1 FROM fork_blobs WHERE sha256 = ?", (digest,)
                ).fetchone()
            if row is None:
                _unlink_force(path)

    def _record_blob_row(self, blob_meta: Mapping[str, Any], now: str) -> None:
        digest = blob_meta.get("blob_digest")
        if not digest:
            return
        self._conn.execute(
            "INSERT OR IGNORE INTO fork_blobs(sha256, size_bytes, rel_path, kind, created_at) VALUES(?,?,?,?,?)",
            (
                str(digest),
                int(blob_meta["size_bytes"]),
                str(blob_meta["rel_path"]),
                str(blob_meta.get("kind") or "artifact"),
                now,
            ),
        )

    def _normalize_base_model(self, base_model: Mapping[str, Any] | Path | str) -> dict[str, Any]:
        """Reference base model weights in place without copying multi-GB files."""
        if isinstance(base_model, (Path, str)):
            spec: Mapping[str, Any] = {"path": str(base_model), "model_id": Path(base_model).name}
        elif isinstance(base_model, Mapping):
            spec = base_model
        else:
            raise TypeError("base_model must be a mapping or file path")

        model_id = str(spec.get("model_id") or "").strip()
        if not model_id:
            raise ValueError("base_model.model_id is required")
        name = str(spec.get("name") or model_id)
        path_val = spec.get("path")
        supplied_sha = spec.get("sha256") or spec.get("digest")

        if path_val is not None:
            src = Path(path_val)
            actual_sha, size_bytes = _sha256_file(src)
            if supplied_sha is not None:
                expected = _validate_sha256(str(supplied_sha), "base_model.sha256")
                if actual_sha != expected:
                    raise CheckpointIntegrityError(
                        f"base_model sha256 mismatch for '{src}' (expected {expected}, got {actual_sha})"
                    )
            return {
                "model_id": model_id,
                "name": name,
                "ref": str(src.resolve()),
                "sha256": actual_sha,
                "size_bytes": size_bytes,
                "storage": "external_ref",
                "copied": False,
                "params_b": spec.get("params_b"),
                "license": spec.get("license"),
            }

        if supplied_sha is None:
            raise ValueError("base_model requires either 'path' or 'sha256'")
        digest = _validate_sha256(str(supplied_sha), "base_model.sha256")
        return {
            "model_id": model_id,
            "name": name,
            "ref": str(spec.get("ref") or model_id),
            "sha256": digest,
            "size_bytes": int(spec.get("size_bytes") or 0),
            "storage": "metadata_ref",
            "copied": False,
            "params_b": spec.get("params_b"),
            "license": spec.get("license"),
        }

    def _normalize_dataset(
        self,
        dataset: Mapping[str, Any],
        *,
        external_dataset_mode: str,
        staged_new: list[tuple[str, Path]],
    ) -> tuple[dict[str, Any], int]:
        if external_dataset_mode not in _VALID_EXTERNAL_DATASET_MODES:
            raise ValueError(f"Unsupported external_dataset_mode: {external_dataset_mode!r}")
        if not isinstance(dataset, Mapping):
            raise TypeError("dataset must be a mapping")
        version = str(dataset.get("version") or "").strip()
        split = str(dataset.get("split") or "").strip()
        if not version:
            raise ValueError("dataset.version is required")
        if not split:
            raise ValueError("dataset.split is required")
        name = str(dataset.get("name") or version)
        row_count = int(dataset.get("row_count") or 0)
        path_val = dataset.get("path")
        supplied_sha = dataset.get("sha256") or dataset.get("digest")

        if path_val is not None:
            src = Path(path_val)
            if external_dataset_mode == "snapshot":
                blob_meta, inc = self._store_file_as_blob(
                    src, kind="dataset_snapshot", staged_new=staged_new
                )
                if supplied_sha is not None:
                    expected = _validate_sha256(str(supplied_sha), "dataset.sha256")
                    if blob_meta["sha256"] != expected:
                        raise CheckpointIntegrityError(
                            f"dataset sha256 mismatch for '{src}'"
                        )
                return (
                    {
                        "name": name,
                        "version": version,
                        "split": split,
                        "row_count": row_count,
                        "sha256": blob_meta["sha256"],
                        "blob_digest": blob_meta["blob_digest"],
                        "size_bytes": blob_meta["size_bytes"],
                        "rel_path": blob_meta["rel_path"],
                        "storage": "managed_blob",
                        "source_kind": "snapshot",
                        "ref": str(src.resolve()),
                        "conditional_recovery": False,
                    },
                    inc,
                )

            actual_sha, size_bytes = _sha256_file(src)
            if supplied_sha is not None:
                expected = _validate_sha256(str(supplied_sha), "dataset.sha256")
                if actual_sha != expected:
                    raise CheckpointIntegrityError(f"dataset sha256 mismatch for '{src}'")
            source_kind = str(dataset.get("source_kind") or "external_mutable")
            return (
                {
                    "name": name,
                    "version": version,
                    "split": split,
                    "row_count": row_count,
                    "sha256": actual_sha,
                    "size_bytes": size_bytes,
                    "storage": "external_ref",
                    "source_kind": source_kind,
                    "ref": str(src.resolve()),
                    "conditional_recovery": source_kind == "external_mutable",
                },
                0,
            )

        if supplied_sha is None:
            raise ValueError("dataset requires either 'path' or 'sha256'")
        digest = _validate_sha256(str(supplied_sha), "dataset.sha256")
        source_kind = str(dataset.get("source_kind") or "metadata_ref")
        return (
            {
                "name": name,
                "version": version,
                "split": split,
                "row_count": row_count,
                "sha256": digest,
                "size_bytes": int(dataset.get("size_bytes") or 0),
                "storage": "metadata_ref",
                "source_kind": source_kind,
                "ref": str(dataset.get("ref") or f"{name}:{version}:{split}"),
                "conditional_recovery": source_kind == "external_mutable",
            },
            0,
        )

    def _normalize_ref_obj(
        self,
        *,
        path_val: Path | str | None,
        ref_val: Mapping[str, Any] | None,
        kind: str,
        staged_new: list[tuple[str, Path]],
    ) -> tuple[dict[str, Any] | None, int]:
        if path_val is not None:
            return self._store_file_as_blob(path_val, kind=kind, staged_new=staged_new)
        if ref_val is None:
            return None, 0
        if not isinstance(ref_val, Mapping):
            raise TypeError(f"{kind} ref must be a mapping")
        supplied_sha = ref_val.get("sha256") or ref_val.get("digest")
        if supplied_sha is None:
            raise ValueError(f"{kind} ref requires 'sha256' or 'digest'")
        digest = _validate_sha256(str(supplied_sha), f"{kind}.sha256")
        normalized = dict(ref_val)
        normalized["sha256"] = digest
        normalized.setdefault("kind", kind)
        normalized.setdefault("size_bytes", 0)
        normalized.setdefault("storage", "metadata_ref")
        return normalized, 0

    def _row_to_branch(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "branch_id": row["branch_id"],
            "project_id": row["project_id"],
            "branch_name": row["branch_name"],
            "head_checkpoint_id": row["head_checkpoint_id"],
            "forked_from_checkpoint_id": row["forked_from_checkpoint_id"],
            "forked_from_branch_id": row["forked_from_branch_id"],
            "revision": int(row["revision"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _row_to_checkpoint(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "checkpoint_id": row["checkpoint_id"],
            "project_id": row["project_id"],
            "branch_id": row["branch_id"],
            "parent_checkpoint_id": row["parent_checkpoint_id"],
            "commit_id": row["commit_id"],
            "name": row["name"],
            "is_draft": bool(row["is_draft"]),
            "content_digest": row["content_digest"],
            "dataset": json.loads(row["dataset_json"]),
            "base_model": json.loads(row["base_model_json"]),
            "adapter_ref": json.loads(row["adapter_ref_json"]) if row["adapter_ref_json"] else None,
            "config": json.loads(row["config_json"]),
            "config_digest": row["config_digest"],
            "run_id": row["run_id"],
            "output_artifacts": json.loads(row["output_artifacts_json"]),
            "resumable_state_ref": (
                json.loads(row["resumable_state_ref_json"])
                if row["resumable_state_ref_json"]
                else None
            ),
            "environment": json.loads(row["environment_json"]),
            "environment_digest": row["environment_digest"],
            "eval_evidence_ref": (
                json.loads(row["eval_evidence_ref_json"])
                if row["eval_evidence_ref_json"]
                else None
            ),
            "incremental_bytes_written": int(row["incremental_bytes_written"]),
            "created_at": row["created_at"],
        }

    def _check_idempotency(
        self,
        project_id: str,
        operation: str,
        idempotency_key: str | None,
        request_digest: str,
    ) -> dict[str, Any] | None:
        if idempotency_key is None:
            return None
        row = self._conn.execute(
            """
            SELECT request_digest, response_json
            FROM fork_idempotency
            WHERE project_id = ? AND operation = ? AND idempotency_key = ?
            """,
            (project_id, operation, idempotency_key),
        ).fetchone()
        if row is None:
            return None
        if row["request_digest"] != request_digest:
            raise IdempotencyConflictError(
                f"Idempotency key '{idempotency_key}' was already used with a different payload"
            )
        replayed = json.loads(row["response_json"])
        replayed["idempotent_replay"] = True
        return replayed

    def _record_idempotency(
        self,
        project_id: str,
        operation: str,
        idempotency_key: str | None,
        request_digest: str,
        response: Mapping[str, Any],
        now: str,
    ) -> None:
        if idempotency_key is None:
            return
        self._conn.execute(
            """
            INSERT INTO fork_idempotency(
                project_id, operation, idempotency_key, request_digest, response_json, created_at
            ) VALUES(?,?,?,?,?,?)
            """,
            (project_id, operation, idempotency_key, request_digest, _canonical_json(response), now),
        )

    def _sync_commit_row(
        self,
        *,
        project_id: str,
        branch_id: str,
        parent_checkpoint_id: str | None,
        base_model: Mapping[str, Any],
        dataset: Mapping[str, Any],
        run_id: str | None,
        primary_artifact: Mapping[str, Any] | None,
        extra_artifacts: Sequence[Mapping[str, Any]],
        message: str,
        eval_evidence_ref: Mapping[str, Any] | None,
        checkpoint_id: str,
        now: str,
    ) -> str:
        scoped_model_id = f"{project_id}:{base_model['model_id']}"
        self._conn.execute(
            "INSERT OR IGNORE INTO models(model_id, name, base_model, params_b, license, created_at) VALUES(?,?,?,?,?,?)",
            (
                scoped_model_id,
                str(base_model["name"]),
                str(base_model["ref"]),
                base_model.get("params_b"),
                base_model.get("license"),
                now,
            ),
        )
        dataset_id = f"ds_{dataset['sha256'][:16]}"
        self._conn.execute(
            "INSERT OR IGNORE INTO datasets(dataset_id, name, sha256, row_count, created_at) VALUES(?,?,?,?,?)",
            (
                dataset_id,
                str(dataset["name"]),
                str(dataset["sha256"]),
                int(dataset.get("row_count") or 0),
                now,
            ),
        )
        scoped_run_id: str | None = None
        if run_id:
            scoped_run_id = f"{project_id}:{run_id}"
            self._conn.execute(
                "INSERT OR IGNORE INTO runs(run_id, model_id, dataset_id, config_json, status, created_at) VALUES(?,?,?,?,?,?)",
                (scoped_run_id, scoped_model_id, dataset_id, "{}", "completed", now),
            )
        artifact_id: str | None = None
        for art in ([primary_artifact] if primary_artifact else []) + list(extra_artifacts):
            if not isinstance(art, Mapping) or not art.get("sha256"):
                continue
            aid = f"art_{art['sha256'][:16]}"
            self._conn.execute(
                "INSERT OR IGNORE INTO artifacts(artifact_id, run_id, kind, sha256, size_bytes, created_at) VALUES(?,?,?,?,?,?)",
                (
                    aid,
                    scoped_run_id,
                    str(art.get("kind") or "artifact"),
                    str(art["sha256"]),
                    int(art.get("size_bytes") or 0),
                    now,
                ),
            )
            if artifact_id is None:
                artifact_id = aid

        internal_branch = f"fork:{branch_id}"
        self._conn.execute(
            "INSERT OR IGNORE INTO branches(branch_name, head_commit_id, created_at) VALUES(?,?,?)",
            (internal_branch, None, now),
        )
        parent_commit_id: str | None = None
        if parent_checkpoint_id is not None:
            parent_row = self._conn.execute(
                "SELECT commit_id FROM fork_checkpoints WHERE checkpoint_id = ?",
                (parent_checkpoint_id,),
            ).fetchone()
            if parent_row is not None:
                parent_commit_id = parent_row["commit_id"]

        commit_id = _make_id(
            "cmt",
            {
                "checkpoint_id": checkpoint_id,
                "project_id": project_id,
                "branch_id": branch_id,
                "parent_commit_id": parent_commit_id,
                "at": now,
            },
        )
        self._conn.execute(
            """
            INSERT INTO commits(
                commit_id, branch_name, parent_commit_id, model_id,
                dataset_id, run_id, artifact_id, message, reverted_from_commit_id, created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
            (
                commit_id,
                internal_branch,
                parent_commit_id,
                scoped_model_id,
                dataset_id,
                scoped_run_id,
                artifact_id,
                message,
                None,
                now,
            ),
        )
        self._conn.execute(
            "UPDATE branches SET head_commit_id = ? WHERE branch_name = ?",
            (commit_id, internal_branch),
        )
        if (
            isinstance(eval_evidence_ref, Mapping)
            and isinstance(eval_evidence_ref.get("metric_name"), str)
            and isinstance(eval_evidence_ref.get("metric_value"), (int, float))
            and not isinstance(eval_evidence_ref.get("metric_value"), bool)
        ):
            eval_id = f"eval_{checkpoint_id}_{eval_evidence_ref['metric_name']}"
            self._conn.execute(
                "INSERT OR IGNORE INTO evaluations(eval_id, commit_id, metric_name, metric_value, split_name, created_at) VALUES(?,?,?,?,?,?)",
                (
                    eval_id,
                    commit_id,
                    str(eval_evidence_ref["metric_name"]),
                    float(eval_evidence_ref["metric_value"]),
                    str(eval_evidence_ref.get("split_name") or "held_out"),
                    now,
                ),
            )
        return commit_id

    def create_fork_branch(
        self,
        project_id: str,
        branch_name: str,
        *,
        from_checkpoint_id: str | None = None,
        idempotency_key: str | None = None,
        create_draft: bool = False,
        draft_name: str | None = None,
        draft_config_patch: Mapping[str, Any] | None = None,
        source_branch_name: str | None = None,
        expected_source_head_checkpoint_id: Any = _UNSET,
    ) -> dict[str, Any]:
        """Create a project-scoped mutable branch pointer (optionally forked from any checkpoint)."""
        pid = _validate_project_id(project_id)
        bname = _validate_branch_name(branch_name)
        idem_key = _validate_idempotency_key(idempotency_key)
        self._ensure_fork_schema()

        if create_draft and from_checkpoint_id is None:
            raise ValueError("create_draft=True requires from_checkpoint_id")

        request_payload = {
            "project_id": pid,
            "branch_name": bname,
            "from_checkpoint_id": from_checkpoint_id,
            "create_draft": bool(create_draft),
            "draft_name": draft_name,
            "draft_config_patch": dict(draft_config_patch) if draft_config_patch else None,
            "source_branch_name": source_branch_name,
            "expected_source_head_checkpoint_id": (
                None
                if expected_source_head_checkpoint_id is None
                else (
                    "__UNSET__"
                    if expected_source_head_checkpoint_id is _UNSET
                    else expected_source_head_checkpoint_id
                )
            ),
        }
        request_digest = _sha256_json(request_payload)

        with self._write_tx():
            replayed = self._check_idempotency(pid, "create_fork_branch", idem_key, request_digest)
            if replayed is not None:
                return replayed

            existing = self._conn.execute(
                "SELECT 1 FROM fork_branches WHERE project_id = ? AND branch_name = ?",
                (pid, bname),
            ).fetchone()
            if existing is not None:
                raise DuplicateBranchError(
                    f"Branch '{bname}' already exists in project '{pid}'"
                )

            forked_from_branch_id: str | None = None
            if source_branch_name is not None:
                src_name = _validate_branch_name(source_branch_name)
                src_branch = self._conn.execute(
                    "SELECT * FROM fork_branches WHERE project_id = ? AND branch_name = ?",
                    (pid, src_name),
                ).fetchone()
                if src_branch is None:
                    raise KeyError(f"Unknown source branch '{src_name}' in project '{pid}'")
                if (
                    expected_source_head_checkpoint_id is not _UNSET
                    and src_branch["head_checkpoint_id"] != expected_source_head_checkpoint_id
                ):
                    raise HeadConflictError(
                        f"Source branch '{src_name}' head changed "
                        f"(expected {expected_source_head_checkpoint_id!r}, got {src_branch['head_checkpoint_id']!r})"
                    )
                forked_from_branch_id = src_branch["branch_id"]

            src_ckpt: sqlite3.Row | None = None
            if from_checkpoint_id is not None:
                src_ckpt = self._conn.execute(
                    "SELECT * FROM fork_checkpoints WHERE checkpoint_id = ?",
                    (from_checkpoint_id,),
                ).fetchone()
                if src_ckpt is None:
                    raise KeyError(f"Unknown checkpoint '{from_checkpoint_id}'")
                if src_ckpt["project_id"] != pid:
                    raise ProjectScopeError(
                        f"Checkpoint '{from_checkpoint_id}' does not belong to project '{pid}'"
                    )
                if forked_from_branch_id is None:
                    forked_from_branch_id = src_ckpt["branch_id"]

            now = _utc_now()
            branch_id = f"br_{uuid.uuid4().hex[:16]}"
            head_checkpoint_id = from_checkpoint_id
            draft_checkpoint_id: str | None = None

            self._conn.execute(
                """
                INSERT INTO fork_branches(
                    branch_id, project_id, branch_name, head_checkpoint_id,
                    forked_from_checkpoint_id, forked_from_branch_id, revision, created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?)
                """,
                (
                    branch_id,
                    pid,
                    bname,
                    head_checkpoint_id,
                    from_checkpoint_id,
                    forked_from_branch_id,
                    0,
                    now,
                    now,
                ),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO branches(branch_name, head_commit_id, created_at) VALUES(?,?,?)",
                (f"fork:{branch_id}", None, now),
            )

            if create_draft and src_ckpt is not None:
                src_data = self._row_to_checkpoint(src_ckpt)
                merged_config = dict(src_data["config"])
                if draft_config_patch:
                    merged_config.update(dict(draft_config_patch))
                config_digest = _sha256_json(merged_config)
                env_dict = src_data["environment"]
                env_digest = src_data["environment_digest"]
                draft_manifest = {
                    "project_id": pid,
                    "is_draft": True,
                    "dataset": src_data["dataset"],
                    "base_model": src_data["base_model"],
                    "adapter_ref": src_data["adapter_ref"],
                    "config_digest": config_digest,
                    "output_artifacts": src_data["output_artifacts"],
                    "resumable_state_ref": src_data["resumable_state_ref"],
                    "environment_digest": env_digest,
                    "eval_evidence_ref": None,
                }
                content_digest = _sha256_json(draft_manifest)
                draft_checkpoint_id = f"ckpt_{_sha256_json({'p': pid, 'parent': from_checkpoint_id, 'd': content_digest, 'draft': True, 'br': branch_id})[:20]}"
                commit_id = self._sync_commit_row(
                    project_id=pid,
                    branch_id=branch_id,
                    parent_checkpoint_id=from_checkpoint_id,
                    base_model=src_data["base_model"],
                    dataset=src_data["dataset"],
                    run_id=None,
                    primary_artifact=src_data["adapter_ref"],
                    extra_artifacts=src_data["output_artifacts"],
                    message=draft_name or f"draft from {from_checkpoint_id}",
                    eval_evidence_ref=None,
                    checkpoint_id=draft_checkpoint_id,
                    now=now,
                )
                self._conn.execute(
                    """
                    INSERT INTO fork_checkpoints(
                        checkpoint_id, project_id, branch_id, parent_checkpoint_id, commit_id,
                        name, is_draft, content_digest, dataset_json, base_model_json,
                        adapter_ref_json, config_json, config_digest, run_id,
                        output_artifacts_json, resumable_state_ref_json, environment_json,
                        environment_digest, eval_evidence_ref_json, incremental_bytes_written, created_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        draft_checkpoint_id,
                        pid,
                        branch_id,
                        from_checkpoint_id,
                        commit_id,
                        draft_name or f"Draft ({bname})",
                        1,
                        content_digest,
                        _canonical_json(src_data["dataset"]),
                        _canonical_json(src_data["base_model"]),
                        _canonical_json(src_data["adapter_ref"]) if src_data["adapter_ref"] else None,
                        _canonical_json(merged_config),
                        config_digest,
                        None,
                        _canonical_json(src_data["output_artifacts"]),
                        (
                            _canonical_json(src_data["resumable_state_ref"])
                            if src_data["resumable_state_ref"]
                            else None
                        ),
                        _canonical_json(env_dict),
                        env_digest,
                        None,
                        0,
                        now,
                    ),
                )
                self._conn.execute(
                    "UPDATE fork_branches SET head_checkpoint_id = ?, revision = 1, updated_at = ? WHERE branch_id = ?",
                    (draft_checkpoint_id, now, branch_id),
                )
                head_checkpoint_id = draft_checkpoint_id

            result: dict[str, Any] = {
                "branch_id": branch_id,
                "project_id": pid,
                "branch_name": bname,
                "head_checkpoint_id": head_checkpoint_id,
                "forked_from_checkpoint_id": from_checkpoint_id,
                "forked_from_branch_id": forked_from_branch_id,
                "draft_checkpoint_id": draft_checkpoint_id,
                "incremental_bytes_written": 0,
                "idempotent_replay": False,
                "revision": 1 if draft_checkpoint_id else 0,
            }
            self._record_idempotency(pid, "create_fork_branch", idem_key, request_digest, result, now)
            return result

    def fork_branch(
        self,
        project_id: str,
        branch_name: str,
        from_checkpoint_id: str,
        *,
        idempotency_key: str | None = None,
        create_draft: bool = False,
        draft_name: str | None = None,
        draft_config_patch: Mapping[str, Any] | None = None,
        source_branch_name: str | None = None,
        expected_source_head_checkpoint_id: Any = _UNSET,
    ) -> dict[str, Any]:
        """Fork a new branch pointing to any historical checkpoint without copying base weights."""
        if not from_checkpoint_id:
            raise ValueError("from_checkpoint_id is required to fork a branch")
        return self.create_fork_branch(
            project_id,
            branch_name,
            from_checkpoint_id=from_checkpoint_id,
            idempotency_key=idempotency_key,
            create_draft=create_draft,
            draft_name=draft_name,
            draft_config_patch=draft_config_patch,
            source_branch_name=source_branch_name,
            expected_source_head_checkpoint_id=expected_source_head_checkpoint_id,
        )

    def save_checkpoint(
        self,
        project_id: str,
        branch_name: str,
        *,
        dataset: Mapping[str, Any],
        base_model: Mapping[str, Any] | Path | str,
        adapter_path: Path | str | None = None,
        adapter_ref: Mapping[str, Any] | None = None,
        config: Mapping[str, Any] | None = None,
        run_id: str | None = None,
        output_files: Sequence[Path | str] | None = None,
        output_artifacts: Sequence[Mapping[str, Any]] | None = None,
        resumable_state_path: Path | str | None = None,
        resumable_state_ref: Mapping[str, Any] | None = None,
        environment: Mapping[str, Any] | None = None,
        eval_evidence_ref: Mapping[str, Any] | None = None,
        name: str | None = None,
        message: str | None = None,
        is_draft: bool = False,
        expected_head_checkpoint_id: Any = _UNSET,
        idempotency_key: str | None = None,
        reuse_if_unchanged: bool = True,
        external_dataset_mode: str = "ref_conditional",
        auto_create_branch: bool = False,
    ) -> dict[str, Any]:
        """Atomically persist an immutable checkpoint and advance the project-scoped branch head."""
        pid = _validate_project_id(project_id)
        bname = _validate_branch_name(branch_name)
        idem_key = _validate_idempotency_key(idempotency_key)
        self._ensure_fork_schema()

        staged_new: list[tuple[str, Path]] = []
        incremental_bytes = 0
        try:
            # Stage & validate external files before acquiring the SQLite write lock.
            norm_base = self._normalize_base_model(base_model)
            norm_dataset, ds_inc = self._normalize_dataset(
                dataset,
                external_dataset_mode=external_dataset_mode,
                staged_new=staged_new,
            )
            incremental_bytes += ds_inc

            norm_adapter, ad_inc = self._normalize_ref_obj(
                path_val=adapter_path,
                ref_val=adapter_ref,
                kind="adapter",
                staged_new=staged_new,
            )
            incremental_bytes += ad_inc

            norm_resume, rs_inc = self._normalize_ref_obj(
                path_val=resumable_state_path,
                ref_val=resumable_state_ref,
                kind="resumable_state",
                staged_new=staged_new,
            )
            incremental_bytes += rs_inc

            norm_outputs: list[dict[str, Any]] = []
            for fpath in output_files or ():
                out_meta, out_inc = self._store_file_as_blob(
                    fpath, kind="output", staged_new=staged_new
                )
                norm_outputs.append(out_meta)
                incremental_bytes += out_inc
            for item in output_artifacts or ():
                if not isinstance(item, Mapping):
                    raise TypeError("output_artifacts items must be mappings")
                supplied_sha = item.get("sha256") or item.get("digest")
                if not supplied_sha:
                    raise ValueError("output_artifacts item requires 'sha256' or 'digest'")
                copy_item = dict(item)
                copy_item["sha256"] = _validate_sha256(str(supplied_sha), "output_artifact.sha256")
                copy_item.setdefault("kind", "output")
                copy_item.setdefault("size_bytes", 0)
                copy_item.setdefault("storage", "metadata_ref")
                norm_outputs.append(copy_item)
            norm_outputs.sort(key=lambda o: (str(o.get("name") or ""), str(o.get("sha256") or "")))

            norm_config = dict(config or {})
            config_digest = _sha256_json(norm_config)
            norm_env = dict(environment or {})
            env_digest = _sha256_json(norm_env)
            norm_eval = dict(eval_evidence_ref) if eval_evidence_ref is not None else None

            manifest = {
                "project_id": pid,
                "is_draft": bool(is_draft),
                "dataset": {
                    "version": norm_dataset["version"],
                    "split": norm_dataset["split"],
                    "sha256": norm_dataset["sha256"],
                    "source_kind": norm_dataset["source_kind"],
                },
                "base_model": {
                    "model_id": norm_base["model_id"],
                    "sha256": norm_base["sha256"],
                },
                "adapter_ref": (
                    {"sha256": norm_adapter["sha256"], "size_bytes": norm_adapter["size_bytes"]}
                    if norm_adapter
                    else None
                ),
                "config_digest": config_digest,
                "output_artifacts": [
                    {"name": o.get("name"), "sha256": o["sha256"], "size_bytes": o.get("size_bytes", 0)}
                    for o in norm_outputs
                ],
                "resumable_state_ref": (
                    {"sha256": norm_resume["sha256"], "step": norm_resume.get("step")}
                    if norm_resume
                    else None
                ),
                "environment_digest": env_digest,
                "eval_evidence_ref": norm_eval,
            }
            content_digest = _sha256_json(manifest)

            request_payload = {
                "project_id": pid,
                "branch_name": bname,
                "expected_head_checkpoint_id": (
                    None
                    if expected_head_checkpoint_id is None
                    else (
                        "__UNSET__"
                        if expected_head_checkpoint_id is _UNSET
                        else expected_head_checkpoint_id
                    )
                ),
                "content_digest": content_digest,
                "run_id": run_id,
                "name": name,
                "message": message,
                "is_draft": bool(is_draft),
            }
            request_digest = _sha256_json(request_payload)

            with self._write_tx():
                replayed = self._check_idempotency(pid, "save_checkpoint", idem_key, request_digest)
                if replayed is not None:
                    return replayed

                # Verify every staged managed blob still exists inside the write transaction.
                for digest, bpath in staged_new:
                    if not bpath.is_file():
                        raise CheckpointIntegrityError(
                            f"Staged blob vanished before commit: {digest}"
                        )

                branch = self._conn.execute(
                    "SELECT * FROM fork_branches WHERE project_id = ? AND branch_name = ?",
                    (pid, bname),
                ).fetchone()
                now = _utc_now()
                if branch is None:
                    if not auto_create_branch:
                        raise KeyError(f"Unknown branch '{bname}' in project '{pid}'")
                    if expected_head_checkpoint_id not in (_UNSET, None):
                        raise HeadConflictError(
                            f"Branch '{bname}' does not exist (expected head {expected_head_checkpoint_id!r})"
                        )
                    branch_id = f"br_{uuid.uuid4().hex[:16]}"
                    self._conn.execute(
                        """
                        INSERT INTO fork_branches(
                            branch_id, project_id, branch_name, head_checkpoint_id,
                            forked_from_checkpoint_id, forked_from_branch_id, revision, created_at, updated_at
                        ) VALUES(?,?,?,?,?,?,?,?,?)
                        """,
                        (branch_id, pid, bname, None, None, None, 0, now, now),
                    )
                    self._conn.execute(
                        "INSERT OR IGNORE INTO branches(branch_name, head_commit_id, created_at) VALUES(?,?,?)",
                        (f"fork:{branch_id}", None, now),
                    )
                    parent_checkpoint_id = None
                    revision = 0
                else:
                    branch_id = branch["branch_id"]
                    parent_checkpoint_id = branch["head_checkpoint_id"]
                    revision = int(branch["revision"])
                    if (
                        expected_head_checkpoint_id is not _UNSET
                        and parent_checkpoint_id != expected_head_checkpoint_id
                    ):
                        raise HeadConflictError(
                            f"Branch '{bname}' head mismatch "
                            f"(expected {expected_head_checkpoint_id!r}, got {parent_checkpoint_id!r})"
                        )

                # Reuse unchanged checkpoint row when content digest matches head or same parent.
                if reuse_if_unchanged:
                    head_match = None
                    if parent_checkpoint_id is not None:
                        head_match = self._conn.execute(
                            """
                            SELECT * FROM fork_checkpoints
                            WHERE checkpoint_id = ? AND project_id = ?
                              AND content_digest = ? AND is_draft = ?
                            """,
                            (parent_checkpoint_id, pid, content_digest, int(bool(is_draft))),
                        ).fetchone()
                    same_parent_match = head_match or self._conn.execute(
                        """
                        SELECT * FROM fork_checkpoints
                        WHERE project_id = ? AND parent_checkpoint_id IS ?
                          AND content_digest = ? AND is_draft = ?
                        ORDER BY created_at ASC LIMIT 1
                        """,
                        (pid, parent_checkpoint_id, content_digest, int(bool(is_draft))),
                    ).fetchone()
                    if same_parent_match is not None:
                        reused_id = same_parent_match["checkpoint_id"]
                        if reused_id != parent_checkpoint_id:
                            revision += 1
                            self._conn.execute(
                                "UPDATE fork_branches SET head_checkpoint_id = ?, revision = ?, updated_at = ? WHERE branch_id = ?",
                                (reused_id, revision, now, branch_id),
                            )
                        result = {
                            "checkpoint_id": reused_id,
                            "project_id": pid,
                            "branch_id": branch_id,
                            "branch_name": bname,
                            "parent_checkpoint_id": same_parent_match["parent_checkpoint_id"],
                            "commit_id": same_parent_match["commit_id"],
                            "content_digest": content_digest,
                            "reused": True,
                            "idempotent_replay": False,
                            "incremental_bytes_written": 0,
                            "revision": revision,
                        }
                        self._record_idempotency(pid, "save_checkpoint", idem_key, request_digest, result, now)
                        return result

                # Record managed blob metadata rows in the same transaction as the checkpoint.
                if norm_dataset.get("blob_digest"):
                    self._record_blob_row(norm_dataset, now)
                if norm_adapter and norm_adapter.get("blob_digest"):
                    self._record_blob_row(norm_adapter, now)
                if norm_resume and norm_resume.get("blob_digest"):
                    self._record_blob_row(norm_resume, now)
                for out_item in norm_outputs:
                    if out_item.get("blob_digest"):
                        self._record_blob_row(out_item, now)

                checkpoint_id = f"ckpt_{_sha256_json({'p': pid, 'parent': parent_checkpoint_id, 'd': content_digest, 'draft': bool(is_draft)})[:20]}"
                if self._conn.execute(
                    "SELECT 1 FROM fork_checkpoints WHERE checkpoint_id = ?",
                    (checkpoint_id,),
                ).fetchone():
                    checkpoint_id = f"ckpt_{uuid.uuid4().hex[:20]}"

                extra_arts = list(norm_outputs)
                if norm_resume is not None:
                    extra_arts.append(norm_resume)
                commit_id = self._sync_commit_row(
                    project_id=pid,
                    branch_id=branch_id,
                    parent_checkpoint_id=parent_checkpoint_id,
                    base_model=norm_base,
                    dataset=norm_dataset,
                    run_id=run_id,
                    primary_artifact=norm_adapter,
                    extra_artifacts=extra_arts,
                    message=message or name or f"checkpoint {content_digest[:12]}",
                    eval_evidence_ref=norm_eval,
                    checkpoint_id=checkpoint_id,
                    now=now,
                )

                self._conn.execute(
                    """
                    INSERT INTO fork_checkpoints(
                        checkpoint_id, project_id, branch_id, parent_checkpoint_id, commit_id,
                        name, is_draft, content_digest, dataset_json, base_model_json,
                        adapter_ref_json, config_json, config_digest, run_id,
                        output_artifacts_json, resumable_state_ref_json, environment_json,
                        environment_digest, eval_evidence_ref_json, incremental_bytes_written, created_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        checkpoint_id,
                        pid,
                        branch_id,
                        parent_checkpoint_id,
                        commit_id,
                        name,
                        int(bool(is_draft)),
                        content_digest,
                        _canonical_json(norm_dataset),
                        _canonical_json(norm_base),
                        _canonical_json(norm_adapter) if norm_adapter else None,
                        _canonical_json(norm_config),
                        config_digest,
                        run_id,
                        _canonical_json(norm_outputs),
                        _canonical_json(norm_resume) if norm_resume else None,
                        _canonical_json(norm_env),
                        env_digest,
                        _canonical_json(norm_eval) if norm_eval else None,
                        incremental_bytes,
                        now,
                    ),
                )
                revision += 1
                self._conn.execute(
                    "UPDATE fork_branches SET head_checkpoint_id = ?, revision = ?, updated_at = ? WHERE branch_id = ?",
                    (checkpoint_id, revision, now, branch_id),
                )
                result = {
                    "checkpoint_id": checkpoint_id,
                    "project_id": pid,
                    "branch_id": branch_id,
                    "branch_name": bname,
                    "parent_checkpoint_id": parent_checkpoint_id,
                    "commit_id": commit_id,
                    "content_digest": content_digest,
                    "reused": False,
                    "idempotent_replay": False,
                    "incremental_bytes_written": incremental_bytes,
                    "revision": revision,
                }
                self._record_idempotency(pid, "save_checkpoint", idem_key, request_digest, result, now)
                return result
        except BaseException:
            self._cleanup_staged_blobs(staged_new)
            raise

    def get_branch(self, project_id: str, branch_name: str) -> dict[str, Any]:
        pid = _validate_project_id(project_id)
        bname = _validate_branch_name(branch_name)
        self._ensure_fork_schema()
        row = self._conn.execute(
            "SELECT * FROM fork_branches WHERE project_id = ? AND branch_name = ?",
            (pid, bname),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown branch '{bname}' in project '{pid}'")
        return self._row_to_branch(row)

    def list_branches(self, project_id: str) -> list[dict[str, Any]]:
        pid = _validate_project_id(project_id)
        self._ensure_fork_schema()
        rows = self._conn.execute(
            "SELECT * FROM fork_branches WHERE project_id = ? ORDER BY created_at ASC, branch_name ASC",
            (pid,),
        ).fetchall()
        return [self._row_to_branch(r) for r in rows]

    def get_checkpoint(self, project_id: str, checkpoint_id: str) -> dict[str, Any]:
        pid = _validate_project_id(project_id)
        self._ensure_fork_schema()
        row = self._conn.execute(
            "SELECT * FROM fork_checkpoints WHERE checkpoint_id = ?",
            (checkpoint_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown checkpoint '{checkpoint_id}'")
        if row["project_id"] != pid:
            raise ProjectScopeError(
                f"Checkpoint '{checkpoint_id}' does not belong to project '{pid}'"
            )
        return self._row_to_checkpoint(row)

    def list_checkpoints(
        self,
        project_id: str,
        *,
        branch_name: str | None = None,
        include_drafts: bool = True,
    ) -> list[dict[str, Any]]:
        """Return full project or branch checkpoint history (never truncated)."""
        pid = _validate_project_id(project_id)
        self._ensure_fork_schema()
        if branch_name is not None:
            branch = self.get_branch(pid, branch_name)
            if not branch["head_checkpoint_id"]:
                return []
            chain = self.trace_checkpoint_ancestry(pid, branch["head_checkpoint_id"])
            if not include_drafts:
                return [c for c in chain if not c["is_draft"]]
            return chain

        if include_drafts:
            rows = self._conn.execute(
                "SELECT * FROM fork_checkpoints WHERE project_id = ? ORDER BY rowid DESC",
                (pid,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM fork_checkpoints WHERE project_id = ? AND is_draft = 0 ORDER BY rowid DESC",
                (pid,),
            ).fetchall()
        return [self._row_to_checkpoint(r) for r in rows]

    def trace_checkpoint_ancestry(self, project_id: str, checkpoint_id: str) -> list[dict[str, Any]]:
        pid = _validate_project_id(project_id)
        self._ensure_fork_schema()
        chain: list[dict[str, Any]] = []
        current: str | None = checkpoint_id
        seen: set[str] = set()
        while current is not None:
            if current in seen:
                raise ValueError(f"Checkpoint ancestry cycle at '{current}'")
            seen.add(current)
            ckpt = self.get_checkpoint(pid, current)
            chain.append(ckpt)
            current = ckpt["parent_checkpoint_id"]
        return chain

    def verify_checkpoint_integrity(
        self,
        project_id: str,
        checkpoint_id: str,
        *,
        check_hashes: bool = True,
    ) -> dict[str, Any]:
        """Verify referenced managed blobs and external file refs without silent fallback."""
        ckpt = self.get_checkpoint(project_id, checkpoint_id)
        missing: list[dict[str, Any]] = []
        mismatched: list[dict[str, Any]] = []
        checked: list[str] = []

        def _check_entry(label: str, obj: Mapping[str, Any] | None) -> None:
            if not obj:
                return
            storage = obj.get("storage")
            expected_sha = obj.get("sha256")
            expected_size = obj.get("size_bytes")
            if storage == "managed_blob" or obj.get("blob_digest"):
                digest = str(obj.get("blob_digest") or expected_sha)
                _, path = self._blob_path(digest)
                checked.append(label)
                if not path.exists():
                    missing.append({"component": label, "sha256": digest, "storage": "managed_blob"})
                    return
                if check_hashes:
                    try:
                        self._verify_existing_blob(path, digest, expected_size)
                    except (CheckpointIntegrityError, OSError) as exc:
                        mismatched.append({"component": label, "sha256": digest, "error": str(exc)})
            elif storage == "external_ref" and obj.get("ref"):
                path = Path(str(obj["ref"]))
                checked.append(label)
                if not path.exists():
                    missing.append({"component": label, "ref": str(path), "storage": "external_ref"})
                    return
                if check_hashes and expected_sha:
                    try:
                        actual_sha, actual_size = _sha256_file(path)
                        if actual_sha != expected_sha or (
                            expected_size is not None and actual_size != expected_size
                        ):
                            mismatched.append(
                                {
                                    "component": label,
                                    "ref": str(path),
                                    "expected_sha256": expected_sha,
                                    "actual_sha256": actual_sha,
                                }
                            )
                    except (CheckpointIntegrityError, OSError) as exc:
                        mismatched.append({"component": label, "ref": str(path), "error": str(exc)})

        _check_entry("base_model", ckpt["base_model"])
        _check_entry("dataset", ckpt["dataset"])
        _check_entry("adapter_ref", ckpt["adapter_ref"])
        _check_entry("resumable_state_ref", ckpt["resumable_state_ref"])
        for idx, out in enumerate(ckpt["output_artifacts"]):
            _check_entry(f"output_artifacts[{idx}]", out)

        return {
            "ok": not missing and not mismatched,
            "checkpoint_id": ckpt["checkpoint_id"],
            "project_id": ckpt["project_id"],
            "missing": missing,
            "mismatched": mismatched,
            "checked": checked,
            "conditional_recovery": bool(ckpt["dataset"].get("conditional_recovery", False)),
        }

    def checkout_checkpoint(
        self,
        project_id: str,
        ref: str,
        *,
        verify_integrity: bool = True,
    ) -> dict[str, Any]:
        """Resolve a project-scoped branch name or checkpoint_id without mutating serving state."""
        pid = _validate_project_id(project_id)
        self._ensure_fork_schema()
        branch = self._conn.execute(
            "SELECT head_checkpoint_id FROM fork_branches WHERE project_id = ? AND branch_name = ?",
            (pid, ref),
        ).fetchone()
        if branch is not None:
            if not branch["head_checkpoint_id"]:
                raise KeyError(f"Branch '{ref}' in project '{pid}' has no checkpoints yet")
            ckpt_id = branch["head_checkpoint_id"]
        else:
            ckpt_id = ref
        ckpt = self.get_checkpoint(pid, ckpt_id)
        if verify_integrity:
            ckpt["integrity"] = self.verify_checkpoint_integrity(pid, ckpt_id)
        return ckpt

    def checkpoint_count(self, project_id: str | None = None) -> int:
        self._ensure_fork_schema()
        if project_id is None:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM fork_checkpoints").fetchone()
        else:
            pid = _validate_project_id(project_id)
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM fork_checkpoints WHERE project_id = ?",
                (pid,),
            ).fetchone()
        return int(row["cnt"])

    def pin_blob(
        self,
        project_id: str,
        blob_digest: str,
        *,
        owner_kind: str,
        owner_id: str,
    ) -> str:
        """Pin a managed blob digest so GC will refuse to delete it."""
        pid = _validate_project_id(project_id)
        digest = _validate_sha256(blob_digest, "blob_digest")
        if owner_kind not in _VALID_PIN_OWNERS:
            raise ValueError(f"Invalid owner_kind: {owner_kind!r}")
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("owner_id must be a non-empty string")
        self._ensure_fork_schema()
        pin_id = f"pin_{uuid.uuid4().hex[:16]}"
        self._conn.execute(
            "INSERT INTO fork_pins(pin_id, project_id, blob_digest, owner_kind, owner_id, created_at) VALUES(?,?,?,?,?,?)",
            (pin_id, pid, digest, owner_kind, owner_id.strip(), _utc_now()),
        )
        self._conn.commit()
        return pin_id

    def unpin_blob(self, pin_id: str) -> bool:
        self._ensure_fork_schema()
        cur = self._conn.execute("DELETE FROM fork_pins WHERE pin_id = ?", (pin_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def pin_checkpoint_blobs(
        self,
        project_id: str,
        checkpoint_id: str,
        *,
        owner_kind: str,
        owner_id: str,
    ) -> list[str]:
        ckpt = self.get_checkpoint(project_id, checkpoint_id)
        digests = sorted(_collect_managed_digests(ckpt))
        return [
            self.pin_blob(project_id, d, owner_kind=owner_kind, owner_id=owner_id)
            for d in digests
        ]

    def _protected_blob_digests(
        self,
        extra_protected_digests: Iterable[str] = (),
    ) -> set[str]:
        protected: set[str] = set()
        for row in self._conn.execute(
            "SELECT dataset_json, adapter_ref_json, output_artifacts_json, resumable_state_ref_json FROM fork_checkpoints"
        ).fetchall():
            rec = {
                "dataset": json.loads(row["dataset_json"]),
                "adapter_ref": json.loads(row["adapter_ref_json"]) if row["adapter_ref_json"] else None,
                "output_artifacts": json.loads(row["output_artifacts_json"]),
                "resumable_state_ref": (
                    json.loads(row["resumable_state_ref_json"])
                    if row["resumable_state_ref_json"]
                    else None
                ),
            }
            protected.update(_collect_managed_digests(rec))

        for row in self._conn.execute("SELECT sha256 FROM artifacts").fetchall():
            sha = str(row["sha256"]).lower()
            if _SHA256_RE.fullmatch(sha):
                protected.add(sha)

        for row in self._conn.execute(
            "SELECT a.sha256 FROM artifacts a JOIN runs r ON r.run_id = a.run_id WHERE lower(r.status) IN (?,?,?,?)",
            tuple(_ACTIVE_RUN_STATUSES),
        ).fetchall():
            sha = str(row["sha256"]).lower()
            if _SHA256_RE.fullmatch(sha):
                protected.add(sha)

        for row in self._conn.execute("SELECT blob_digest FROM fork_pins").fetchall():
            protected.add(str(row["blob_digest"]).lower())

        for extra in extra_protected_digests:
            protected.add(_validate_sha256(extra, "extra_protected_digest"))
        return protected

    def gc_unreferenced_blobs(
        self,
        *,
        dry_run: bool = False,
        extra_protected_digests: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Remove unreferenced blobs from managed storage while protecting all live refs."""
        self._ensure_fork_schema()
        with self._write_tx():
            protected = self._protected_blob_digests(extra_protected_digests)
            removed_digests: list[str] = []
            removed_bytes = 0
            kept_digests: list[str] = []

            sha_root = self.blob_root / "sha256"
            if sha_root.is_dir():
                _check_no_symlink_in_dir(self.blob_root)
                _check_no_symlink_in_dir(sha_root)
                for prefix_dir in sorted(sha_root.iterdir()):
                    if is_link_metadata(prefix_dir.lstat()) or not prefix_dir.is_dir():
                        continue
                    for entry in sorted(prefix_dir.iterdir()):
                        meta = entry.lstat()
                        if is_link_metadata(meta) or not stat.S_ISREG(meta.st_mode):
                            continue
                        digest = entry.name.lower()
                        if not _SHA256_RE.fullmatch(digest):
                            continue
                        if digest in protected:
                            kept_digests.append(digest)
                            continue
                        removed_digests.append(digest)
                        removed_bytes += int(meta.st_size)
                        if not dry_run:
                            _unlink_force(entry)

            if not dry_run:
                for row in self._conn.execute("SELECT sha256 FROM fork_blobs").fetchall():
                    digest = str(row["sha256"]).lower()
                    if digest not in protected:
                        self._conn.execute("DELETE FROM fork_blobs WHERE sha256 = ?", (row["sha256"],))

            return {
                "dry_run": bool(dry_run),
                "removed_digests": removed_digests,
                "removed_bytes": removed_bytes,
                "kept_count": len(kept_digests),
                "protected_digests": sorted(protected),
            }
