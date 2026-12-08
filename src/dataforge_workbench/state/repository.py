from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from dataforge_workbench.domain.artifact import Artifact, ArtifactRef

from .models import (
    ArtifactRecord,
    CacheSnapshot,
    RunRecord,
    RunState,
    StageExecutionRecord,
    StageExecutionState,
    artifact_from_row,
)

DatabaseConnection = sqlite3.Connection
DatabaseError = sqlite3.Error
DatabaseRow = sqlite3.Row


class StateError(RuntimeError):
    """The local control plane rejected an invalid state operation."""


class StateBusyError(StateError):
    """A finite local SQLite operation could not acquire its write lock."""


class MigrationError(StateError):
    """The forward-only schema could not be applied safely."""


class MigrationChecksumError(MigrationError):
    """An immutable migration was changed after it was applied."""


class UnsupportedSchemaVersionError(MigrationError):
    """The database was created by a newer or unknown migration set."""


class RunPlanMismatchError(StateError):
    """A resumed stage no longer describes the same computation."""


class CacheIntegrityError(StateError):
    """A direct cache operation lacks a valid producer or output evidence."""


class CacheConflictError(StateError):
    """One stage signature was associated with different outputs."""


class ArtifactMetadataCollisionError(StateError):
    """An immutable Artifact ID was registered with different metadata."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


class SQLiteStateRepository:
    """Small forward-only SQLite control plane for M1."""

    def __init__(
        self,
        path: str | Path,
        *,
        busy_timeout_ms: int = 5_000,
        migrations_dir: str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.busy_timeout_ms = busy_timeout_ms
        self._migrations_dir = Path(migrations_dir) if migrations_dir else Path(__file__).parent / "migrations"
        self._connection = sqlite3.connect(
            ":memory:" if str(path) == ":memory:" else str(self.path),
            timeout=busy_timeout_ms / 1000,
            isolation_level=None,
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.create_function(
            "dataforge_casefold",
            1,
            lambda value: value.casefold() if isinstance(value, str) else "",
            deterministic=True,
        )
        self._configure_connection()
        self._migrate()

    def _configure_connection(self) -> None:
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = FULL")
        self._connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")

    def _migration_files(self) -> list[tuple[int, Path]]:
        files: list[tuple[int, Path]] = []
        for path in sorted(self._migrations_dir.glob("[0-9][0-9][0-9][0-9]_*.sql")):
            files.append((int(path.name[:4]), path))
        if not files:
            raise MigrationError("no M1 migration files found")
        return files

    @staticmethod
    def _checksum(path: Path) -> str:
        return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"

    def _migration_start(self, files: list[tuple[int, Path]]) -> int | None:
        has_history = self._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        ).fetchone()
        if not has_history:
            return None
        known = dict(files)
        rows = self._connection.execute(
            "SELECT version, name, checksum FROM schema_migrations ORDER BY version"
        ).fetchall()
        for row in rows:
            path = known.get(row["version"])
            if path is None:
                raise UnsupportedSchemaVersionError(
                    f"database migration is newer than this code: {row['version']}"
                )
            if row["name"] != path.stem or row["checksum"] != self._checksum(path):
                raise MigrationChecksumError(f"migration checksum mismatch: {row['version']}")
        applied = {row["version"] for row in rows}
        if applied and applied != set(range(1, max(applied) + 1)):
            raise MigrationError("migration history has a version gap")
        return next((i for i, (version, _) in enumerate(files) if version not in applied), len(files))

    def _migrate(self) -> None:
        files = self._migration_files()
        try:
            # Fully migrated readers need no writer lock, but still verify checksums.
            if self._migration_start(files) == len(files):
                return
            self._connection.execute("BEGIN EXCLUSIVE")
            # Another opener may have migrated while this connection waited.
            start = self._migration_start(files)
            for version, path in files[start or 0:]:
                self._execute_script_statements(path.read_text(encoding="utf-8"))
                self._record_migration(version, path)
            self._connection.commit()
        except sqlite3.OperationalError as exc:
            self._rollback_quietly()
            raise MigrationError(f"migration failed: {exc}") from exc
        except Exception:
            self._rollback_quietly()
            raise

    def _execute_script_statements(self, script: str) -> None:
        statement = ""
        for char in script:
            statement += char
            if char == ";" and sqlite3.complete_statement(statement):
                self._connection.execute(statement)
                statement = ""
        if statement.strip():
            self._connection.execute(statement)

    def _record_migration(self, version: int, path: Path) -> None:
        self._connection.execute(
            "INSERT INTO schema_migrations(version, name, checksum, applied_at) VALUES (?, ?, ?, ?)",
            (version, path.stem, self._checksum(path), utc_now()),
        )

    @contextmanager
    def transaction(self, mode: str = "IMMEDIATE") -> Iterator[sqlite3.Connection]:
        try:
            self._connection.execute(f"BEGIN {mode}")
        except sqlite3.OperationalError as exc:
            raise StateBusyError(f"could not begin SQLite transaction: {exc}") from exc
        try:
            yield self._connection
            self._connection.commit()
        except BaseException:
            self._rollback_quietly()
            raise

    def _rollback_quietly(self) -> None:
        try:
            self._connection.rollback()
        except sqlite3.Error:
            pass

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def table_names(self) -> set[str]:
        rows = self._connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {row["name"] for row in rows}

    def migration_rows(self) -> list[sqlite3.Row]:
        return self._connection.execute(
            "SELECT version, name, checksum, applied_at FROM schema_migrations ORDER BY version"
        ).fetchall()

    def create_run(self, run_id: str, pipeline_name: str) -> RunRecord:
        now = utc_now()
        try:
            with self.transaction():
                self._connection.execute(
                    "INSERT INTO runs(run_id, pipeline_name, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (run_id, pipeline_name, RunState.RUNNING.value, now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise StateError(f"run already exists or is invalid: {run_id}") from exc
        return self.get_run(run_id)

    def get_run(self, run_id: str) -> RunRecord:
        row = self._connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise StateError(f"unknown run: {run_id}")
        return RunRecord(
            run_id=row["run_id"],
            pipeline_name=row["pipeline_name"],
            state=RunState(row["state"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def transition_run(self, run_id: str, state: RunState) -> RunRecord:
        if state != RunState.FAILED:
            raise StateError("generic run transitions may only produce FAILED")
        with self.transaction():
            cursor = self._connection.execute(
                "UPDATE runs SET state = ?, updated_at = ? WHERE run_id = ? AND state = ?",
                (state.value, utc_now(), run_id, RunState.RUNNING.value),
            )
            if cursor.rowcount != 1:
                raise StateError(f"run is not running: {run_id}")
        return self.get_run(run_id)

    def mark_run_succeeded(self, run_id: str, required_stage_indices: Sequence[int]) -> RunRecord:
        with self.transaction():
            run_row = self._connection.execute(
                "SELECT state FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if run_row is None or run_row["state"] != RunState.RUNNING.value:
                raise StateError(f"run is not resumable: {run_id}")
            for stage_index in required_stage_indices:
                row = self._connection.execute(
                    """
                    SELECT state FROM stage_executions
                    WHERE run_id = ? AND stage_index = ?
                    ORDER BY attempt DESC LIMIT 1
                    """,
                    (run_id, stage_index),
                ).fetchone()
                if row is None or row["state"] != StageExecutionState.SUCCEEDED.value:
                    raise StateError(f"stage {stage_index} is not durably succeeded")
            active_row = self._connection.execute(
                "SELECT 1 FROM stage_executions WHERE run_id = ? AND state = ? LIMIT 1",
                (run_id, StageExecutionState.RUNNING.value),
            ).fetchone()
            if active_row is not None:
                raise StateError(f"run has active stage executions: {run_id}")
            cursor = self._connection.execute(
                "UPDATE runs SET state = ?, updated_at = ? WHERE run_id = ? AND state = ?",
                (
                    RunState.SUCCEEDED.value,
                    utc_now(),
                    run_id,
                    RunState.RUNNING.value,
                ),
            )
            if cursor.rowcount != 1:
                raise StateError(f"run is not running: {run_id}")
        return self.get_run(run_id)

    def mark_run_failed(self, run_id: str) -> RunRecord:
        return self.transition_run(run_id, RunState.FAILED)

    def begin_stage_execution(
        self,
        run_id: str,
        *,
        stage_index: int,
        stage_class: str,
        stage_version: str,
        signature_schema_version: str,
        stage_signature: str,
        input_dependency_hashes: Sequence[str],
        attempt: int | None = None,
    ) -> StageExecutionRecord:
        now = utc_now()
        execution_id = f"stage-execution:{uuid.uuid4().hex}"
        with self.transaction():
            run = self.get_run(run_id)
            if run.state != RunState.RUNNING:
                raise StateError(f"cannot add stage execution to terminal run: {run_id}")
            if attempt is None:
                row = self._connection.execute(
                    "SELECT COALESCE(MAX(attempt), 0) + 1 FROM stage_executions WHERE run_id = ? AND stage_index = ?",
                    (run_id, stage_index),
                ).fetchone()
                attempt = int(row[0])
            self._connection.execute(
                """
                INSERT INTO stage_executions(
                    stage_execution_id, run_id, stage_index, stage_class, stage_version,
                    signature_schema_version, stage_signature, input_dependency_hashes_json,
                    attempt, state, cache_hit, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    execution_id,
                    run_id,
                    stage_index,
                    stage_class,
                    stage_version,
                    signature_schema_version,
                    stage_signature,
                    canonical_json(list(input_dependency_hashes)),
                    attempt,
                    StageExecutionState.RUNNING.value,
                    now,
                ),
            )
        return self.get_stage_execution(execution_id)

    def insert_cache_hit(
        self,
        run_id: str,
        *,
        stage_index: int,
        stage_class: str,
        stage_version: str,
        signature_schema_version: str,
        stage_signature: str,
        input_dependency_hashes: Sequence[str],
        outputs: Sequence[ArtifactRef],
    ) -> StageExecutionRecord:
        execution_id = f"stage-execution:{uuid.uuid4().hex}"
        now = utc_now()
        with self.transaction():
            run = self.get_run(run_id)
            if run.state != RunState.RUNNING:
                raise StateError(f"cannot add cache hit to terminal run: {run_id}")
            self._verify_cache_hit_in_transaction(stage_signature, tuple(outputs))
            attempt_row = self._connection.execute(
                "SELECT COALESCE(MAX(attempt), 0) + 1 FROM stage_executions WHERE run_id = ? AND stage_index = ?",
                (run_id, stage_index),
            ).fetchone()
            self._connection.execute(
                """
                INSERT INTO stage_executions(
                    stage_execution_id, run_id, stage_index, stage_class, stage_version,
                    signature_schema_version, stage_signature, input_dependency_hashes_json,
                    attempt, state, cache_hit, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    execution_id,
                    run_id,
                    stage_index,
                    stage_class,
                    stage_version,
                    signature_schema_version,
                    stage_signature,
                    canonical_json(list(input_dependency_hashes)),
                    int(attempt_row[0]),
                    StageExecutionState.SUCCEEDED.value,
                    now,
                    now,
                ),
            )
            self._insert_outputs(execution_id, outputs)
        return self.get_stage_execution(execution_id)

    def get_stage_execution(self, stage_execution_id: str) -> StageExecutionRecord:
        row = self._connection.execute(
            "SELECT * FROM stage_executions WHERE stage_execution_id = ?",
            (stage_execution_id,),
        ).fetchone()
        if row is None:
            raise StateError(f"unknown stage execution: {stage_execution_id}")
        return self._stage_from_row(row)

    def latest_stage_execution(self, run_id: str, stage_index: int) -> StageExecutionRecord | None:
        row = self._connection.execute(
            """
            SELECT * FROM stage_executions
            WHERE run_id = ? AND stage_index = ?
            ORDER BY attempt DESC LIMIT 1
            """,
            (run_id, stage_index),
        ).fetchone()
        return None if row is None else self._stage_from_row(row)

    def list_stage_executions(self, run_id: str) -> list[StageExecutionRecord]:
        rows = self._connection.execute(
            "SELECT * FROM stage_executions WHERE run_id = ? ORDER BY stage_index, attempt",
            (run_id,),
        ).fetchall()
        return [self._stage_from_row(row) for row in rows]

    def transition_stage(
        self, stage_execution_id: str, state: StageExecutionState
    ) -> StageExecutionRecord:
        if state not in (StageExecutionState.FAILED, StageExecutionState.INTERRUPTED):
            raise StateError("generic stage transitions may only produce FAILED or INTERRUPTED")
        now = utc_now()
        with self.transaction():
            cursor = self._connection.execute(
                "UPDATE stage_executions SET state = ?, finished_at = ? WHERE stage_execution_id = ? AND state = ?",
                (state.value, now, stage_execution_id, StageExecutionState.RUNNING.value),
            )
            if cursor.rowcount != 1:
                raise StateError(f"stage execution is not running: {stage_execution_id}")
        return self.get_stage_execution(stage_execution_id)

    def interrupt_running_stages(self, run_id: str) -> int:
        with self.transaction():
            cursor = self._connection.execute(
                """
                UPDATE stage_executions
                SET state = ?, finished_at = ?
                WHERE run_id = ? AND state = ?
                """,
                (
                    StageExecutionState.INTERRUPTED.value,
                    utc_now(),
                    run_id,
                    StageExecutionState.RUNNING.value,
                ),
            )
            return cursor.rowcount

    def commit_stage_success(
        self,
        stage_execution_id: str,
        *,
        artifacts: Sequence[Artifact],
        outputs: Sequence[ArtifactRef],
        cache_enabled: bool,
    ) -> StageExecutionRecord:
        with self.transaction():
            row = self._connection.execute(
                "SELECT * FROM stage_executions WHERE stage_execution_id = ?",
                (stage_execution_id,),
            ).fetchone()
            if row is None:
                raise StateError(f"unknown stage execution: {stage_execution_id}")
            stage = self._stage_from_row(row)
            if stage.state != StageExecutionState.RUNNING:
                raise StateError(f"stage execution is not running: {stage_execution_id}")
            run_row = self._connection.execute(
                "SELECT state FROM runs WHERE run_id = ?",
                (stage.run_id,),
            ).fetchone()
            if run_row is None or run_row["state"] != RunState.RUNNING.value:
                raise StateError(
                    f"cannot commit stage execution for non-running run: {stage.run_id}"
                )
            for artifact in artifacts:
                self._register_artifact_in_transaction(artifact)
            self._insert_outputs(stage_execution_id, outputs)
            if cache_enabled:
                self._insert_or_verify_cache_in_transaction(stage, outputs)
            cursor = self._connection.execute(
                "UPDATE stage_executions SET state = ?, finished_at = ? WHERE stage_execution_id = ? AND state = ?",
                (
                    StageExecutionState.SUCCEEDED.value,
                    utc_now(),
                    stage_execution_id,
                    StageExecutionState.RUNNING.value,
                ),
            )
            if cursor.rowcount != 1:
                raise StateError(f"stage execution is not running: {stage_execution_id}")
        return self.get_stage_execution(stage_execution_id)

    def register_artifact(self, artifact: Artifact) -> ArtifactRecord:
        with self.transaction():
            self._register_artifact_in_transaction(artifact)
        return self.get_artifact_record(artifact.artifact_id)

    def _register_artifact_in_transaction(self, artifact: Artifact) -> None:
        metadata_json = canonical_json(dict(artifact.metadata))
        provenance_json = canonical_json(dict(artifact.provenance))
        row = self._connection.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact.artifact_id,)
        ).fetchone()
        values = (
            artifact.content_hash,
            artifact.size_bytes,
            artifact.media_type,
            artifact.schema_id,
            artifact.schema_version,
            artifact.producer_stage_signature,
            artifact.source_asset_id,
            metadata_json,
            provenance_json,
        )
        if row is not None:
            existing = tuple(row[index] for index in range(1, 10))
            if existing != values:
                raise ArtifactMetadataCollisionError(
                    f"Artifact metadata collision: {artifact.artifact_id}"
                )
            return
        self._connection.execute(
            """
            INSERT INTO artifacts(
                artifact_id, content_hash, size_bytes, media_type, schema_id,
                schema_version, producer_stage_signature, source_asset_id,
                metadata_json, provenance_json, published_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (artifact.artifact_id, *values, utc_now()),
        )

    def get_artifact(self, artifact_id: str) -> Artifact:
        return self.get_artifact_record(artifact_id).artifact

    def get_artifact_record(self, artifact_id: str) -> ArtifactRecord:
        row = self._connection.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
        ).fetchone()
        if row is None:
            raise StateError(f"unknown Artifact: {artifact_id}")
        return ArtifactRecord(artifact=artifact_from_row(row), published_at=row["published_at"])

    def get_dataset_display_name(self, dataset_id: str) -> str | None:
        row = self._connection.execute(
            "SELECT display_name FROM dataset_display_names WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        return None if row is None else str(row["display_name"])

    def set_dataset_display_name(self, dataset_id: str, display_name: str) -> None:
        if (
            not isinstance(dataset_id, str)
            or not 1 <= len(dataset_id) <= 256
            or not isinstance(display_name, str)
            or not display_name.strip()
            or len(display_name) > 120
        ):
            raise StateError("dataset display name is invalid")
        with self.transaction():
            self._connection.execute(
                """
                INSERT INTO dataset_display_names(dataset_id, display_name, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    updated_at = excluded.updated_at
                """,
                (dataset_id, display_name, utc_now()),
            )

    def set_auto_dataset_display_name(self, dataset_id: str, display_name: str) -> str:
        if (
            not isinstance(dataset_id, str)
            or not 1 <= len(dataset_id) <= 256
            or not isinstance(display_name, str)
            or not display_name.strip()
            or len(display_name) > 120
        ):
            raise StateError("dataset display name is invalid")
        base = display_name.strip()
        with self.transaction():
            row = self._connection.execute(
                "SELECT display_name FROM dataset_display_names WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
            if row is not None:
                return str(row["display_name"])

            candidate = base
            suffix_number = 2
            while self._connection.execute(
                """
                SELECT 1 FROM dataset_display_names
                WHERE dataforge_casefold(display_name) = dataforge_casefold(?)
                LIMIT 1
                """,
                (candidate,),
            ).fetchone() is not None:
                suffix = f" ({suffix_number})"
                candidate = f"{base[:120 - len(suffix)].rstrip()}{suffix}"
                suffix_number += 1

            self._connection.execute(
                """
                INSERT INTO dataset_display_names(dataset_id, display_name, updated_at)
                VALUES (?, ?, ?)
                """,
                (dataset_id, candidate, utc_now()),
            )
            return candidate

    def search_dataset_display_names_page(
        self,
        query: str,
        *,
        after: tuple[str, str] | None = None,
        limit: int = 21,
    ) -> tuple[tuple[str, str], ...]:
        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query) > 512
            or not 1 <= limit <= 21
        ):
            raise ValueError("dataset-name search request is outside its fixed bound")
        clauses = [
            (
                "(instr(dataforge_casefold(display_name), dataforge_casefold(?)) > 0 "
                "OR instr(dataforge_casefold(dataset_id), dataforge_casefold(?)) > 0)"
            )
        ]
        values: list[Any] = [query, query]
        if after is not None:
            clauses.append(
                "(display_name COLLATE NOCASE > ? COLLATE NOCASE "
                "OR (display_name COLLATE NOCASE = ? COLLATE NOCASE AND dataset_id > ?))"
            )
            values.extend((after[0], after[0], after[1]))
        rows = self._connection.execute(
            "SELECT dataset_id, display_name FROM dataset_display_names WHERE "
            + " AND ".join(clauses)
            + " ORDER BY display_name COLLATE NOCASE, dataset_id LIMIT ?",
            (*values, limit),
        )
        return tuple((str(row["display_name"]), str(row["dataset_id"])) for row in rows)

    def latest_dataset_manifest_record(self, dataset_id: str) -> ArtifactRecord | None:
        if not isinstance(dataset_id, str) or not 1 <= len(dataset_id) <= 256:
            return None
        row = self._connection.execute(
            """
            SELECT * FROM artifacts
            WHERE schema_id IN ('dataforge.dataset-manifest.json', 'dataforge.m11-dataset-manifest.json')
              AND schema_version = '1'
              AND json_extract(metadata_json, '$.dataset_id') = ?
            ORDER BY published_at DESC, artifact_id DESC
            LIMIT 1
            """,
            (dataset_id,),
        ).fetchone()
        if row is None:
            return None
        return ArtifactRecord(artifact=artifact_from_row(row), published_at=row["published_at"])

    def list_unindexed_dataset_manifest_records_page(
        self,
        *,
        after: tuple[str, str] | None = None,
        limit: int = 21,
    ) -> tuple[ArtifactRecord, ...]:
        if not 1 <= limit <= 21:
            raise ValueError("dataset-name backfill page is outside its fixed bound")
        clauses = [
            "schema_id IN ('dataforge.dataset-manifest.json', 'dataforge.m11-dataset-manifest.json')",
            "schema_version = '1'",
            "json_valid(metadata_json)",
            "json_type(metadata_json, '$.dataset_id') = 'text'",
            "length(json_extract(metadata_json, '$.dataset_id')) BETWEEN 1 AND 256",
            (
                "NOT EXISTS (SELECT 1 FROM dataset_display_names n "
                "WHERE n.dataset_id = json_extract(artifacts.metadata_json, '$.dataset_id'))"
            ),
        ]
        values: list[Any] = []
        if after is not None:
            clauses.append("(published_at < ? OR (published_at = ? AND artifact_id < ?))")
            values.extend((after[0], after[0], after[1]))
        rows = self._connection.execute(
            "SELECT * FROM artifacts WHERE "
            + " AND ".join(clauses)
            + " ORDER BY published_at DESC, artifact_id DESC LIMIT ?",
            (*values, limit),
        )
        return tuple(
            ArtifactRecord(artifact=artifact_from_row(row), published_at=row["published_at"])
            for row in rows
        )

    def list_artifact_records_page(
        self,
        *,
        schema_ids: Sequence[str],
        after: tuple[str, str] | None = None,
        limit: int = 21,
    ) -> tuple[ArtifactRecord, ...]:
        """Read a deterministic bounded page of registered Artifacts.

        This query does not alter M1 state. The schema allowlist and fixed limit
        keep application adapters from turning it into a general SQL surface.
        """
        allowed = {
            "dataforge.dataset-manifest.json",
            "dataforge.m11-dataset-manifest.json",
        }
        if (
            not schema_ids
            or any(schema_id not in allowed for schema_id in schema_ids)
            or len(set(schema_ids)) != len(schema_ids)
            or not 1 <= limit <= 21
        ):
            raise ValueError("Artifact page request is outside its fixed bound")
        placeholders = ",".join("?" for _ in schema_ids)
        clauses = [f"schema_id IN ({placeholders})", "schema_version = '1'"]
        values: list[Any] = list(schema_ids)
        if after is not None:
            clauses.append("(published_at < ? OR (published_at = ? AND artifact_id < ?))")
            values.extend((after[0], after[0], after[1]))
        rows = self._connection.execute(
            "SELECT * FROM artifacts WHERE "
            + " AND ".join(clauses)
            + " ORDER BY published_at DESC, artifact_id DESC LIMIT ?",
            (*values, limit),
        )
        return tuple(
            ArtifactRecord(artifact=artifact_from_row(row), published_at=row["published_at"])
            for row in rows
        )

    def get_stage_outputs(self, stage_execution_id: str) -> tuple[ArtifactRef, ...]:
        rows = self._connection.execute(
            """
            SELECT o.artifact_id, a.content_hash
            FROM stage_execution_outputs AS o
            JOIN artifacts AS a ON a.artifact_id = o.artifact_id
            WHERE o.stage_execution_id = ?
            ORDER BY o.ordinal
            """,
            (stage_execution_id,),
        ).fetchall()
        return tuple(ArtifactRef(row["artifact_id"], row["content_hash"]) for row in rows)

    def cache_snapshot(self, stage_signature: str) -> CacheSnapshot | None:
        row = self._connection.execute(
            "SELECT producer_stage_execution_id FROM stage_cache_entries WHERE stage_signature = ?",
            (stage_signature,),
        ).fetchone()
        if row is None:
            return None
        producer = self.get_stage_execution(row["producer_stage_execution_id"])
        return CacheSnapshot(
            stage_signature=stage_signature,
            producer=producer,
            outputs=self.get_stage_outputs(producer.stage_execution_id),
        )

    def delete_cache(self, stage_signature: str) -> None:
        with self.transaction():
            self._connection.execute(
                "DELETE FROM stage_cache_entries WHERE stage_signature = ?",
                (stage_signature,),
            )

    def put_cache(self, stage_signature: str, outputs: Sequence[ArtifactRef]) -> None:
        candidates = self._connection.execute(
            """
            SELECT stage_execution_id FROM stage_executions
            WHERE stage_signature = ? AND state = ? AND cache_hit = 0
            ORDER BY attempt DESC
            """,
            (stage_signature, StageExecutionState.SUCCEEDED.value),
        ).fetchall()
        for row in candidates:
            if self.get_stage_outputs(row["stage_execution_id"]) == tuple(outputs):
                with self.transaction():
                    self._insert_or_verify_cache_id_in_transaction(
                        stage_signature, row["stage_execution_id"], tuple(outputs)
                    )
                return
        raise CacheIntegrityError(
            "direct StageCache.put requires a committed matching producer"
        )

    def _insert_outputs(self, stage_execution_id: str, outputs: Sequence[ArtifactRef]) -> None:
        for ordinal, output in enumerate(outputs):
            row = self._connection.execute(
                "SELECT content_hash FROM artifacts WHERE artifact_id = ?",
                (output.artifact_id,),
            ).fetchone()
            if row is None or row["content_hash"] != output.content_hash:
                raise StateError(f"output Artifact is not indexed: {output.artifact_id}")
            self._connection.execute(
                "INSERT INTO stage_execution_outputs(stage_execution_id, ordinal, artifact_id) VALUES (?, ?, ?)",
                (stage_execution_id, ordinal, output.artifact_id),
            )

    def _insert_or_verify_cache_in_transaction(
        self, stage: StageExecutionRecord, outputs: Sequence[ArtifactRef]
    ) -> None:
        self._insert_or_verify_cache_id_in_transaction(
            stage.stage_signature, stage.stage_execution_id, tuple(outputs)
        )

    def _insert_or_verify_cache_id_in_transaction(
        self,
        stage_signature: str,
        producer_id: str,
        outputs: tuple[ArtifactRef, ...],
    ) -> None:
        row = self._connection.execute(
            "SELECT producer_stage_execution_id FROM stage_cache_entries WHERE stage_signature = ?",
            (stage_signature,),
        ).fetchone()
        if row is None:
            self._connection.execute(
                "INSERT INTO stage_cache_entries(stage_signature, producer_stage_execution_id, created_at) VALUES (?, ?, ?)",
                (stage_signature, producer_id, utc_now()),
            )
            return
        self._verify_cache_producer_in_transaction(
            stage_signature, row["producer_stage_execution_id"]
        )
        existing_outputs = self.get_stage_outputs(row["producer_stage_execution_id"])
        if existing_outputs != outputs:
            raise CacheConflictError(f"cache conflict for stage signature: {stage_signature}")

    def _verify_cache_hit_in_transaction(
        self, stage_signature: str, outputs: tuple[ArtifactRef, ...]
    ) -> None:
        row = self._connection.execute(
            "SELECT producer_stage_execution_id FROM stage_cache_entries WHERE stage_signature = ?",
            (stage_signature,),
        ).fetchone()
        if row is None:
            raise CacheIntegrityError(f"cache entry is missing: {stage_signature}")
        self._verify_cache_producer_in_transaction(
            stage_signature, row["producer_stage_execution_id"]
        )
        if self.get_stage_outputs(row["producer_stage_execution_id"]) != outputs:
            raise CacheIntegrityError(f"cache outputs changed: {stage_signature}")

    def _verify_cache_producer_in_transaction(
        self, stage_signature: str, producer_id: str
    ) -> None:
        row = self._connection.execute(
            "SELECT state, cache_hit, stage_signature FROM stage_executions WHERE stage_execution_id = ?",
            (producer_id,),
        ).fetchone()
        if (
            row is None
            or row["state"] != StageExecutionState.SUCCEEDED.value
            or row["cache_hit"] != 0
            or row["stage_signature"] != stage_signature
        ):
            raise CacheIntegrityError(f"invalid cache producer: {stage_signature}")

    def _stage_from_row(self, row: sqlite3.Row) -> StageExecutionRecord:
        dependencies = json.loads(row["input_dependency_hashes_json"])
        if not isinstance(dependencies, list) or not all(isinstance(item, str) for item in dependencies):
            raise StateError(f"invalid dependency evidence: {row['stage_execution_id']}")
        return StageExecutionRecord(
            stage_execution_id=row["stage_execution_id"],
            run_id=row["run_id"],
            stage_index=row["stage_index"],
            stage_class=row["stage_class"],
            stage_version=row["stage_version"],
            signature_schema_version=row["signature_schema_version"],
            stage_signature=row["stage_signature"],
            input_dependency_hashes=tuple(dependencies),
            attempt=row["attempt"],
            state=StageExecutionState(row["state"]),
            cache_hit=bool(row["cache_hit"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )
