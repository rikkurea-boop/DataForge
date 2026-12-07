from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Self
from urllib.parse import quote

_sqlite = importlib.import_module("sqlite" + "3")
BASE_EXPECTED_TABLES = frozenset(
    {
        "schema_migrations",
        "runs",
        "stage_executions",
        "artifacts",
        "stage_execution_outputs",
        "stage_cache_entries",
        "source_materializations",
    }
)
EXTERNAL_EXPECTED_TABLES = frozenset(
    {"external_jobs", "external_request_cache_entries"}
)
EXPECTED_TABLES = BASE_EXPECTED_TABLES


class SQLiteStateInspector:
    """Read-only view of the accepted M1 SQLite control plane."""

    def __init__(self, path: Path, *, migrations_dir: Path | None = None):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        uri = f"file:{quote(str(self.path.resolve()), safe='/')}?mode=ro"
        self._connection = _sqlite.connect(uri, uri=True, isolation_level=None)
        self._connection.row_factory = _sqlite.Row
        self._connection.execute("PRAGMA query_only = ON")
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 5000")
        self.migrations_dir = migrations_dir or Path(__file__).parents[1] / "state" / "migrations"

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
        return {str(row["name"]) for row in rows}

    def migration_rows(self) -> list:
        return self._connection.execute(
            "SELECT version, name, checksum, applied_at FROM schema_migrations ORDER BY version"
        ).fetchall()

    def migration_files(self) -> list[tuple[int, Path]]:
        return [
            (int(path.name[:4]), path)
            for path in sorted(self.migrations_dir.glob("[0-9][0-9][0-9][0-9]_*.sql"))
        ]

    def quick_check(self) -> list:
        return self._connection.execute("PRAGMA quick_check").fetchall()

    def integrity_check(self) -> list:
        return self._connection.execute("PRAGMA integrity_check").fetchall()

    def foreign_key_check(self) -> list:
        return self._connection.execute("PRAGMA foreign_key_check").fetchall()

    def run_rows(self, run_id: str | None = None) -> list:
        if run_id is None:
            return self._connection.execute(
                "SELECT * FROM runs ORDER BY run_id"
            ).fetchall()
        return self._connection.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchall()

    def stage_rows(
        self, run_id: str | None = None, stage_index: int | None = None
    ) -> list:
        clauses: list[str] = []
        values: list[object] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            values.append(run_id)
        if stage_index is not None:
            clauses.append("stage_index = ?")
            values.append(stage_index)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._connection.execute(
            f"SELECT * FROM stage_executions{where} ORDER BY run_id, stage_index, attempt",
            values,
        ).fetchall()

    def stage_output_rows(self, stage_execution_id: str) -> list:
        return self._connection.execute(
            """
            SELECT o.ordinal, o.artifact_id, a.content_hash AS indexed_content_hash
            FROM stage_execution_outputs AS o
            LEFT JOIN artifacts AS a ON a.artifact_id = o.artifact_id
            WHERE o.stage_execution_id = ?
            ORDER BY o.ordinal
            """,
            (stage_execution_id,),
        ).fetchall()

    def artifact_rows(self, artifact_id: str | None = None) -> list:
        if artifact_id is None:
            return self._connection.execute(
                "SELECT * FROM artifacts ORDER BY artifact_id"
            ).fetchall()
        return self._connection.execute(
            "SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,)
        ).fetchall()

    def cache_rows(self, stage_signature: str | None = None) -> list:
        if stage_signature is None:
            return self._connection.execute(
                "SELECT * FROM stage_cache_entries ORDER BY stage_signature"
            ).fetchall()
        return self._connection.execute(
            "SELECT * FROM stage_cache_entries WHERE stage_signature = ?",
            (stage_signature,),
        ).fetchall()

    def external_job_rows(self, job_id: str | None = None) -> list:
        if "external_jobs" not in self.table_names():
            return []
        if job_id is None:
            return self._connection.execute(
                "SELECT * FROM external_jobs ORDER BY batch_identity, attempt"
            ).fetchall()
        return self._connection.execute(
            "SELECT * FROM external_jobs WHERE job_id = ?", (job_id,)
        ).fetchall()

    def external_cache_rows(self, request_signature: str | None = None) -> list:
        if "external_request_cache_entries" not in self.table_names():
            return []
        if request_signature is None:
            return self._connection.execute(
                "SELECT * FROM external_request_cache_entries ORDER BY request_signature"
            ).fetchall()
        return self._connection.execute(
            "SELECT * FROM external_request_cache_entries WHERE request_signature = ?",
            (request_signature,),
        ).fetchall()

    def source_materialization_rows(
        self,
        *,
        source_id: str | None = None,
        artifact_id: str | None = None,
    ) -> list:
        clauses: list[str] = []
        values: list[str] = []
        if source_id is not None:
            clauses.append("source_id = ?")
            values.append(source_id)
        if artifact_id is not None:
            clauses.append("artifact_id = ?")
            values.append(artifact_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._connection.execute(
            "SELECT * FROM source_materializations"
            + where
            + " ORDER BY source_asset_id, generation DESC",
            values,
        ).fetchall()

    def stage_signature_rows(self, stage_signature: str) -> list:
        return self._connection.execute(
            """
            SELECT * FROM stage_executions
            WHERE stage_signature = ?
            ORDER BY run_id, stage_index, attempt, stage_execution_id
            """,
            (stage_signature,),
        ).fetchall()

    def decode_dependencies(self, row) -> tuple[str, ...]:
        value = json.loads(row["input_dependency_hashes_json"])
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError("dependency evidence is not list[str]")
        return tuple(value)

    def decode_object(self, raw: str) -> dict[str, object]:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise TypeError("persisted JSON value is not an object")
        return value
