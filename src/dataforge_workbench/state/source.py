from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from dataforge_workbench.domain.artifact import Artifact

from .repository import SQLiteStateRepository, StateError, canonical_json, utc_now


@dataclass(frozen=True)
class SourceMaterializationRecord:
    materialization_id: str
    connector_kind: str
    connection_id: str
    source_id: str
    source_locator: str
    source_version: str | None
    content_hash: str
    source_asset_id: str
    artifact_id: str
    generation: int
    metadata: dict[str, Any]
    provenance: dict[str, Any]
    materialized_at: str


class SourceHistoryConflictError(StateError):
    """An immutable source-history identity was reused with different data."""


class SQLiteSourceStateRepository(SQLiteStateRepository):
    """M3 source history on the accepted M1 SQLite control plane."""

    def source_materialization_rows(
        self,
        *,
        source_id: str | None = None,
        source_asset_id: str | None = None,
    ) -> list[SourceMaterializationRecord]:
        clauses: list[str] = []
        values: list[str] = []
        if source_id is not None:
            clauses.append("source_id = ?")
            values.append(source_id)
        if source_asset_id is not None:
            clauses.append("source_asset_id = ?")
            values.append(source_asset_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._connection.execute(
            "SELECT * FROM source_materializations"
            + where
            + " ORDER BY source_asset_id, generation DESC",
            values,
        ).fetchall()
        return [self._source_from_row(row) for row in rows]

    def latest_generation(self, source_asset_id: str) -> int:
        row = self._connection.execute(
            "SELECT COALESCE(MAX(generation), 0) FROM source_materializations WHERE source_asset_id = ?",
            (source_asset_id,),
        ).fetchone()
        return int(row[0])

    def commit_materialization(
        self,
        *,
        artifact: Artifact,
        materialization_id: str,
        connector_kind: str,
        connection_id: str,
        source_id: str,
        source_locator: str,
        source_version: str | None,
        content_hash: str,
        source_asset_id: str,
        generation: int,
        metadata: dict[str, Any],
        provenance: dict[str, Any],
        materialized_at: str | None = None,
    ) -> SourceMaterializationRecord:
        if (
            artifact.content_hash != content_hash
            or (
                artifact.source_asset_id is not None
                and artifact.source_asset_id != source_asset_id
            )
        ):
            raise SourceHistoryConflictError(
                "source history content hash does not match Artifact evidence"
            )
        values = self._source_values(
            materialization_id=materialization_id,
            connector_kind=connector_kind,
            connection_id=connection_id,
            source_id=source_id,
            source_locator=source_locator,
            source_version=source_version,
            content_hash=content_hash,
            source_asset_id=source_asset_id,
            artifact_id=artifact.artifact_id,
            generation=generation,
            metadata=metadata,
            provenance=provenance,
            materialized_at=materialized_at or utc_now(),
        )
        with self.transaction():
            self._register_artifact_in_transaction(artifact)
            existing = self._connection.execute(
                "SELECT * FROM source_materializations WHERE materialization_id = ?",
                (materialization_id,),
            ).fetchone()
            if existing is not None:
                if self._source_row_values(existing)[:-1] != values[:-1]:
                    raise SourceHistoryConflictError(
                        f"source materialization identity conflict: {materialization_id}"
                    )
                return self._source_from_row(existing)
            try:
                self._connection.execute(
                    """
                    INSERT INTO source_materializations(
                        materialization_id, connector_kind, connection_id, source_id,
                        source_locator, source_version, content_hash, source_asset_id,
                        artifact_id, generation, metadata_json, provenance_json,
                        materialized_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )
            except sqlite3.IntegrityError as exc:
                raise SourceHistoryConflictError(
                    "source materialization conflicts with immutable history"
                ) from exc
        return self.get_source_materialization(materialization_id)

    def get_source_materialization(self, materialization_id: str) -> SourceMaterializationRecord:
        row = self._connection.execute(
            "SELECT * FROM source_materializations WHERE materialization_id = ?",
            (materialization_id,),
        ).fetchone()
        if row is None:
            raise StateError(f"unknown source materialization: {materialization_id}")
        return self._source_from_row(row)

    @staticmethod
    def _source_values(**values: Any) -> tuple[Any, ...]:
        return (
            values["materialization_id"],
            values["connector_kind"],
            values["connection_id"],
            values["source_id"],
            values["source_locator"],
            values["source_version"],
            values["content_hash"],
            values["source_asset_id"],
            values["artifact_id"],
            values["generation"],
            canonical_json(values["metadata"]),
            canonical_json(values["provenance"]),
            values["materialized_at"],
        )

    @staticmethod
    def _source_row_values(row: Any) -> tuple[Any, ...]:
        return tuple(row[index] for index in range(13))

    @staticmethod
    def _source_from_row(row: Any) -> SourceMaterializationRecord:
        try:
            metadata = json.loads(row["metadata_json"])
            provenance = json.loads(row["provenance_json"])
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise StateError("source materialization JSON is invalid") from exc
        if not isinstance(metadata, dict) or not isinstance(provenance, dict):
            raise StateError("source materialization JSON must be objects")
        return SourceMaterializationRecord(
            materialization_id=str(row["materialization_id"]),
            connector_kind=str(row["connector_kind"]),
            connection_id=str(row["connection_id"]),
            source_id=str(row["source_id"]),
            source_locator=str(row["source_locator"]),
            source_version=row["source_version"],
            content_hash=str(row["content_hash"]),
            source_asset_id=str(row["source_asset_id"]),
            artifact_id=str(row["artifact_id"]),
            generation=int(row["generation"]),
            metadata=metadata,
            provenance=provenance,
            materialized_at=str(row["materialized_at"]),
        )
