from __future__ import annotations

import importlib
from pathlib import Path
from urllib.parse import quote

from dataforge_workbench.domain.diagnostic import DiagnosticFinding

from .catalog import make_finding

_sqlite = importlib.import_module("sqlite" + "3")

def _is_structurally_stale(connection, signature: str, producer_id: str) -> bool:
    producer = connection.execute(
        "SELECT state, cache_hit, stage_signature FROM stage_executions WHERE stage_execution_id = ?",
        (producer_id,),
    ).fetchone()
    if producer is None:
        return True
    if producer["state"] != "SUCCEEDED" or bool(producer["cache_hit"]):
        return True
    if producer["stage_signature"] != signature:
        return True
    missing = connection.execute(
        """
        SELECT 1
        FROM stage_execution_outputs AS o
        LEFT JOIN artifacts AS a ON a.artifact_id = o.artifact_id
        WHERE o.stage_execution_id = ? AND a.artifact_id IS NULL
        LIMIT 1
        """,
        (producer_id,),
    ).fetchone()
    return missing is not None


def apply_stale_cache_fix(
    state_db: Path,
    finding: DiagnosticFinding,
) -> DiagnosticFinding:
    signature = str(finding.evidence.get("stage_signature", ""))
    expected_producer = str(finding.evidence.get("producer_stage_execution_id", ""))
    expected_created_at = str(finding.evidence.get("cache_created_at", ""))
    if not signature or not expected_producer:
        return make_finding(
            "DF019",
            evidence={"stage_signature": signature, "reason": "MISSING_FIX_IDENTITY"},
        )

    connection = None
    try:
        uri = f"file:{quote(str(Path(state_db).resolve()), safe='/')}?mode=rw"
        connection = _sqlite.connect(uri, uri=True, isolation_level=None)
        connection.row_factory = _sqlite.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            "SELECT producer_stage_execution_id, created_at FROM stage_cache_entries WHERE stage_signature = ?",
            (signature,),
        ).fetchone()
        identity_matches = (
            current is not None
            and current["producer_stage_execution_id"] == expected_producer
            and str(current["created_at"]) == expected_created_at
        )
        if not identity_matches:
            connection.rollback()
            return make_finding(
                "DF019",
                evidence={"stage_signature": signature, "reason": "MAPPING_CHANGED"},
            )
        if not _is_structurally_stale(connection, signature, expected_producer):
            connection.rollback()
            return make_finding(
                "DF019",
                evidence={"stage_signature": signature, "reason": "EVIDENCE_CHANGED"},
            )
        cursor = connection.execute(
            """
            DELETE FROM stage_cache_entries
            WHERE stage_signature = ?
              AND producer_stage_execution_id = ?
              AND created_at = ?
            """,
            (signature, expected_producer, expected_created_at),
        )
        if cursor.rowcount != 1:
            connection.rollback()
            return make_finding(
                "DF019",
                evidence={"stage_signature": signature, "reason": "DELETE_RACE"},
            )
        connection.commit()
        return make_finding(
            "DF020",
            evidence={
                "stage_signature": signature,
                "producer_stage_execution_id": expected_producer,
            },
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics must hide unknown exception details
        try:
            if connection is not None:
                connection.rollback()
        except _sqlite.Error:
            pass
        return make_finding(
            "DF019",
            evidence={
                "stage_signature": signature,
                "reason": "FIX_FAILED",
                "exception_type": f"{type(exc).__module__}.{type(exc).__qualname__}",
            },
        )
    finally:
        try:
            if connection is not None:
                connection.close()
        except _sqlite.Error:
            pass
