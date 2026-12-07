from __future__ import annotations

from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.diagnostics.artifacts import ArtifactVerifier
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.diagnostic import DiagnosticFinding
from dataforge_workbench.teachers.wire import (
    REQUEST_SCHEMA,
    RESPONSE_SCHEMA,
    RESULT_SCHEMA,
    iter_json_lines,
    iter_request_sections,
    iter_response_rows,
)

from .catalog import make_finding
from .state import SQLiteStateInspector


def teacher_doctor(
    state_db: Path | None,
) -> tuple[dict[str, Any], tuple[DiagnosticFinding, ...]]:
    """Read-only teacher capability check; it never imports provider SDKs."""
    if state_db is None:
        return {"state_db_available": False, "network": False}, (
            make_finding("DF001", evidence={"configured": False}),
        )
    try:
        with SQLiteStateInspector(state_db) as state:
            tables = state.table_names()
            available = {"external_jobs", "external_request_cache_entries"} <= tables
            return {
                "state_db_available": True,
                "teacher_tables": available,
                "network": False,
                "providers": {"manual-file": "available", "local-reference": "available"},
            }, (() if available else (make_finding("DF003", evidence={"scope": "teachers"}),))
    except FileNotFoundError:
        return {"state_db_available": False, "network": False}, (
            make_finding("DF001", evidence={"configured": True}),
        )
    except Exception as exc:  # noqa: BLE001 - safe diagnostic boundary
        return {"state_db_available": False, "network": False}, (
            make_finding("DF002", evidence={"exception_type": f"{type(exc).__module__}.{type(exc).__qualname__}"}),
        )


def teacher_status(state: SQLiteStateInspector, job_id: str) -> tuple[dict[str, Any], tuple[DiagnosticFinding, ...]]:
    rows = state.external_job_rows(job_id)
    if not rows:
        return {}, (make_finding("DF320", evidence={"job_id_present": bool(job_id)}),)
    row = rows[0]
    status = str(row["status"])
    action = {
        "PREPARED": "SUBMIT",
        "PENDING": "WAIT_MANUAL" if str(row["provider_adapter_id"]) == "manual-file" else "POLL_EXISTING",
        "PARTIAL": "POLL_EXISTING",
        "READY": "IMPORT_READY",
        "IMPORTED": "TERMINAL",
        "INVALID": "TERMINAL",
        "FAILED": "TERMINAL",
    }.get(status, "TERMINAL")
    return {
        "job_id": str(row["job_id"]),
        "batch_identity": str(row["batch_identity"]),
        "attempt": int(row["attempt"]),
        "status": status,
        "provider_adapter_id": str(row["provider_adapter_id"]),
        "provider_id": str(row["provider_id"]),
        "model_id": str(row["model_id"]),
        "expected_records": int(row["expected_records"]),
        "received_records": int(row["received_records"]),
        "version": int(row["version"]),
        "action": action,
        "response_artifact_present": row["response_artifact_id"] is not None,
    }, ()


def teacher_cache_explain(
    state: SQLiteStateInspector,
    request_signature: str,
    artifact_root: Path | None = None,
) -> tuple[dict[str, Any], tuple[DiagnosticFinding, ...]]:
    rows = state.external_cache_rows(request_signature)
    if not rows:
        return {"request_signature": request_signature, "status": "MISS"}, ()
    row = rows[0]
    artifact_rows = state.artifact_rows(str(row["result_artifact_id"]))
    if not artifact_rows:
        return {
            "request_signature": request_signature,
            "status": "STALE",
            "result_artifact_id": str(row["result_artifact_id"]),
        }, (make_finding("DF303", evidence={"request_signature": request_signature}),)
    artifact = artifact_rows[0]
    if (
        str(artifact["content_hash"]) != str(row["result_artifact_hash"])
        or artifact["schema_id"] != "dataforge.teacher-result.ndjson"
        or artifact["schema_version"] != "1"
    ):
        return {
            "request_signature": request_signature,
            "status": "CORRUPT",
            "result_artifact_id": str(row["result_artifact_id"]),
        }, (make_finding("DF304", evidence={"request_signature": request_signature}),)
    if artifact_root is not None:
        verifier = ArtifactVerifier(artifact_root)
        ref = ArtifactRef(str(row["result_artifact_id"]), str(row["result_artifact_hash"]))
        if not verifier.physical_available():
            return {
                "request_signature": request_signature,
                "status": "STALE",
                "result_artifact_id": str(row["result_artifact_id"]),
            }, (make_finding("DF303", evidence={"request_signature": request_signature}),)
        if verifier.store is None or not verifier.store.exists(ref) or verifier.store.hash(ref) != ref.content_hash:
            return {
                "request_signature": request_signature,
                "status": "CORRUPT",
                "result_artifact_id": str(row["result_artifact_id"]),
            }, (make_finding("DF304", evidence={"request_signature": request_signature}),)
    return {
        "request_signature": request_signature,
        "status": "HIT",
        "result_artifact_id": str(row["result_artifact_id"]),
        "result_request_id": str(row["result_request_id"]),
        "result_ordinal": int(row["result_ordinal"]),
    }, ()


def verify_teacher_artifact(
    store: ArtifactStore, artifact: Artifact, ref: ArtifactRef
) -> tuple[DiagnosticFinding, ...]:
    if artifact.schema_id not in {REQUEST_SCHEMA, RESPONSE_SCHEMA, RESULT_SCHEMA}:
        return ()
    try:
        if artifact.schema_version != "1" or not store.exists(ref):
            return (make_finding("DF386", artifact=artifact.artifact_id),)
        if artifact.schema_id == REQUEST_SCHEMA:
            manifest, expected, requests = None, 0, 0
            for kind, value in iter_request_sections(store, ref):
                if kind == "manifest":
                    manifest = value
                elif kind == "expected":
                    expected += 1
                else:
                    requests += 1
            if not isinstance(manifest, dict) or manifest.get("expected_count") != expected or expected != requests:
                return (make_finding("DF301", artifact=artifact.artifact_id),)
            return ()
        if artifact.schema_id == RESPONSE_SCHEMA:
            manifest, rows = iter_response_rows(store, ref)
            seen: set[str] = set()
            count = 0
            for row in rows:
                request_id = row.get("request_id")
                if not isinstance(request_id, str) or request_id in seen:
                    return (make_finding("DF384", artifact=artifact.artifact_id),)
                seen.add(request_id)
                count += 1
            if manifest.get("received_count") != count:
                return (make_finding("DF382", artifact=artifact.artifact_id),)
            return ()
        seen: set[str] = set()
        count = 0
        for row in iter_json_lines(store, ref):
            request_id = row.get("request_id")
            if not isinstance(request_id, str) or request_id in seen:
                return (make_finding("DF386", artifact=artifact.artifact_id),)
            seen.add(request_id)
            if "output" not in row:
                return (make_finding("DF388", artifact=artifact.artifact_id),)
            count += 1
        if artifact.metadata.get("result_count") != count:
            return (make_finding("DF386", artifact=artifact.artifact_id),)
        return ()
    except (OSError, TypeError, ValueError, KeyError):
        return (make_finding("DF386", artifact=artifact.artifact_id),)
