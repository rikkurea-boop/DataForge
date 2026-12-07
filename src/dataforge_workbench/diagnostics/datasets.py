from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.datasets.verify import verify_dataset_manifest
from dataforge_workbench.diagnostics.artifacts import ArtifactVerifier
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.diagnostic import DiagnosticFinding

from .catalog import make_finding
from .state import SQLiteStateInspector


def _artifact_from_row(state: SQLiteStateInspector, row: Any) -> tuple[Artifact, ArtifactRef]:
    artifact = Artifact(
        artifact_id=str(row["artifact_id"]),
        content_hash=str(row["content_hash"]),
        size_bytes=int(row["size_bytes"]),
        media_type=str(row["media_type"]),
        schema_id=row["schema_id"],
        schema_version=row["schema_version"],
        producer_stage_signature=row["producer_stage_signature"],
        source_asset_id=row["source_asset_id"],
        metadata=state.decode_object(row["metadata_json"]),
        provenance=state.decode_object(row["provenance_json"]),
    )
    return artifact, ArtifactRef(artifact.artifact_id, artifact.content_hash)


def _store(root: Path | None) -> ArtifactStore | None:
    if root is None:
        return None
    verifier = ArtifactVerifier(root)
    return verifier.store if verifier.physical_available() else None


def qa_inspect(
    state_db: Path | None,
    artifact_root: Path | None,
    artifact_id: str,
) -> tuple[dict[str, Any], tuple[DiagnosticFinding, ...]]:
    if state_db is None:
        return {}, (make_finding("DF001", evidence={"configured": False}),)
    store = _store(artifact_root)
    try:
        with SQLiteStateInspector(state_db) as state:
            rows = state.artifact_rows(artifact_id)
            if not rows:
                return {}, (make_finding("DF013", artifact=artifact_id),)
            artifact, ref = _artifact_from_row(state, rows[0])
            if artifact.schema_id != "dataforge.qa-result.ndjson":
                return {}, (make_finding("DF423", artifact=artifact_id),)
            if store is None or not store.exists(ref):
                return {}, (make_finding("DF476", artifact=artifact_id),)
            from dataforge_workbench.datasets import common
            with store.open(ref) as stream:
                counts = Counter()
                findings = Counter()
                rows_seen = 0
                for row in common.iter_jsonl(stream):
                    rows_seen += 1
                    status = row.get("status")
                    if isinstance(status, str):
                        counts[status] += 1
                    for finding in row.get("findings", []):
                        if isinstance(finding, dict):
                            key = (finding.get("validator_id"), finding.get("detail_code"))
                            findings[key] += 1
            return {
                "artifact_id": artifact.artifact_id,
                "content_hash": artifact.content_hash,
                "candidate_count": rows_seen,
                "status_counts": dict(sorted(counts.items())),
                "finding_counts": {
                    f"{key[0]}:{key[1]}": value for key, value in sorted(findings.items())
                },
                "qa_policy_id": artifact.metadata.get("qa_policy_id"),
                "integrity_verified": store.hash(ref) == ref.content_hash,
            }, ()
    except FileNotFoundError:
        return {}, (make_finding("DF001", evidence={"configured": True}),)
    except (OSError, TypeError, ValueError, KeyError):
        return {}, (make_finding("DF423", artifact=artifact_id),)


def dataset_verify(
    state_db: Path | None,
    artifact_root: Path | None,
    manifest_artifact_id: str,
) -> tuple[dict[str, Any], tuple[DiagnosticFinding, ...]]:
    if state_db is None:
        return {}, (make_finding("DF001", evidence={"configured": False}),)
    store = _store(artifact_root)
    if store is None:
        return {}, (make_finding("DF476", artifact=manifest_artifact_id),)
    try:
        with SQLiteStateInspector(state_db) as state:
            rows = state.artifact_rows(manifest_artifact_id)
            if not rows:
                return {}, (make_finding("DF013", artifact=manifest_artifact_id),)
            artifact, ref = _artifact_from_row(state, rows[0])
            if artifact.schema_id != "dataforge.dataset-manifest.json":
                return {}, (make_finding("DF475", artifact=manifest_artifact_id),)
            result = verify_dataset_manifest(store, type("Manifest", (), {"artifact": artifact, "ref": ref})())
            findings = tuple(make_finding(code, artifact=manifest_artifact_id) for code in result.findings)
            return result.data | {
                "integrity_verified": result.ok,
                "status": "PASS" if result.ok else "FAIL",
            }, findings
    except FileNotFoundError:
        return {}, (make_finding("DF001", evidence={"configured": True}),)
    except (OSError, TypeError, ValueError, KeyError):
        return {}, (make_finding("DF499", artifact=manifest_artifact_id),)
