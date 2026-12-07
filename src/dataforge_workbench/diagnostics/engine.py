from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dataforge_workbench.connectors.identity import (
    compute_materialization_id,
    compute_source_asset_id,
)
from dataforge_workbench.domain.artifact import Artifact, ArtifactRef
from dataforge_workbench.domain.diagnostic import DiagnosticFinding
from dataforge_workbench.state.models import RunState, StageExecutionState

from .artifacts import ArtifactVerifier
from .cache import CacheExplainer
from .catalog import internal_error_finding, make_finding
from .datasets import dataset_verify, qa_inspect
from .documents import document_doctor, verify_document_artifact
from .fixes import apply_stale_cache_fix
from .media import verify_media_artifact
from .report import DiagnosticReport
from .state import (
    BASE_EXPECTED_TABLES,
    EXTERNAL_EXPECTED_TABLES,
    SQLiteStateInspector,
)
from .teachers import (
    teacher_cache_explain,
    teacher_doctor,
    teacher_status,
    verify_teacher_artifact,
)


def _exception_type(exc: BaseException) -> str:
    return f"{type(exc).__module__}.{type(exc).__qualname__}"


def _sha256_identity(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 71
        and value.startswith("sha256:")
        and all(char in "0123456789abcdef" for char in value[7:])
    )


def _artifact_lookup(
    state: SQLiteStateInspector,
    verifier: ArtifactVerifier,
    artifact_id: str,
) -> tuple[Artifact, ArtifactRef] | None:
    rows = state.artifact_rows(artifact_id)
    if not rows or verifier.store is None:
        return None
    row = rows[0]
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


class DiagnosticEngine:
    """Deterministic, read-only-by-default inspection of the M1 baseline."""

    def __init__(self, state_db: Path | None, artifact_root: Path | None):
        self.state_db = Path(state_db) if state_db is not None else None
        self.artifact_root = Path(artifact_root) if artifact_root is not None else None

    def _open_state(
        self,
    ) -> tuple[SQLiteStateInspector | None, tuple[DiagnosticFinding, ...]]:
        if self.state_db is None:
            return None, (make_finding("DF001", evidence={"configured": False}),)
        try:
            return SQLiteStateInspector(self.state_db), ()
        except FileNotFoundError:
            return None, (make_finding("DF001", evidence={"configured": True}),)
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return None, (
                make_finding(
                    "DF002",
                    evidence={"exception_type": _exception_type(exc)},
                ),
            )

    def _root_findings(
        self, verifier: ArtifactVerifier
    ) -> tuple[DiagnosticFinding, ...]:
        status = verifier.root_status()
        if status["exists"] and status["layout"]:
            return ()
        return (make_finding("DF009", evidence=status),)

    def _migration_findings(
        self, state: SQLiteStateInspector
    ) -> list[DiagnosticFinding]:
        findings: list[DiagnosticFinding] = []
        tables = state.table_names()
        expected_tables = set(BASE_EXPECTED_TABLES)
        if any(int(row["version"]) >= 3 for row in state.migration_rows()):
            expected_tables.update(EXTERNAL_EXPECTED_TABLES)
        missing_tables = sorted(expected_tables - tables)
        if missing_tables:
            findings.append(
                make_finding("DF003", evidence={"missing_tables": missing_tables})
            )
        if "schema_migrations" not in tables:
            findings.append(
                make_finding("DF004", evidence={"reason": "MIGRATION_TABLE_MISSING"})
            )
            return findings

        files = state.migration_files()
        known = {version: path for version, path in files}
        if not files:
            findings.append(
                make_finding("DF004", evidence={"reason": "MIGRATION_FILES_MISSING"})
            )
            return findings
        try:
            rows = state.migration_rows()
            versions = [int(row["version"]) for row in rows]
            if versions != list(range(1, len(versions) + 1)):
                findings.append(
                    make_finding("DF004", evidence={"reason": "VERSION_GAP"})
                )
            for row in rows:
                version = int(row["version"])
                path = known.get(version)
                if path is None:
                    findings.append(
                        make_finding(
                            "DF003",
                            evidence={
                                "version": version,
                                "reason": "UNKNOWN_FUTURE_VERSION",
                            },
                        )
                    )
                    continue
                checksum = f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"
                if row["name"] != path.stem or row["checksum"] != checksum:
                    findings.append(
                        make_finding(
                            "DF004",
                            evidence={
                                "version": version,
                                "reason": "CHECKSUM_OR_NAME_MISMATCH",
                            },
                        )
                    )
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            findings.append(
                make_finding(
                    "DF004",
                    evidence={"exception_type": _exception_type(exc)},
                )
            )
        return findings

    def _sqlite_findings(
        self, state: SQLiteStateInspector, *, deep: bool
    ) -> list[DiagnosticFinding]:
        findings: list[DiagnosticFinding] = []
        try:
            rows = state.integrity_check() if deep else state.quick_check()
            values = [str(row[0]) for row in rows]
            if values != ["ok"]:
                findings.append(
                    make_finding(
                        "DF005",
                        evidence={
                            "check": "integrity_check" if deep else "quick_check",
                            "results": values[:8],
                        },
                    )
                )
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            findings.append(
                make_finding("DF005", evidence={"exception_type": _exception_type(exc)})
            )
        try:
            rows = state.foreign_key_check()
            if rows:
                findings.append(
                    make_finding(
                        "DF006",
                        evidence={"violation_count": len(rows)},
                    )
                )
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            findings.append(
                make_finding("DF006", evidence={"exception_type": _exception_type(exc)})
            )
        return findings

    def _state_findings(
        self, state: SQLiteStateInspector, *, verify_cache_physical: bool = False
    ) -> list[DiagnosticFinding]:
        findings: list[DiagnosticFinding] = []
        try:
            runs = state.run_rows()
            for row in runs:
                if row["state"] not in {item.value for item in RunState}:
                    findings.append(
                        make_finding(
                            "DF007",
                            evidence={"run_id": row["run_id"], "field": "state"},
                        )
                    )
            stages = state.stage_rows()
            terminal_runs = {
                row["run_id"]
                for row in runs
                if row["state"] in {RunState.SUCCEEDED.value, RunState.FAILED.value}
            }
            active_terminal_runs = {
                row["run_id"]
                for row in stages
                if row["run_id"] in terminal_runs
                and row["state"] == StageExecutionState.RUNNING.value
            }
            for run_id in sorted(active_terminal_runs):
                findings.append(make_finding("DF018", evidence={"run_id": str(run_id)}))
            for row in stages:
                stage_id = str(row["stage_execution_id"])
                if row["state"] not in {item.value for item in StageExecutionState}:
                    findings.append(
                        make_finding(
                            "DF007", stage=stage_id, evidence={"field": "state"}
                        )
                    )
                try:
                    state.decode_dependencies(row)
                except (TypeError, ValueError, json.JSONDecodeError):
                    findings.append(
                        make_finding(
                            "DF007",
                            stage=stage_id,
                            evidence={"field": "input_dependency_hashes_json"},
                        )
                    )
                if (
                    bool(row["cache_hit"])
                    and row["state"] != StageExecutionState.SUCCEEDED.value
                ):
                    findings.append(
                        make_finding(
                            "DF007", stage=stage_id, evidence={"field": "cache_hit"}
                        )
                    )
                for output in state.stage_output_rows(stage_id):
                    if output["indexed_content_hash"] is None:
                        findings.append(
                            make_finding(
                                "DF013",
                                stage=stage_id,
                                artifact=str(output["artifact_id"]),
                            )
                        )
            for row in state.artifact_rows():
                try:
                    state.decode_object(row["metadata_json"])
                    state.decode_object(row["provenance_json"])
                except (TypeError, ValueError, json.JSONDecodeError):
                    findings.append(
                        make_finding(
                            "DF007",
                            artifact=str(row["artifact_id"]),
                            evidence={"field": "artifact_metadata_or_provenance"},
                        )
                    )
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            findings.append(
                make_finding("DF007", evidence={"exception_type": _exception_type(exc)})
            )

        try:
            artifacts = ArtifactVerifier(self.artifact_root)
            findings.extend(
                finding
                for explanation in CacheExplainer(state, artifacts).explain_all(
                    verify_physical=verify_cache_physical
                )
                for finding in explanation.findings
            )
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            findings.append(internal_error_finding(exc))
        findings.extend(self._source_findings(state))
        return findings

    def _source_findings(self, state: SQLiteStateInspector) -> list[DiagnosticFinding]:
        findings: list[DiagnosticFinding] = []
        try:
            if "source_materializations" not in state.table_names():
                return findings
            for row in state.source_materialization_rows():
                materialization_id = str(row["materialization_id"])
                source_asset_id = str(row["source_asset_id"])
                expected_asset_id = compute_source_asset_id(
                    source_id=str(row["source_id"]),
                    source_version=row["source_version"],
                    content_hash=str(row["content_hash"]),
                )
                expected_materialization_id = compute_materialization_id(
                    source_asset_id=source_asset_id,
                    artifact_id=str(row["artifact_id"]),
                    generation=int(row["generation"]),
                )
                connector_kind = str(row["connector_kind"])
                source_locator = str(row["source_locator"])
                common_invalid = (
                    not materialization_id
                    or not str(row["source_id"])
                    or not str(row["connection_id"])
                    or int(row["generation"]) < 1
                    or source_asset_id != expected_asset_id
                    or materialization_id != expected_materialization_id
                )
                if connector_kind == "local":
                    connector_invalid = (
                        not str(row["content_hash"]).startswith("sha256:")
                        or not source_locator.startswith("local://")
                        or source_locator.startswith("local:///")
                    )
                elif connector_kind == "plugin":
                    connector_invalid = not self._valid_plugin_source_history(
                        state, row, source_locator
                    )
                else:
                    connector_invalid = True
                if (
                    common_invalid
                    or connector_invalid
                ):
                    findings.append(
                        make_finding(
                            "DF109",
                            evidence={"materialization_id": materialization_id},
                        )
                    )
                try:
                    metadata = state.decode_object(row["metadata_json"])
                    provenance = state.decode_object(row["provenance_json"])
                    if not isinstance(metadata, dict) or not isinstance(provenance, dict):
                        raise TypeError("source metadata must be an object")
                except (TypeError, ValueError, json.JSONDecodeError):
                    findings.append(
                        make_finding(
                            "DF109",
                            evidence={"materialization_id": materialization_id},
                        )
                    )
                if not state.artifact_rows(str(row["artifact_id"])):
                    findings.append(
                        make_finding(
                            "DF106",
                            artifact=str(row["artifact_id"]),
                            evidence={"materialization_id": materialization_id},
                        )
                    )
        except Exception as exc:  # noqa: BLE001 - source state is diagnostic evidence
            findings.append(internal_error_finding(exc))
        return findings

    @staticmethod
    def _valid_plugin_source_history(state, row, source_locator: str) -> bool:
        from dataforge_workbench.connectors.identity import (
            compute_connection_id,
            compute_source_id,
        )
        from dataforge_workbench.plugins.models import PluginError
        from dataforge_workbench.plugins.url import canonicalize_url, classify_url

        plugin_classes = {
            "dataforge-plugin-direct-url": ("DIRECT_FILE", {"acquire", "extract"}),
            "dataforge-plugin-web-content": ("WEB_PAGE", {"extract"}),
        }

        try:
            provenance = state.decode_object(row["provenance_json"])
            metadata = state.decode_object(row["metadata_json"])
            if not isinstance(provenance, dict) or not isinstance(metadata, dict):
                return False
            plugin_id = provenance["plugin_id"]
            plugin_version = provenance["plugin_version"]
            operation = provenance.get("operation")
            expected_class, allowed_operations = plugin_classes[plugin_id]
            if (
                set(provenance) != {
                    "schema", "plugin_id", "plugin_version", "source", "revision",
                    "operation", "original_url", "acquired_at", "response_content_type",
                    "original_response_sha256", "configuration_fingerprint", "materialization_id",
                }
                or provenance.get("schema") != "dataforge.plugin.provenance.v1"
                or plugin_version != "1.0.0"
                or provenance.get("source") != "builtin"
                or provenance.get("revision") != "builtin:1.0.0"
                or operation not in allowed_operations
                or provenance.get("original_url") != source_locator
                or canonicalize_url(source_locator) != source_locator
                or not _sha256_identity(provenance.get("original_response_sha256"))
                or not _sha256_identity(provenance.get("configuration_fingerprint"))
                or provenance.get("materialization_id") != row["materialization_id"]
                or row["source_version"] is not None
                or metadata.get("logical_suffix") not in {".txt", ".md"}
                or metadata.get("plugin_id") != plugin_id
                or metadata.get("plugin_version") != plugin_version
                or metadata.get("response_content_type") not in {
                    "text/plain", "text/markdown", "text/x-markdown",
                    "text/html", "application/octet-stream",
                }
                or not isinstance(metadata.get("response_final_url"), str)
                or canonicalize_url(metadata["response_final_url"])
                != metadata["response_final_url"]
                or metadata.get("response_status") != 200
                or isinstance(metadata.get("response_status"), bool)
                or not isinstance(metadata.get("response_content_length"), str)
                or not isinstance(metadata.get("response_etag"), str)
                or not isinstance(metadata.get("response_last_modified"), str)
                or isinstance(metadata.get("extraction_block_count"), bool)
                or not isinstance(metadata.get("extraction_block_count"), int)
                or metadata["extraction_block_count"] < 0
                or not isinstance(metadata.get("extraction_content_sha256"), str)
            ):
                return False
            url_class, _ = classify_url(source_locator)
            if url_class != expected_class:
                return False
            expected_config = "sha256:" + hashlib.sha256(
                json.dumps(
                    {
                        "plugin_id": plugin_id,
                        "plugin_version": plugin_version,
                        "operation": operation,
                        "policy": "url-text-v1",
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if expected_config != provenance["configuration_fingerprint"]:
                return False
            if operation == "extract":
                source_suffix = Path(urlsplit(source_locator).path).suffix.lower()
                expected_suffix = (
                    ".md"
                    if expected_class == "WEB_PAGE" or source_suffix in {".html", ".htm", ".markdown"}
                    else source_suffix
                )
                if (
                    metadata["logical_suffix"] != expected_suffix
                    or metadata["extraction_content_sha256"] != row["content_hash"]
                ):
                    return False
            elif metadata["extraction_block_count"] != 0 or metadata["extraction_content_sha256"]:
                return False
            acquired_at = provenance.get("acquired_at")
            if not isinstance(acquired_at, str):
                return False
            parsed_time = datetime.fromisoformat(acquired_at)
            if parsed_time.utcoffset() is None or parsed_time.utcoffset().total_seconds() != 0:
                return False
            connection_id = compute_connection_id(
                kind="plugin", endpoint_identity=source_locator, namespace=plugin_id
            )
            source_id = compute_source_id(
                connector_kind="plugin",
                connection_identity={"kind": "plugin", "endpoint": source_locator, "plugin_id": plugin_id},
                connection_id=connection_id,
                provider_item_key=source_locator,
            )
            if row["connection_id"] != connection_id or row["source_id"] != source_id:
                return False
            artifacts = state.artifact_rows(str(row["artifact_id"]))
            if not artifacts:
                return False
            artifact_row = artifacts[0]
            artifact_metadata = state.decode_object(artifact_row["metadata_json"])
            artifact_provenance = state.decode_object(artifact_row["provenance_json"])
            if not isinstance(artifact_metadata, dict) or not isinstance(artifact_provenance, dict):
                return False
            return (
                artifact_row["content_hash"] == row["content_hash"]
                and artifact_row["source_asset_id"] == row["source_asset_id"]
                and _sha256_identity(str(artifact_row["content_hash"]))
                and artifact_metadata.get("source_id") == source_id
                and artifact_metadata.get("source_asset_id") == row["source_asset_id"]
                and artifact_provenance.get("connector_kind") == "plugin"
                and artifact_provenance.get("connection_id") == connection_id
                and artifact_provenance.get("source_id") == source_id
                and artifact_provenance.get("source_locator") == source_locator
                and artifact_provenance.get("materialization_id") == row["materialization_id"]
                and artifact_provenance.get("plugin") == provenance
            )
        except (KeyError, TypeError, ValueError, OverflowError, PluginError, OSError):
            return False

    def _source_physical_findings(
        self, state: SQLiteStateInspector, verifier: ArtifactVerifier
    ) -> list[DiagnosticFinding]:
        if (
            "source_materializations" not in state.table_names()
            or not verifier.physical_available()
        ):
            return []
        findings: list[DiagnosticFinding] = []
        for row in state.source_materialization_rows():
            artifact_rows = state.artifact_rows(str(row["artifact_id"]))
            if not artifact_rows:
                continue
            if artifact_rows[0]["content_hash"] != row["content_hash"]:
                findings.append(
                    make_finding(
                        "DF106",
                        artifact=str(row["artifact_id"]),
                        evidence={"materialization_id": str(row["materialization_id"])},
                    )
                )
                continue
            artifact_findings, _data = verifier.verify_row(artifact_rows[0])
            if artifact_findings:
                findings.append(
                    make_finding(
                        "DF106",
                        artifact=str(row["artifact_id"]),
                        evidence={"materialization_id": str(row["materialization_id"])},
                    )
                )
        return findings

    def _doctor_report(
        self, *, verify_cache_physical: bool = False
    ) -> DiagnosticReport:
        state, open_findings = self._open_state()
        verifier = ArtifactVerifier(self.artifact_root)
        findings = list(open_findings)
        data: dict[str, Any] = {
            "state_db_available": state is not None,
            "artifact_root": verifier.root_status(),
        }
        findings.extend(self._root_findings(verifier))
        if state is not None:
            try:
                data["tables"] = sorted(state.table_names())
                findings.extend(self._migration_findings(state))
                findings.extend(self._sqlite_findings(state, deep=False))
                findings.extend(
                    self._state_findings(
                        state, verify_cache_physical=verify_cache_physical
                    )
                )
            finally:
                state.close()
        return DiagnosticReport.build("doctor", data=data, findings=tuple(findings))

    def doctor(self, *, fix: bool = False) -> DiagnosticReport:
        try:
            initial = self._doctor_report(verify_cache_physical=fix)
            if not fix:
                return initial
            fix_results: list[DiagnosticFinding] = []
            if self.state_db is not None:
                for finding in initial.findings:
                    if finding.code in {"DF014", "DF017"}:
                        fix_results.append(
                            apply_stale_cache_fix(self.state_db, finding)
                        )
            after = self._doctor_report(verify_cache_physical=fix)
            data = dict(after.data)
            data["fixes"] = [
                {
                    "code": finding.code,
                    "stage_signature": finding.evidence.get("stage_signature"),
                }
                for finding in fix_results
            ]
            return DiagnosticReport.build(
                "doctor",
                data=data,
                findings=tuple(after.findings) + tuple(fix_results),
            )
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return DiagnosticReport.build(
                "doctor", findings=(internal_error_finding(exc),)
            )

    def _run_rows_or_finding(
        self, state: SQLiteStateInspector, run_id: str
    ) -> tuple[Any | None, tuple[DiagnosticFinding, ...]]:
        rows = state.run_rows(run_id)
        if not rows:
            return None, (
                make_finding(
                    "DF007", evidence={"run_id": run_id, "reason": "RUN_NOT_FOUND"}
                ),
            )
        return rows[0], ()

    def status(self, *, run_id: str | None = None) -> DiagnosticReport:
        try:
            state, findings = self._open_state()
            if state is None:
                return DiagnosticReport.build("status", findings=findings)
            try:
                data: dict[str, Any] = {"integrity_verified": False}
                if run_id is None:
                    runs = []
                    for row in state.run_rows():
                        stage_rows = state.stage_rows(str(row["run_id"]))
                        runs.append(
                            {
                                "run_id": str(row["run_id"]),
                                "pipeline_name": str(row["pipeline_name"]),
                                "persisted_state": str(row["state"]),
                                "stage_attempt_count": len(stage_rows),
                                "latest_persisted_update": str(row["updated_at"]),
                                "integrity_verified": False,
                            }
                        )
                    data["runs"] = runs
                else:
                    row, target_findings = self._run_rows_or_finding(state, run_id)
                    findings = tuple(findings) + target_findings
                    if row is not None:
                        stage_rows = state.stage_rows(run_id)
                        latest_by_index: dict[int, Any] = {}
                        for stage in stage_rows:
                            index = int(stage["stage_index"])
                            previous = latest_by_index.get(index)
                            if previous is None or int(stage["attempt"]) > int(
                                previous["attempt"]
                            ):
                                latest_by_index[index] = stage
                        data["run"] = {
                            "run_id": str(row["run_id"]),
                            "pipeline_name": str(row["pipeline_name"]),
                            "persisted_state": str(row["state"]),
                            "created_at": str(row["created_at"]),
                            "updated_at": str(row["updated_at"]),
                            "integrity_verified": False,
                            "stage_attempt_count": len(stage_rows),
                            "stages": [
                                {
                                    "stage_execution_id": str(
                                        stage["stage_execution_id"]
                                    ),
                                    "stage_index": int(stage["stage_index"]),
                                    "attempt": int(stage["attempt"]),
                                    "persisted_state": str(stage["state"]),
                                    "cache_hit": bool(stage["cache_hit"]),
                                    "output_count": len(
                                        state.stage_output_rows(
                                            str(stage["stage_execution_id"])
                                        )
                                    ),
                                }
                                for stage in sorted(
                                    latest_by_index.values(),
                                    key=lambda item: int(item["stage_index"]),
                                )
                            ],
                        }
                return DiagnosticReport.build("status", data=data, findings=findings)
            finally:
                state.close()
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return DiagnosticReport.build(
                "status", findings=(internal_error_finding(exc),)
            )

    def _artifact_rows_for_run(
        self, state: SQLiteStateInspector, run_id: str
    ) -> list[Any]:
        artifact_ids = {
            str(output["artifact_id"])
            for stage in state.stage_rows(run_id)
            for output in state.stage_output_rows(str(stage["stage_execution_id"]))
        }
        return [
            row
            for artifact_id in sorted(artifact_ids)
            for row in state.artifact_rows(artifact_id)
        ]

    def _verify_report(
        self,
        *,
        run_id: str | None = None,
        artifact_id: str | None = None,
    ) -> DiagnosticReport:
        state, open_findings = self._open_state()
        verifier = ArtifactVerifier(self.artifact_root)
        findings = list(open_findings)
        root_findings = self._root_findings(verifier)
        findings.extend(root_findings)
        data: dict[str, Any] = {
            "integrity_verified": state is not None and not root_findings,
            "artifacts": [],
        }
        if state is None:
            return DiagnosticReport.build("verify", data=data, findings=tuple(findings))
        try:
            if run_id is not None:
                _run, target_findings = self._run_rows_or_finding(state, run_id)
                if _run is None:
                    data["integrity_verified"] = False
                    findings.extend(target_findings)
                    return DiagnosticReport.build(
                        "verify", data=data, findings=tuple(findings)
                    )
            findings.extend(self._migration_findings(state))
            findings.extend(self._sqlite_findings(state, deep=True))
            findings.extend(self._state_findings(state))
            if artifact_id is not None:
                rows = state.artifact_rows(artifact_id)
                if not rows:
                    findings.append(
                        make_finding(
                            "DF013",
                            artifact=artifact_id,
                            evidence={"reason": "ARTIFACT_ROW_MISSING"},
                        )
                    )
            elif run_id is not None:
                rows = self._artifact_rows_for_run(state, run_id)
            else:
                rows = state.artifact_rows()
            artifact_findings, artifact_data = verifier.verify_rows(rows)
            findings.extend(artifact_findings)
            if verifier.physical_available() and verifier.store is not None:
                record_artifact_ids = {
                    str(row["artifact_id"])
                    for row in rows
                    if row["schema_id"] == "dataforge.record.ndjson"
                }
                producer_by_artifact: dict[str, set[str]] = {}
                if record_artifact_ids:
                    for stage in state.stage_rows(run_id):
                        producer = str(stage["stage_class"])
                        for output in state.stage_output_rows(
                            str(stage["stage_execution_id"])
                        ):
                            artifact_id = str(output["artifact_id"])
                            if artifact_id in record_artifact_ids:
                                producer_by_artifact.setdefault(
                                    artifact_id, set()
                                ).add(producer)
                for row in rows:
                    if row["schema_id"] not in {
                        "dataforge.media.audio.wav",
                        "dataforge.record.ndjson",
                    }:
                        if row["schema_id"] in {
                            "dataforge.teacher-request.ndjson",
                            "dataforge.teacher-response.ndjson",
                            "dataforge.teacher-result.ndjson",
                        }:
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
                            findings.extend(
                                verify_teacher_artifact(
                                    verifier.store,
                                    artifact,
                                    ArtifactRef(artifact.artifact_id, artifact.content_hash),
                                )
                            )
                        continue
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
                    producers = producer_by_artifact.get(artifact.artifact_id, set())
                    ref = ArtifactRef(artifact.artifact_id, artifact.content_hash)
                    if producers & {
                        "dataforge.documents.DocumentParseStage",
                        "dataforge.documents.DocumentSegmentStage",
                    }:
                        findings.extend(
                            verify_document_artifact(
                                verifier.store,
                                artifact,
                                ref,
                                input_lookup=lambda parent_id: _artifact_lookup(
                                    state, verifier, parent_id
                                ),
                            )
                        )
                    elif artifact.schema_id == "dataforge.media.audio.wav" or producers & {
                        "dataforge.media.AudioExtractStage",
                        "dataforge.media.ASRStage",
                        "dataforge.segmenters.ConversationSegmentStage",
                    }:
                        findings.extend(
                            verify_media_artifact(verifier.store, artifact, ref)
                        )
            findings.extend(self._source_physical_findings(state, verifier))
            data["artifacts"] = artifact_data
            signatures = {
                str(stage["stage_signature"])
                for stage in (
                    state.stage_rows(run_id)
                    if run_id is not None
                    else state.stage_rows()
                )
            }
            cache = CacheExplainer(state, verifier)
            explanations = [
                cache.explain(signature) for signature in sorted(signatures)
            ]
            findings.extend(
                finding
                for explanation in explanations
                for finding in explanation.findings
            )
            data["cache"] = [explanation.data for explanation in explanations]
            return DiagnosticReport.build("verify", data=data, findings=tuple(findings))
        finally:
            state.close()

    def verify(
        self,
        *,
        run_id: str | None = None,
        artifact_id: str | None = None,
    ) -> DiagnosticReport:
        try:
            return self._verify_report(run_id=run_id, artifact_id=artifact_id)
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return DiagnosticReport.build(
                "verify", findings=(internal_error_finding(exc),)
            )

    def media_doctor(self, **kwargs):
        from .media import media_doctor

        return media_doctor(**kwargs)

    def document_doctor(
        self,
        *,
        policy: str = "docling_then_unstructured",
        artifacts_path: Path | None = None,
    ) -> DiagnosticReport:
        try:
            data, findings = document_doctor(
                policy=policy, artifacts_path=artifacts_path
            )
            return DiagnosticReport.build(
                "doctor --documents", data=data, findings=findings
            )
        except Exception as exc:  # noqa: BLE001 - safe optional-dependency boundary
            return DiagnosticReport.build(
                "doctor --documents", findings=(internal_error_finding(exc),)
            )

    def teacher_doctor(self) -> DiagnosticReport:
        try:
            data, findings = teacher_doctor(self.state_db)
            return DiagnosticReport.build("doctor --teachers", data=data, findings=findings)
        except Exception as exc:  # noqa: BLE001
            return DiagnosticReport.build("doctor --teachers", findings=(internal_error_finding(exc),))

    def teacher_status(self, job_id: str) -> DiagnosticReport:
        state, findings = self._open_state()
        if state is None:
            return DiagnosticReport.build("teacher status", findings=findings)
        try:
            data, teacher_findings = teacher_status(state, job_id)
            return DiagnosticReport.build(
                "teacher status", data=data, findings=findings + teacher_findings
            )
        finally:
            state.close()

    def teacher_cache_explain(self, request_signature: str) -> DiagnosticReport:
        state, findings = self._open_state()
        if state is None:
            return DiagnosticReport.build("teacher cache-explain", findings=findings)
        try:
            data, cache_findings = teacher_cache_explain(
                state, request_signature, self.artifact_root
            )
            return DiagnosticReport.build(
                "teacher cache-explain", data=data, findings=findings + cache_findings
            )
        finally:
            state.close()

    def qa_inspect(self, artifact_id: str) -> DiagnosticReport:
        try:
            data, findings = qa_inspect(self.state_db, self.artifact_root, artifact_id)
            return DiagnosticReport.build("qa inspect", data=data, findings=findings)
        except Exception as exc:  # noqa: BLE001 - safe diagnostic boundary
            return DiagnosticReport.build(
                "qa inspect", findings=(internal_error_finding(exc),)
            )

    def dataset_verify(self, artifact_id: str) -> DiagnosticReport:
        try:
            data, findings = dataset_verify(
                self.state_db, self.artifact_root, artifact_id
            )
            return DiagnosticReport.build(
                "dataset verify", data=data, findings=findings
            )
        except Exception as exc:  # noqa: BLE001 - safe diagnostic boundary
            return DiagnosticReport.build(
                "dataset verify", findings=(internal_error_finding(exc),)
            )

    def diagnose(self, *, run_id: str | None = None) -> DiagnosticReport:
        try:
            doctor = self.doctor()
            verify = self.verify(run_id=run_id)
            return DiagnosticReport.build(
                "diagnose",
                data={"doctor": doctor.as_dict(), "verify": verify.as_dict()},
                findings=doctor.findings + verify.findings,
            )
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return DiagnosticReport.build(
                "diagnose", findings=(internal_error_finding(exc),)
            )

    def inspect(self, kind: str, identifier: str) -> DiagnosticReport:
        try:
            state, open_findings = self._open_state()
            if state is None:
                return DiagnosticReport.build("inspect", findings=open_findings)
            try:
                if kind == "run":
                    row, target_findings = self._run_rows_or_finding(state, identifier)
                    if row is None:
                        return DiagnosticReport.build(
                            "inspect", findings=target_findings
                        )
                    stages = state.stage_rows(identifier)
                    data = {
                        "kind": kind,
                        "run": {
                            "run_id": str(row["run_id"]),
                            "pipeline_name": str(row["pipeline_name"]),
                            "persisted_state": str(row["state"]),
                            "created_at": str(row["created_at"]),
                            "updated_at": str(row["updated_at"]),
                            "stages": [
                                self._stage_data(state, stage) for stage in stages
                            ],
                        },
                    }
                elif kind == "stage":
                    rows = [
                        row
                        for row in state.stage_rows()
                        if row["stage_execution_id"] == identifier
                    ]
                    if not rows:
                        return DiagnosticReport.build(
                            "inspect",
                            findings=(
                                make_finding(
                                    "DF007",
                                    stage=identifier,
                                    evidence={"reason": "STAGE_NOT_FOUND"},
                                ),
                            ),
                        )
                    data = {"kind": kind, "stage": self._stage_data(state, rows[0])}
                elif kind == "artifact":
                    rows = state.artifact_rows(identifier)
                    if not rows:
                        return DiagnosticReport.build(
                            "inspect",
                            findings=(
                                make_finding(
                                    "DF013",
                                    artifact=identifier,
                                    evidence={"reason": "ARTIFACT_NOT_FOUND"},
                                ),
                            ),
                        )
                    row = rows[0]
                    physical = ArtifactVerifier(self.artifact_root)
                    ref_present = physical.store is not None and physical.store.exists(
                        ArtifactRef(identifier, str(row["content_hash"]))
                    )
                    metadata = state.decode_object(row["metadata_json"])
                    provenance = state.decode_object(row["provenance_json"])
                    data = {
                        "kind": kind,
                        "artifact": {
                            "artifact_id": str(row["artifact_id"]),
                            "content_hash": str(row["content_hash"]),
                            "size_bytes": int(row["size_bytes"]),
                            "media_type": str(row["media_type"]),
                            "schema_id": row["schema_id"],
                            "schema_version": row["schema_version"],
                            "producer_stage_signature": row["producer_stage_signature"],
                            "source_asset_id": row["source_asset_id"],
                            "metadata_keys": sorted(str(key) for key in metadata),
                            "provenance_keys": sorted(str(key) for key in provenance),
                            "published_at": str(row["published_at"]),
                            "physical_present": bool(ref_present),
                            "hash_verified": False,
                        },
                    }
                else:
                    return DiagnosticReport.build(
                        "inspect",
                        findings=(
                            make_finding(
                                "DF007", evidence={"reason": "UNKNOWN_INSPECT_TARGET"}
                            ),
                        ),
                    )
                return DiagnosticReport.build(
                    "inspect", data=data, findings=open_findings
                )
            finally:
                state.close()
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return DiagnosticReport.build(
                "inspect", findings=(internal_error_finding(exc),)
            )

    def _stage_data(self, state: SQLiteStateInspector, row: Any) -> dict[str, object]:
        dependencies = list(state.decode_dependencies(row))
        outputs = [
            {
                "ordinal": int(output["ordinal"]),
                "artifact_id": str(output["artifact_id"]),
                "content_hash": output["indexed_content_hash"],
            }
            for output in state.stage_output_rows(str(row["stage_execution_id"]))
        ]
        return {
            "stage_execution_id": str(row["stage_execution_id"]),
            "run_id": str(row["run_id"]),
            "stage_index": int(row["stage_index"]),
            "stage_class": str(row["stage_class"]),
            "stage_version": str(row["stage_version"]),
            "signature_schema_version": str(row["signature_schema_version"]),
            "stage_signature": str(row["stage_signature"]),
            "input_dependency_hashes": dependencies,
            "attempt": int(row["attempt"]),
            "persisted_state": str(row["state"]),
            "cache_hit": bool(row["cache_hit"]),
            "started_at": str(row["started_at"]),
            "finished_at": row["finished_at"],
            "outputs": outputs,
        }

    def artifacts(self, *, run_id: str | None = None) -> DiagnosticReport:
        try:
            state, findings = self._open_state()
            verifier = ArtifactVerifier(self.artifact_root)
            findings = tuple(findings) + self._root_findings(verifier)
            if state is None:
                return DiagnosticReport.build("artifacts", findings=findings)
            try:
                if run_id is not None:
                    _run, target_findings = self._run_rows_or_finding(state, run_id)
                    findings = findings + target_findings
                    if _run is None:
                        return DiagnosticReport.build(
                            "artifacts",
                            data={"artifacts": []},
                            findings=findings,
                        )
                rows = (
                    self._artifact_rows_for_run(state, run_id)
                    if run_id is not None
                    else state.artifact_rows()
                )
                data = {
                    "artifacts": [
                        {
                            "artifact_id": str(row["artifact_id"]),
                            "content_hash": str(row["content_hash"]),
                            "size_bytes": int(row["size_bytes"]),
                            "media_type": str(row["media_type"]),
                            "schema_id": row["schema_id"],
                            "schema_version": row["schema_version"],
                            "producer_stage_signature": row["producer_stage_signature"],
                            "source_asset_id": row["source_asset_id"],
                            "published_at": str(row["published_at"]),
                            "physical_present": verifier.store is not None
                            and verifier.store.exists(
                                ArtifactRef(
                                    str(row["artifact_id"]), str(row["content_hash"])
                                )
                            ),
                        }
                        for row in rows
                    ]
                }
                return DiagnosticReport.build("artifacts", data=data, findings=findings)
            finally:
                state.close()
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return DiagnosticReport.build(
                "artifacts", findings=(internal_error_finding(exc),)
            )

    def cache_explain(self, signature: str) -> DiagnosticReport:
        try:
            state, findings = self._open_state()
            if state is None:
                return DiagnosticReport.build("cache explain", findings=findings)
            try:
                explanation = CacheExplainer(
                    state, ArtifactVerifier(self.artifact_root)
                ).explain(signature)
                return DiagnosticReport.build(
                    "cache explain",
                    data=explanation.data,
                    findings=tuple(findings) + explanation.findings,
                )
            finally:
                state.close()
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return DiagnosticReport.build(
                "cache explain", findings=(internal_error_finding(exc),)
            )

    def state_explain(
        self, run_id: str, *, stage_index: int | None = None
    ) -> DiagnosticReport:
        try:
            state, findings = self._open_state()
            if state is None:
                return DiagnosticReport.build("state explain", findings=findings)
            try:
                run, target_findings = self._run_rows_or_finding(state, run_id)
                findings = tuple(findings) + target_findings
                if run is None:
                    return DiagnosticReport.build("state explain", findings=findings)
                stages = state.stage_rows(run_id, stage_index)
                attempts = []
                for row in stages:
                    if row["state"] == StageExecutionState.RUNNING.value:
                        reason = "RUNNING"
                    elif row["state"] == StageExecutionState.INTERRUPTED.value:
                        reason = "INTERRUPTED"
                    elif row["state"] == StageExecutionState.FAILED.value:
                        reason = "FAILED"
                    elif bool(row["cache_hit"]):
                        reason = "CACHE_HIT"
                    else:
                        reason = "COMMITTED_SUCCESS"
                    attempts.append(
                        {
                            "stage_execution_id": str(row["stage_execution_id"]),
                            "stage_index": int(row["stage_index"]),
                            "attempt": int(row["attempt"]),
                            "persisted_state": str(row["state"]),
                            "reason": reason,
                            "cache_hit": bool(row["cache_hit"]),
                            "stage_signature": str(row["stage_signature"]),
                            "dependency_count": len(state.decode_dependencies(row)),
                            "output_count": len(
                                state.stage_output_rows(str(row["stage_execution_id"]))
                            ),
                            "started_at": str(row["started_at"]),
                            "finished_at": row["finished_at"],
                        }
                    )
                data = {
                    "run_id": run_id,
                    "pipeline_name": str(run["pipeline_name"]),
                    "persisted_state": str(run["state"]),
                    "attempts": attempts,
                }
                return DiagnosticReport.build(
                    "state explain", data=data, findings=findings
                )
            finally:
                state.close()
        except Exception as exc:  # noqa: BLE001 - map unknown failures to safe findings
            return DiagnosticReport.build(
                "state explain", findings=(internal_error_finding(exc),)
            )
