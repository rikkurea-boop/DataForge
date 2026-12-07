from __future__ import annotations

import hashlib
import re
import stat
from pathlib import Path
from typing import Any

from dataforge_workbench.desktop.errors import ProtocolFault

_SAFE_EVIDENCE_KEYS = frozenset(
    {"run_id", "artifact", "stage", "reason", "field", "table", "scope", "backend_id", "configured", "count", "limit", "action", "source_kind", "record_count"}
)
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9:_-]{1,160}$")
_MAX_SAFE_FIXES = 10


class DesktopOperationsService:
    """Small typed Desktop facade over existing M12 and DiagnosticEngine APIs."""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)
        self.state_db = self.workspace / "state" / "dataforge.sqlite"
        self.artifact_root = self.workspace / "artifacts"

    def _verified_dataset(self, artifact_id: str, content_hash: str) -> dict[str, Any]:
        from dataforge_workbench.desktop.data_pages import DatasetReviewService, DesktopDataError

        try:
            dataset = DatasetReviewService(self.state_db, self.artifact_root).dataset_get(
                manifest_artifact_id=artifact_id
            )
        except DesktopDataError as exc:
            raise ProtocolFault(exc.code) from None
        if dataset["manifest_content_hash"] != content_hash:
            raise ProtocolFault("DF477")
        if dataset["verification_state"] != "VALID":
            raise ProtocolFault(dataset.get("diagnostic_code") or "DF475")
        return dataset

    def search(
        self,
        *,
        artifact_id: str,
        content_hash: str,
        query: str,
        limit: str,
        cursor: str,
    ) -> dict[str, Any]:
        dataset = self._verified_dataset(artifact_id, content_hash)
        from dataforge_workbench.tools.api import API_VERSION
        from dataforge_workbench.tools.service import ToolsService

        payload: dict[str, Any] = {
            "schema_version": API_VERSION,
            "manifest_ref": {"artifact_id": artifact_id, "content_hash": content_hash},
            "query": query,
            "limit": int(limit),
        }
        if cursor:
            payload["cursor"] = cursor
        result = ToolsService(self.workspace).invoke("search_corpus", payload)
        if not result["ok"]:
            raise ProtocolFault(_tool_error_code(result))
        data = result["data"]
        return {
            "dataset_id": dataset["dataset_id"],
            "manifest_artifact_id": artifact_id,
            "manifest_content_hash": content_hash,
            "results": [
                {
                    key: row[key]
                    for key in (
                        "record_id", "source_asset_id", "record_content_sha256",
                        "record_artifact_id", "record_artifact_hash", "snippet", "matched_terms",
                    )
                }
                for row in data["results"]
            ],
            "page": {
                "limit": data["page"]["limit"],
                "next_cursor": data["page"]["next_cursor"] or "",
                "end": data["page"]["end"],
            },
        }

    def prepare_export(self, *, artifact_id: str, content_hash: str) -> dict[str, Any]:
        dataset = self._verified_dataset(artifact_id, content_hash)
        return {
            "verification_state": "VALID",
            "manifest_artifact_id": artifact_id,
            "manifest_content_hash": content_hash,
            "dataset_id": dataset["dataset_id"],
            "manifest_schema": dataset["manifest_schema"],
            "quality_ceiling": "SILVER",
            "counts": dataset["counts"],
            "split_counts": dataset["split_counts"],
        }

    def run_export(
        self, *, artifact_id: str, content_hash: str, destination_root: str | Path
    ) -> dict[str, Any]:
        self._verified_dataset(artifact_id, content_hash)
        root = Path(destination_root)
        try:
            info = root.lstat()
        except OSError:
            raise ProtocolFault("DF601") from None
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise ProtocolFault("DF601")

        name_hash = hashlib.sha256(f"{artifact_id}\0{content_hash}".encode()).hexdigest()[:16]
        output_name = f"dataforge-dataset-{name_hash}"
        from dataforge_workbench.tools.api import API_VERSION
        from dataforge_workbench.tools.service import ToolsService

        result = ToolsService(self.workspace, export_root=root).invoke(
            "export_dataset",
            {
                "schema_version": API_VERSION,
                "manifest_ref": {"artifact_id": artifact_id, "content_hash": content_hash},
                "destination": output_name,
            },
        )
        if not result["ok"]:
            raise ProtocolFault(_tool_error_code(result))
        data = result["data"]
        return {
            "dataset_id": data["dataset_id"],
            "manifest_artifact_id": artifact_id,
            "manifest_content_hash": content_hash,
            "output_name": output_name,
            "files": data["files"],
            "result": "TECHNICAL EXPORT SUCCESS",
            "quality_ceiling": "SILVER",
            "overwrite": False,
        }

    def diagnostic_status(self) -> dict[str, Any]:
        from dataforge_workbench.diagnostics.engine import DiagnosticEngine

        return _safe_report(DiagnosticEngine(self.state_db, self.artifact_root).doctor())

    def diagnostic_doctor(self) -> dict[str, Any]:
        from dataforge_workbench.desktop.capabilities import CapabilityRegistry
        from dataforge_workbench.diagnostics.engine import DiagnosticEngine

        engine = DiagnosticEngine(self.state_db, self.artifact_root)
        reports = [
            engine.doctor(),
            engine.teacher_doctor(),
        ]
        candidates = sum(
            finding.code in {"DF014", "DF017"}
            for finding in reports[0].findings
        )
        return {
            "reports": [_safe_report(report) for report in reports],
            "capabilities": CapabilityRegistry().snapshot(),
            "safe_fix_candidate_count": candidates,
            "safe_fix_available": 0 < candidates <= _MAX_SAFE_FIXES,
            "safe_fix_limit": _MAX_SAFE_FIXES,
        }

    def diagnostic_verify(self, *, kind: str, identifier: str) -> dict[str, Any]:
        from dataforge_workbench.diagnostics.engine import DiagnosticEngine

        engine = DiagnosticEngine(self.state_db, self.artifact_root)
        report = (
            engine.verify(run_id=identifier)
            if kind == "run"
            else engine.verify(artifact_id=identifier)
        )
        return _safe_report(report)

    def diagnostic_fix_safe(self, *, confirmation: str, expected_count: str) -> dict[str, Any]:
        if confirmation != "REVALIDATE_STALE_CACHE_MAPPINGS":
            raise ProtocolFault("DF618")
        from dataforge_workbench.diagnostics.engine import DiagnosticEngine
        from dataforge_workbench.diagnostics.fixes import apply_stale_cache_fix

        engine = DiagnosticEngine(self.state_db, self.artifact_root)
        initial = engine.doctor()
        candidates = [finding for finding in initial.findings if finding.code in {"DF014", "DF017"}]
        if len(candidates) != int(expected_count) or not 1 <= len(candidates) <= _MAX_SAFE_FIXES:
            raise ProtocolFault("DF618")
        outcomes = [
            _safe_finding(apply_stale_cache_fix(self.state_db, finding))
            for finding in candidates
        ]
        return {
            "reports": [_safe_report(engine.doctor())],
            "fix_results": outcomes,
            "applied_count": sum(item["code"] == "DF020" for item in outcomes),
        }


def _tool_error_code(result: dict[str, Any]) -> str:
    diagnostics = result.get("diagnostics")
    findings = diagnostics.get("findings", []) if isinstance(diagnostics, dict) else []
    code = findings[0].get("code") if findings and isinstance(findings[0], dict) else None
    return code if isinstance(code, str) else "DF611"


def _safe_finding(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        value = {
            "code": value.code,
            "severity": int(value.severity),
            "stage": value.stage,
            "artifact": value.artifact,
            "safe_summary": value.safe_summary,
            "suggested_action": value.suggested_action,
            "auto_fixable": value.auto_fixable,
            "evidence": dict(value.evidence),
        }
    allowed = {"code", "severity", "stage", "artifact", "safe_summary", "suggested_action", "auto_fixable"}
    evidence: dict[str, Any] = {}
    raw = value.get("evidence")
    if isinstance(raw, dict):
        for key, item in raw.items():
            if key not in _SAFE_EVIDENCE_KEYS:
                continue
            if isinstance(item, int) or (
                isinstance(item, str) and _SAFE_TOKEN.fullmatch(item)
            ):
                evidence[key] = item
    finding = {key: value[key] for key in allowed if key in value}
    for key in ("stage", "artifact"):
        item = finding.get(key)
        if item is not None and (not isinstance(item, str) or not _SAFE_TOKEN.fullmatch(item)):
            finding.pop(key, None)
    finding["evidence"] = evidence
    return finding


def _safe_report(report: Any) -> dict[str, Any]:
    value = report.as_dict()
    data = value.get("data", {})
    safe_data: dict[str, Any] = {}
    if "state_db_available" in data:
        safe_data["state_db_available"] = bool(data["state_db_available"])
    if "integrity_verified" in data:
        safe_data["integrity_verified"] = bool(data["integrity_verified"])
    if isinstance(data.get("tables"), list):
        safe_data["table_count"] = min(len(data["tables"]), 100)
    if isinstance(data.get("backends"), dict):
        safe_data["backends"] = {
            name: {"available": bool(item.get("available"))}
            for name, item in data["backends"].items()
            if name in {"docling", "unstructured", "plaintext"} and isinstance(item, dict)
        }
        safe_data["ocr_enabled"] = bool(data.get("ocr_enabled"))
    for key in ("network_required", "network", "teacher_tables"):
        if isinstance(data.get(key), bool):
            safe_data[key] = data[key]
    for key in ("ffmpeg_version_label", "ffprobe_version_label"):
        item = data.get(key)
        if isinstance(item, str) and len(item) <= 96 and "/" not in item and "\\" not in item:
            safe_data[key] = item
    raw_findings = value.get("findings", [])
    findings = [_safe_finding(item) for item in raw_findings[:50]]
    summary = value.get("summary", {})
    return {
        "schema_version": value["schema_version"],
        "command": value["command"],
        "ok": bool(value["ok"]),
        "summary": {key: summary[key] for key in ("highest_severity", "info", "warning", "error", "critical") if key in summary},
        "data": safe_data,
        "findings": findings,
        "findings_truncated": len(raw_findings) > 50,
    }
