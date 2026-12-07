from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import unicodedata
import uuid
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.artifacts.store import ArtifactStore
from dataforge_workbench.diagnostics.catalog import make_finding
from dataforge_workbench.diagnostics.engine import DiagnosticEngine
from dataforge_workbench.diagnostics.redaction import redact_json
from dataforge_workbench.diagnostics.report import DiagnosticReport, canonical_json
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.plugins.host import PluginHost
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.plugins.protocol import validate_secret_handles
from dataforge_workbench.plugins.registry import PluginRegistry
from dataforge_workbench.plugins.url import has_sensitive_query_params
from dataforge_workbench.state import (
    LocalFileLock,
    ReviewNotFound,
    ReviewRepository,
    SQLiteSourceStateRepository,
    StateError,
)

from .api import (
    DEFAULT_PAGE_SIZE,
    MAX_PAGE_SIZE,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    TOOL_NAMES,
    ToolError,
    failure,
    make_cursor,
    page_limit,
    read_cursor,
    success,
    validate_envelope,
)
from .search import (
    MAX_MANIFEST_BYTES,
    SearchFailure,
    _manifest_payload,
    _ref,
    search_corpus,
)

_SECRET_KEY = re.compile(
    r"(?:secret|password|passwd|token|api[_-]?key|authorization|cookie|credential)",
    re.IGNORECASE,
)
_BEARER_CREDENTIAL = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{4,}")
_BASIC_CREDENTIAL = re.compile(
    r"(?i)\bbasic\s+(?:[A-Za-z0-9+/]{8,}={0,2}|[A-Za-z0-9._-]*[0-9+/=_-][A-Za-z0-9._-]{3,})"
)
_URI_USERINFO = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^/@\s]+@")
_TOKEN_PREFIX = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{6,}|(?:hf|ghp|gho|ghs|ghu|github_pat)_[A-Za-z0-9_-]{4,})"
)
_URL_IN_TEXT = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s\"'<>]+")
_CANONICAL_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]*(?::[A-Za-z0-9._+-]+)+")
_MAX_BULK_IDS = 100
_MAX_TASKS_PER_CALL = 10
_MAX_REVIEW_PAGE_SIZE = 50
_MAX_REVIEW_CURSOR_BYTES = 1024
_MAX_DIAGNOSTIC_PAGE_SIZE = 20
_MAX_DIAGNOSTIC_CURSOR_BYTES = 2048
_COPY_CHUNK = 1024 * 1024
MAX_SOURCE_BYTES = 1024 * 1024 * 1024


def _validate_source_size(size_bytes: int) -> None:
    if type(size_bytes) is not int or size_bytes < 0 or size_bytes > MAX_SOURCE_BYTES:
        raise ToolError("DF602", field="relative_path")


def _source_fingerprint(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _canonical_identifier(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 256
        or _CANONICAL_ID.fullmatch(value) is None
    ):
        raise ToolError("DF600", field=field)
    return value


def _fields(payload: Mapping[str, Any], required: set[str], optional: set[str] = frozenset()) -> None:
    if not required.issubset(payload) or set(payload) - required - optional - {"schema_version"}:
        raise ToolError("DF600")


def _string_contains_secret(value: str) -> bool:
    if (
        _BEARER_CREDENTIAL.search(value)
        or _BASIC_CREDENTIAL.search(value)
        or _URI_USERINFO.search(value)
        or _TOKEN_PREFIX.search(value)
    ):
        return True
    for match in _URL_IN_TEXT.finditer(value):
        try:
            query = urlsplit(match.group(0)).query
        except ValueError:
            continue
        if query and has_sensitive_query_params(query):
            return True
    return False


def _reject_secrets(value: Any) -> None:
    if isinstance(value, Mapping):
        normalized: set[str] = set()
        for key, item in value.items():
            if not isinstance(key, str):
                raise ToolError("DF600")
            name = unicodedata.normalize("NFKC", key)
            if name in normalized:
                raise ToolError("DF600")
            normalized.add(name)
            if _SECRET_KEY.search(name):
                raise ToolError("DF601")
            _reject_secrets(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_secrets(item)
    elif isinstance(value, str) and _string_contains_secret(value):
        raise ToolError("DF601")


def _finding_page(
    report: DiagnosticReport,
    *,
    target_type: str,
    target_id: str,
    limit: int,
    cursor: Any,
) -> dict[str, Any]:
    full = report.as_dict()
    binding = {
        "schema_version": "dataforge.tools.cursor.v1",
        "tool": "diagnose",
        "target_type": target_type,
        "target_id": target_id,
        "limit": limit,
        "report_sha256": hashlib.sha256(canonical_json(full).encode("utf-8")).hexdigest(),
    }
    offset = 0
    if cursor is not None:
        decoded = read_cursor(cursor, binding, max_bytes=_MAX_DIAGNOSTIC_CURSOR_BYTES)
        if type(decoded.get("offset")) is not int or decoded["offset"] < 0:
            raise ToolError("DF603")
        offset = decoded["offset"]
    findings = full["findings"]
    page = findings[offset : offset + limit]
    next_cursor = None
    if offset + len(page) < len(findings):
        next_cursor = make_cursor(
            {**binding, "offset": offset + len(page)},
            max_bytes=_MAX_DIAGNOSTIC_CURSOR_BYTES,
        )
    full["findings"] = page
    full["data"] = {
        **full["data"],
        "page": {"limit": limit, "next_cursor": next_cursor, "end": next_cursor is None},
    }
    return full


class ToolsService:
    """Transport-neutral, bounded facade over existing local DataForge services."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        state_db: str | Path | None = None,
        artifact_root: str | Path | None = None,
        source_root: str | Path | None = None,
        export_root: str | Path | None = None,
        plugin_registry: PluginRegistry | None = None,
        plugin_host: PluginHost | None = None,
    ) -> None:
        from dataforge_workbench.cli.single_node import _require_initialized, workspace_paths

        self.root, self.state_path, self.artifact_path = workspace_paths(
            workspace, state_db=state_db, artifact_root=artifact_root
        )
        _require_initialized(self.root, self.state_path, self.artifact_path)
        self.source_root = Path(source_root) if source_root is not None else self.root / "sources"
        self.export_root = Path(export_root) if export_root is not None else self.root / "exports"
        self.store: ArtifactStore = LocalArtifactStore(self.artifact_path, create=False)
        self.plugin_registry = plugin_registry
        self.plugin_host = plugin_host

    def invoke(self, name: str, request: Any) -> dict[str, Any]:
        if name not in TOOL_NAMES:
            return failure("unknown", "DF600")
        try:
            payload = validate_envelope(name, request)
            _reject_secrets(payload)
            handler = getattr(self, f"_{name}")
            data = handler(payload)
            return success(name, data)
        except ToolError as exc:
            return failure(name, exc.code, field=exc.field)
        except SearchFailure as exc:
            return failure(name, exc.code)
        except Exception as exc:  # noqa: BLE001 - boundary returns catalog codes only
            code = getattr(exc, "diagnostic_code", None)
            if not isinstance(code, str):
                code = "DF607" if name == "search_corpus" else "DF611"
            try:
                make_finding(code)
            except ValueError:
                code = "DF611"
            return failure(name, code)

    def _search_corpus(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._verify_registered_dataset_manifest(_ref(payload.get("manifest_ref")))
        return search_corpus(self.store, payload)

    def _ingest_source(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        _fields(payload, {"schema_version", "relative_path"})
        relative = payload["relative_path"]
        if (
            not isinstance(relative, str)
            or not relative
            or "\\" in relative
            or "\x00" in relative
        ):
            raise ToolError("DF601", field="relative_path")
        pure = PurePosixPath(relative)
        if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
            raise ToolError("DF601", field="relative_path")
        root = self.source_root
        try:
            root_lstat = root.lstat()
        except OSError:
            raise ToolError("DF613") from None
        if stat.S_ISLNK(root_lstat.st_mode) or not stat.S_ISDIR(root_lstat.st_mode):
            raise ToolError("DF601")
        resolved_root = root.resolve(strict=True)
        target = resolved_root
        try:
            for part in pure.parts:
                target = target / part
                info = target.lstat()
                if stat.S_ISLNK(info.st_mode):
                    raise ToolError("DF601", field="relative_path")
            resolved = target.resolve(strict=True)
            resolved.relative_to(resolved_root)
            info = resolved.stat()
        except ToolError:
            raise
        except (OSError, ValueError):
            raise ToolError("DF613") from None
        if not stat.S_ISREG(info.st_mode):
            raise ToolError("DF601", field="relative_path")
        _validate_source_size(info.st_size)
        from dataforge_workbench.connectors import ConnectionConfig
        from dataforge_workbench.connectors.errors import ConnectorError
        from dataforge_workbench.sources.service import SourceIngestionService

        try:
            with SQLiteSourceStateRepository(self.state_path) as state:
                service = SourceIngestionService(
                    state=state, store=self.store, lock_root=self.root / ".dataforge" / "source-locks"
                )
                results = service.ingest(
                    ConnectionConfig(kind="local", endpoint=str(resolved), options={"recursive": False})
                )
        except ConnectorError as exc:
            raise ToolError(getattr(exc, "diagnostic_code", "DF111")) from None
        if len(results) != 1:
            raise ToolError("DF111")
        try:
            after_info = resolved.stat()
        except (OSError, ValueError):
            raise ToolError("DF105") from None
        _validate_source_size(after_info.st_size)
        if _source_fingerprint(info) != _source_fingerprint(after_info):
            raise ToolError("DF105")
        item = results[0]
        return {
            "source_asset_id": item.materialized.asset.id,
            "artifact_id": item.materialized.artifact.artifact_id,
            "content_hash": item.materialized.asset.content_hash,
            "materialization_id": item.materialization_id,
            "reused": item.reused,
        }

    def _start_job(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if "operation" not in payload:
            raise ToolError("DF600")
        operation = payload["operation"]
        max_tasks = payload.get("max_tasks", 1)
        if type(max_tasks) is not int or not 1 <= max_tasks <= _MAX_TASKS_PER_CALL:
            raise ToolError("DF602", field="max_tasks")
        from dataforge_workbench.multiworker.service import MultiworkerService

        try:
            with MultiworkerService(
                self.root, state_db=self.state_path, artifact_root=self.artifact_path
            ) as service:
                if operation == "source_profile":
                    _fields(
                        payload,
                        {"schema_version", "operation", "materialization_ids", "profile"},
                        {"teacher", "max_tasks"},
                    )
                    ids = payload["materialization_ids"]
                    profile = payload["profile"]
                    teacher = payload.get("teacher", "none")
                    if (
                        not isinstance(ids, list)
                        or not 1 <= len(ids) <= _MAX_BULK_IDS
                        or any(not isinstance(item, str) or not item for item in ids)
                        or len(set(ids)) != len(ids)
                    ):
                        raise ToolError("DF602", field="materialization_ids")
                    for value in ids:
                        _canonical_identifier(value, "materialization_ids")
                    if profile not in {"text", "document", "subtitle"} or teacher != "none":
                        raise ToolError("DF609")
                    submitted = service.submit_source_profiles(
                        ids, profile=profile, teacher=teacher, runtime_options={}
                    )
                    progress = service.run_available(
                        submitted["job_id"], max_tasks=max_tasks
                    )
                    job_state = progress["job_state"]
                elif operation == "review_replacement":
                    _fields(
                        payload,
                        {"schema_version", "operation", "review_ids"},
                        {"max_tasks"},
                    )
                    ids = payload["review_ids"]
                    if (
                        not isinstance(ids, list)
                        or not 1 <= len(ids) <= _MAX_BULK_IDS
                        or any(not isinstance(item, str) or not item for item in ids)
                        or len(set(ids)) != len(ids)
                    ):
                        raise ToolError("DF602", field="review_ids")
                    for value in ids:
                        _canonical_identifier(value, "review_ids")
                    submitted = service.submit_review_replacements(ids)
                    progress = service.run_available(
                        submitted["job_id"], max_tasks=max_tasks
                    )
                    job_state = progress["job_state"]
                else:
                    raise ToolError("DF609")
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - scheduler errors are mapped to safe catalog codes
            code = getattr(exc, "diagnostic_code", None)
            if code in {"DF021", "DF022", "DF023", "DF024", "DF025", "DF026", "DF027"}:
                raise ToolError(code) from None
            raise ToolError("DF609") from None
        return {
            "job_id": submitted["job_id"],
            "reused": submitted["reused"],
            "task_count": len(submitted["task_ids"]),
            "task_ids": submitted["task_ids"],
            "state": job_state,
            "progress": progress["completed_this_process"],
            "max_tasks_per_call": max_tasks,
        }

    def _status(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        _fields(payload, {"schema_version", "target_type", "target_id"}, {"job_id"})
        kind = payload["target_type"]
        identifier = _canonical_identifier(payload["target_id"], "target_id")
        if kind == "job":
            from dataforge_workbench.multiworker.service import MultiworkerService

            try:
                with MultiworkerService(self.root, state_db=self.state_path, artifact_root=self.artifact_path) as service:
                    result = service.status(identifier)
            except StateError:
                raise ToolError("DF613") from None
            return {
                "target_type": kind,
                "job_id": result["job_id"],
                "state": result["state"],
                "state_version": result["state_version"],
                "expected_task_count": result["expected_task_count"],
                "counts": result["counts"],
                "metrics": result["metrics"],
            }
        if kind == "run":
            try:
                with SQLiteSourceStateRepository(self.state_path) as state:
                    run = state.get_run(identifier)
            except StateError:
                raise ToolError("DF613") from None
            return {
                "target_type": kind,
                "run_id": run.run_id,
                "pipeline_name": run.pipeline_name,
                "state": run.state.value,
                "created_at": run.created_at,
                "updated_at": run.updated_at,
            }
        if kind == "source_materialization":
            try:
                with SQLiteSourceStateRepository(self.state_path) as state:
                    row = state.get_source_materialization(identifier)
            except StateError:
                raise ToolError("DF613") from None
            return {
                "target_type": kind,
                "materialization_id": row.materialization_id,
                "source_asset_id": row.source_asset_id,
                "artifact_id": row.artifact_id,
                "content_hash": row.content_hash,
                "generation": row.generation,
                "connector_kind": row.connector_kind,
            }
        if kind == "review_item":
            try:
                with SQLiteSourceStateRepository(self.state_path) as state:
                    item = ReviewRepository(state).get_item(identifier)
            except ReviewNotFound:
                raise ToolError("DF613") from None
            return {
                "target_type": kind,
                "review_id": item.review_id,
                "candidate_id": item.candidate_id,
                "qa_result_id": item.qa_result_id,
                "qa_status": item.qa_status,
                "state": item.state,
                "version": item.version,
                "decision_id": item.decision_id,
            }
        if kind == "task":
            job_id = _canonical_identifier(payload.get("job_id"), "job_id")
            from dataforge_workbench.multiworker.service import MultiworkerService

            try:
                with MultiworkerService(self.root, state_db=self.state_path, artifact_root=self.artifact_path) as service:
                    summary = service.repository.get_task_status(job_id, identifier)
            except StateError:
                raise ToolError("DF613") from None
            return {"target_type": kind, **summary}
        raise ToolError("DF613", field="target_type")

    def _diagnose(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        _fields(payload, {"schema_version", "target_type", "target_id"}, {"limit", "cursor"})
        target_type = payload["target_type"]
        identifier = _canonical_identifier(payload["target_id"], "target_id")
        limit = page_limit(
            payload.get("limit"),
            default=_MAX_DIAGNOSTIC_PAGE_SIZE,
            maximum=_MAX_DIAGNOSTIC_PAGE_SIZE,
        )
        if target_type != "artifact":
            raise ToolError("DF613", field="target_type")
        report = DiagnosticEngine(self.state_path, self.artifact_path).inspect("artifact", identifier)
        return _finding_page(
            report, target_type=target_type, target_id=identifier, limit=limit,
            cursor=payload.get("cursor"),
        )

    def _list_review_items(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        _fields(payload, {"schema_version"}, {"state", "limit", "cursor"})
        state_filter = payload.get("state")
        allowed_states = {"OPEN", "CLAIMED", "DECIDED", "CANCELLED", "INVALID", "REPLACEMENT_MATERIALIZED", "REQA_LINKED"}
        if state_filter is not None and state_filter not in allowed_states:
            raise ToolError("DF610", field="state")
        limit = page_limit(payload.get("limit"), default=20, maximum=_MAX_REVIEW_PAGE_SIZE)
        binding = {
            "schema_version": "dataforge.tools.cursor.v1",
            "tool": "list_review_items",
            "state": state_filter,
        }
        after = None
        if payload.get("cursor") is not None:
            after = read_cursor(
                payload["cursor"], binding, max_bytes=_MAX_REVIEW_CURSOR_BYTES
            ).get("last_review_id")
            if not isinstance(after, str):
                raise ToolError("DF603")
        try:
            with SQLiteSourceStateRepository(self.state_path) as state:
                rows = ReviewRepository(state).list_items_page(
                    state=state_filter, after_review_id=after, limit=limit + 1
                )
        except ValueError:
            raise ToolError("DF610") from None
        page = rows[:limit]
        next_cursor = None
        if len(rows) > limit and page:
            next_cursor = make_cursor(
                {**binding, "last_review_id": page[-1].review_id},
                max_bytes=_MAX_REVIEW_CURSOR_BYTES,
            )
        return {
            "items": [
                {
                    "review_id": item.review_id,
                    "selection_id": item.selection_id,
                    "candidate_id": item.candidate_id,
                    "qa_result_id": item.qa_result_id,
                    "qa_status": item.qa_status,
                    "state": item.state,
                    "version": item.version,
                    "decision_id": item.decision_id,
                }
                for item in page
            ],
            "page": {"limit": limit, "next_cursor": next_cursor, "end": next_cursor is None},
        }

    def _verify_registered_dataset_manifest(self, manifest_ref: ArtifactRef) -> None:
        try:
            with SQLiteSourceStateRepository(self.state_path) as state:
                artifact = state.get_artifact(manifest_ref.artifact_id)
        except StateError:
            raise ToolError("DF606") from None
        if (
            artifact.content_hash != manifest_ref.content_hash
            or artifact.schema_id
            not in {
                "dataforge.dataset-manifest.json",
                "dataforge.m11-dataset-manifest.json",
            }
            or artifact.schema_version != "1"
            or artifact.size_bytes > MAX_MANIFEST_BYTES
        ):
            raise ToolError("DF606")
        try:
            if (
                not self.store.exists(manifest_ref)
                or self.store.stat(manifest_ref).size_bytes != artifact.size_bytes
                or self.store.hash(manifest_ref) != artifact.content_hash
            ):
                raise ToolError("DF606")
        except (OSError, ValueError):
            raise ToolError("DF606") from None

    def _load_verified_manifest(self, manifest_ref: ArtifactRef) -> tuple[dict[str, Any], dict[str, Any]]:
        self._verify_registered_dataset_manifest(manifest_ref)
        value = _manifest_payload(self.store, manifest_ref)
        if value.get("schema_id") == "dataforge.dataset-manifest.json":
            from dataforge_workbench.datasets.verify import verify_dataset_manifest

            verification = verify_dataset_manifest(self.store, value)
        elif value.get("schema_id") == "dataforge.m11-dataset-manifest.json":
            from dataforge_workbench.datasets.m11 import verify_m11_dataset_manifest

            verification = verify_m11_dataset_manifest(self.store, value)
        else:
            raise ToolError("DF608")
        if not verification.ok:
            raise ToolError(verification.findings[0] if verification.findings else "DF606")
        exports = value.get("exports")
        if not isinstance(exports, dict) or set(exports) != {"train", "validation", "test"}:
            raise ToolError("DF606")
        return value, exports

    def _export_dataset(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        _fields(payload, {"schema_version", "manifest_ref", "destination"})
        manifest_ref = _ref(payload["manifest_ref"])
        destination_value = payload["destination"]
        if (
            not isinstance(destination_value, str)
            or not destination_value
            or "\\" in destination_value
            or "\x00" in destination_value
        ):
            raise ToolError("DF601", field="destination")
        relative = PurePosixPath(destination_value)
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            raise ToolError("DF601", field="destination")
        try:
            self.export_root.mkdir(parents=True, exist_ok=True)
            if self.export_root.is_symlink() or not self.export_root.is_dir():
                raise ToolError("DF601")
            root = self.export_root.resolve(strict=True)
            parent = root
            for part in relative.parts[:-1]:
                parent = parent / part
                if os.path.lexists(parent):
                    if parent.is_symlink() or not parent.is_dir():
                        raise ToolError("DF601")
                else:
                    parent.mkdir()
            destination = parent / relative.parts[-1]
            destination.relative_to(root)
        except ToolError:
            raise
        except (OSError, ValueError):
            raise ToolError("DF601") from None
        lock_name = hashlib.sha256(destination_value.encode("utf-8")).hexdigest()
        lock = LocalFileLock(root / ".locks" / f"export-{lock_name}.lock", timeout=30.0)
        with lock:
            if os.path.lexists(destination):
                raise ToolError("DF612")
            manifest, exports = self._load_verified_manifest(manifest_ref)
            staging = root / f".dataforge-export-{uuid.uuid4().hex}.tmp"
            staging.mkdir()
            try:
                for name in ("train", "validation", "test"):
                    row = exports[name]
                    if not isinstance(row, dict) or set(row) != {"artifact_id", "content_hash", "record_count"}:
                        raise ToolError("DF606")
                    source_ref = _ref({"artifact_id": row["artifact_id"], "content_hash": row["content_hash"]})
                    target = staging / f"{name}.jsonl"
                    self._copy_verified(source_ref, target)
                self._copy_verified(manifest_ref, staging / "manifest.json")
                if os.path.lexists(destination):
                    raise ToolError("DF612")
                os.rename(staging, destination)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        return {
            "dataset_id": manifest["dataset_id"],
            "manifest_artifact_id": manifest_ref.artifact_id,
            "manifest_content_hash": manifest_ref.content_hash,
            "files": ["train.jsonl", "validation.jsonl", "test.jsonl", "manifest.json"],
            "result": "TECHNICAL EXPORT COMPLETED",
            "quality_ceiling": "SILVER",
            "overwrite": False,
        }

    def _copy_verified(self, ref: ArtifactRef, target: Path) -> None:
        if not self.store.exists(ref):
            raise ToolError("DF606")
        expected_size = self.store.stat(ref).size_bytes
        digest = hashlib.sha256()
        size = 0
        with self.store.open(ref) as source, target.open("xb") as sink:
            while True:
                chunk = source.read(_COPY_CHUNK)
                if not chunk:
                    break
                digest.update(chunk)
                size += len(chunk)
                sink.write(chunk)
            sink.flush()
            os.fsync(sink.fileno())
        if f"sha256:{digest.hexdigest()}" != ref.content_hash or size != expected_size:
            target.unlink(missing_ok=True)
            raise ToolError("DF606")

    def _require_plugin_registry(self) -> PluginRegistry:
        if self.plugin_registry is None:
            raise ToolError("DF611")
        return self.plugin_registry

    def _require_plugin_host(self) -> tuple[PluginRegistry, PluginHost]:
        if self.plugin_registry is None or self.plugin_host is None:
            raise ToolError("DF611")
        return self.plugin_registry, self.plugin_host

    @staticmethod
    def _validate_provider_id(value: Any, field: str) -> str:
        if not isinstance(value, str) or not value or len(value) > 256 or "\x00" in value:
            raise ToolError("DF600", field=field)
        _reject_secrets(value)
        return value

    @staticmethod
    def _finalize_provider_response(data: Mapping[str, Any]) -> dict[str, Any]:
        redacted = redact_json(dict(data))
        if not isinstance(redacted, dict):
            raise ToolError("DF600")
        try:
            encoded = canonical_json(redacted).encode("utf-8")
        except (TypeError, ValueError):
            raise ToolError("DF600") from None
        if len(encoded) > MAX_RESPONSE_BYTES:
            raise ToolError("DF602")
        return redacted

    def list_providers(self, *, limit: int | None = None) -> dict[str, Any]:
        """List discovered plugins from the configured registry with bounded, redacted output."""
        registry = self._require_plugin_registry()
        bounded_limit = page_limit(limit, default=DEFAULT_PAGE_SIZE, maximum=MAX_PAGE_SIZE)
        infos = registry.list()
        providers = [
            {
                "plugin_id": info.manifest.plugin_id,
                "name": info.manifest.name,
                "version": info.manifest.version,
                "state": info.state,
                "enabled": info.enabled,
                "health": info.health,
                "trust_class": info.trust_class,
                "runtime_type": info.manifest.runtime_type,
                "network_posture": info.manifest.network_posture,
                "capabilities": list(info.manifest.capabilities),
                "capability_health": info.capability_health,
            }
            for info in infos[:bounded_limit]
        ]
        return self._finalize_provider_response({"providers": providers, "total": len(infos)})

    def provider_health(self, plugin_id: str, *, timeout: float | None = None) -> dict[str, Any]:
        """Query multi-level provider health via the configured PluginHost."""
        _, host = self._require_plugin_host()
        validated_id = self._validate_provider_id(plugin_id, "plugin_id")
        try:
            result = host.health(validated_id, timeout=timeout)
        except PluginError as exc:
            raise ToolError(exc.code) from None
        return self._finalize_provider_response({"plugin_id": validated_id, **result})

    def start_provider_job(
        self,
        plugin_id: str,
        spec: Mapping[str, Any],
        secret_handles: list[dict[str, object]] | list[str] | tuple[str | dict[str, object], ...] | None = None,
        *,
        job_id: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Start an async provider job, rejecting raw secrets while forwarding opaque secret_handles."""
        registry, host = self._require_plugin_host()
        validated_id = self._validate_provider_id(plugin_id, "plugin_id")
        if not isinstance(spec, Mapping):
            raise ToolError("DF600", field="spec")
        spec_payload = dict(spec)
        _reject_secrets(spec_payload)
        try:
            spec_bytes = len(canonical_json(spec_payload).encode("utf-8"))
        except (TypeError, ValueError):
            raise ToolError("DF600", field="spec") from None
        if spec_bytes > MAX_REQUEST_BYTES:
            raise ToolError("DF602", field="spec")
        normalized_handles: list[dict[str, object]] | None = None
        if secret_handles is not None:
            _reject_secrets(secret_handles)
            try:
                normalized_handles = validate_secret_handles(secret_handles)
            except PluginError as exc:
                raise ToolError(exc.code, field="secret_handles") from None
        raw_job_id = job_id if job_id is not None else spec_payload.get("job_id")
        resolved_job_id = (
            f"job:{uuid.uuid4().hex}"
            if raw_job_id is None
            else self._validate_provider_id(raw_job_id, "job_id")
        )
        try:
            info = registry.info(validated_id)
        except PluginError as exc:
            raise ToolError(exc.code) from None
        if info.state == "BLOCKED_BY_TRUST" or not info.enabled:
            raise ToolError("DF903")
        capability = spec_payload.get("capability")
        if isinstance(capability, str) and not registry.is_capability_ready(validated_id, capability):
            raise ToolError("DF903")
        try:
            result = host.start_job(
                validated_id,
                resolved_job_id,
                spec=spec_payload,
                secret_handles=normalized_handles,
                timeout=timeout,
            )
        except PluginError as exc:
            raise ToolError(exc.code) from None
        return self._finalize_provider_response({"plugin_id": validated_id, **result})

    def provider_job_status(
        self,
        plugin_id: str,
        job_id: str,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Query async provider job status with secret-redacted, bounded output."""
        _, host = self._require_plugin_host()
        validated_id = self._validate_provider_id(plugin_id, "plugin_id")
        validated_job_id = self._validate_provider_id(job_id, "job_id")
        try:
            result = host.job_status(validated_id, validated_job_id, timeout=timeout)
        except PluginError as exc:
            raise ToolError(exc.code) from None
        return self._finalize_provider_response({"plugin_id": validated_id, **result})

    def cancel_provider_job(
        self,
        plugin_id: str,
        job_id: str,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Cancel an async provider job with secret-redacted, bounded output."""
        _, host = self._require_plugin_host()
        validated_id = self._validate_provider_id(plugin_id, "plugin_id")
        validated_job_id = self._validate_provider_id(job_id, "job_id")
        try:
            result = host.cancel_job(validated_id, validated_job_id, timeout=timeout)
        except PluginError as exc:
            raise ToolError(exc.code) from None
        return self._finalize_provider_response({"plugin_id": validated_id, **result})
