from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import logging
import math
import os
import queue
import re
import select
import stat
import subprocess
import sys
import threading
import tomllib
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args
from uuid import uuid4

from dataforge_workbench.desktop.commit_state import CommitLedger
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import (
    DesktopRequest,
    parse_stream_bake_options,
    parse_studio_beta,
    parse_studio_fallback_order,
    parse_studio_json,
)
from dataforge_workbench.desktop.scheduler import BoundedRequestScheduler

if TYPE_CHECKING:
    from dataforge_workbench.studio.training_config import ProTrainingConfig


def _resolve_package_version() -> str:
    try:
        installed = importlib.metadata.version("dataforge-workbench")
    except importlib.metadata.PackageNotFoundError:
        installed = "unknown"

    # Editable installs can retain metadata from before a source version bump.
    source = Path(__file__).resolve()
    if source.parent.parent.parent.name == "src":
        try:
            with (source.parents[3] / "pyproject.toml").open("rb") as stream:
                project = tomllib.load(stream)["project"]
            if project["name"] == "dataforge-workbench":
                return project["version"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            pass
    return installed


DATAFORGE_VERSION: str = _resolve_package_version()
_MAX_PATH_CHARS = 4096
_TEXT_SUFFIXES = frozenset({".txt", ".md"})
_SUBTITLE_SUFFIXES = frozenset({".srt", ".vtt", ".ass", ".ssa"})
_DOCUMENT_SUFFIXES = frozenset({".pdf", ".docx", ".pptx"})
_MEDIA_SUFFIXES = frozenset(
    {".wav", ".mp3", ".m4a", ".flac", ".mp4", ".mov", ".mkv", ".webm"}
)
_SUPPORTED_SUFFIXES = _TEXT_SUFFIXES | _SUBTITLE_SUFFIXES | _DOCUMENT_SUFFIXES | _MEDIA_SUFFIXES
_M8_TABLES = frozenset(
    {"worker_jobs", "worker_tasks", "worker_task_attempts", "worker_task_events"}
)
_LOGGER = logging.getLogger(__name__)


def _finetune_options(payload: dict[str, object]) -> dict[str, Any]:
    options: dict[str, Any] = {
        key: str(payload[key])
        for key in ("training_objective", "preference_source", "resume_from_checkpoint", "model_revision")
        if payload.get(key)
    }
    if trait := str(payload.get("pair_trait_filter") or "").strip():
        options["pair_trait_filter"] = trait
    if beta := payload.get("beta"):
        options["beta"] = parse_studio_beta(str(beta))
    if order := payload.get("colab_gpu_fallback_order"):
        options["colab_gpu_fallback_order"] = parse_studio_fallback_order(order)
    return options


def _training_object(value: object) -> dict[str, Any]:
    parsed = value if isinstance(value, dict) else parse_studio_json(value)
    if not isinstance(parsed, dict):
        raise ProtocolFault("DF618")
    return parsed


def _pro_training_config(value: object) -> ProTrainingConfig:
    from dataforge_workbench.studio.training_config import parse_pro_training_config

    return parse_pro_training_config(None if value is None else _training_object(value))


def _optional_pro_training_config(payload: dict[str, object]) -> ProTrainingConfig | None:
    raw = payload.get("pro_config")
    return _pro_training_config(raw) if raw is not None else None


def _pro_config_options(
    launch: Callable[..., Any], config: ProTrainingConfig | None,
) -> dict[str, ProTrainingConfig]:
    if config is None:
        return {}
    try:
        params = inspect.signature(launch).parameters
    except (TypeError, ValueError):
        raise ProtocolFault("DF619") from None
    if any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        or (
            param.name == "pro_config"
            and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for param in params.values()
    ):
        return {"pro_config": config}
    raise ProtocolFault("DF619")


def _validate_preset_hyperparameters(hyperparameters: dict[str, Any]) -> None:
    for key in (
        "epochs", "lora_r", "learning_rate", "max_seq_length", "batch_size",
        "lisa_layers", "beta", "min_pixels", "max_pixels", "max_duration_ms",
    ):
        if isinstance(hyperparameters.get(key), bool):
            raise ProtocolFault("DF618")


def _training_int(value: object) -> int:
    try:
        if isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
            parsed = int(value)
            if parsed > 0:
                return parsed
    except ValueError:
        pass
    raise ProtocolFault("DF618")


def _training_float(value: object) -> float:
    try:
        if isinstance(value, str) and (text := value.strip()).isascii() and "_" not in text:
            parsed = float(text)
            if math.isfinite(parsed) and parsed > 0:
                return parsed
    except (ValueError, OverflowError):
        pass
    raise ProtocolFault("DF618")


def _training_bool(value: object) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    raise ProtocolFault("DF618")


def _plugin_view(info) -> dict[str, object]:
    manifest = info.manifest
    return {
        "id": manifest.plugin_id,
        "name": manifest.name,
        "version": manifest.version,
        "source": manifest.source,
        "revision": info.revision,
        "repository_url": info.repository_url,
        "runtime_type": manifest.runtime_type,
        "trust_class": info.trust_class,
        "trusted_revision": info.trusted_revision,
        "state": info.state,
        "enabled": info.enabled,
        "health": info.health,
        "capabilities": list(manifest.capabilities),
        "permissions": list(manifest.permissions),
        "permission_semantics": (
            "DECLARED_NOT_OS_ENFORCED"
            if info.trust_class != "DATAFORGE_VERIFIED"
            else "DATAFORGE_HOST_MEDIATED"
        ),
        "execution_boundary": "OUT_OF_PROCESS_NOT_OS_SANDBOXED",
        "manifest_sha256": info.manifest_sha256,
        "tree_sha256": info.tree_sha256,
        "dependency_lock_sha256": info.dependency_lock_sha256,
        "installed_at": info.installed_at,
    }


def _url_capability(url_class: str) -> str:
    from dataforge_workbench.plugins.models import PluginError

    capability = {
        "DIRECT_FILE": "source.url.direct-file",
        "WEB_PAGE": "source.url.web",
    }.get(url_class)
    if capability is None:
        raise PluginError("url_unsupported")
    return capability


def _checked_url_inspection(host, manifest, canonical_url: str, url_class: str) -> dict[str, Any]:
    from dataforge_workbench.plugins.models import PluginError
    from dataforge_workbench.plugins.url import canonicalize_url

    result = host.invoke(
        manifest.plugin_id,
        "inspect_source",
        {"url": canonical_url, "url_class": url_class},
    )
    if (
        not isinstance(result, dict)
        or result.get("url_class") != url_class
        or result.get("selected_plugin") != manifest.plugin_id
        or not isinstance(result.get("final_url"), str)
        or canonicalize_url(result["final_url"]) != result["final_url"]
        or isinstance(result.get("status"), bool)
        or result.get("status") != 200
        or result.get("logical_suffix") not in {".txt", ".md"}
        or result.get("content_type") not in {
            "text/plain", "text/markdown", "text/x-markdown", "text/html", "application/octet-stream"
        }
        or not isinstance(result.get("content_length"), str)
    ):
        raise PluginError("protocol_invalid")
    raw_length = result["content_length"]
    if raw_length and (not raw_length.isascii() or not raw_length.isdecimal()):
        raise PluginError("operation_failed")
    return result


class DesktopAdapter:
    """Typed D3 facade over the accepted local ingestion and M8 services."""

    def __init__(self, *, start_workers: bool = True) -> None:
        self._start_workers_enabled = start_workers
        self._worker_lock = threading.Lock()
        self._workers: dict[tuple[str, str], threading.Thread] = {}
        self._worker_processes: dict[tuple[str, str], subprocess.Popen[bytes]] = {}
        self._plugin_registry = None
        self._plugin_host = None
        self._plugin_install_lock = threading.Lock()
        self._plugin_install_state_lock = threading.Lock()
        self._plugin_install_operations: dict[str, dict[str, object]] = {}
        self._last_plugin_invocation_failure: dict[str, str] | None = None
        self._bound_project_id: str | None = None
        self._bound_generation: int | None = None
        self.commit_ledger = CommitLedger()
        self.scheduler = BoundedRequestScheduler()

    def bind_project_session(self, project_id: str | None, generation: int | None = None) -> None:
        """Bind or clear the adapter's active project session scope (DF-123)."""
        self._bound_project_id = project_id.strip() if isinstance(project_id, str) and project_id.strip() else None
        self._bound_generation = generation

    def dispatch_for_project(
        self,
        request: DesktopRequest,
        *,
        expected_project_id: str | None,
        expected_generation: int | None = None,
        current_generation: int | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Dispatch a request with mandatory execution-time project target verification (DF-123).

        Fails closed with ``ProjectGateError`` (``project_required``, ``project_mismatch``,
        or ``stale_session``) before any write handler executes.
        """
        from dataforge_workbench.security.project_gate import (
            ProjectGateError,
            verify_project_target,
        )

        global_methods = {"health.ping", "profile.list", "shutdown"}
        read_only_workspace_methods = {"workspace.check"}
        if request.method not in global_methods:
            raw_workspace = request.payload.get("workspace")
            active_gen = self._bound_generation if self._bound_generation is not None else current_generation
            if request.method == "workspace.init":
                # workspace.init still refuses stale session tokens when provided.
                if expected_generation is not None and active_gen is not None and expected_generation != active_gen:
                    raise ProjectGateError(
                        "stale_session",
                        "Project session changed while workspace initialization was in flight.",
                        expected_project_id=expected_project_id,
                        expected_generation=expected_generation,
                        actual_generation=active_gen,
                    )
            else:
                require_expected = request.method not in read_only_workspace_methods
                verify_project_target(
                    self._path(raw_workspace) if isinstance(raw_workspace, str) and raw_workspace else None,
                    expected_project_id=expected_project_id,
                    require_expected=require_expected,
                    expected_generation=expected_generation,
                    actual_generation=active_gen,
                    require_persisted_identity=require_expected,
                )
        return self.dispatch_idempotent(request, idempotency_key=idempotency_key)

    def close(self, *, wait: bool = True, timeout_s: float | None = None) -> None:
        if not wait:
            self.scheduler.shutdown(wait=False)
            return
        from time import monotonic

        deadline = monotonic() + timeout_s if timeout_s is not None else None

        def remaining() -> float | None:
            return max(0.0, deadline - monotonic()) if deadline is not None else None

        try:
            with self._worker_lock:
                processes = tuple(self._worker_processes.values())
                workers = tuple(self._workers.values())
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                if process.poll() is None:
                    try:
                        timeout = remaining()
                        process.wait(timeout=3 if timeout is None else min(3, timeout))
                    except subprocess.TimeoutExpired:
                        process.kill()
                        try:
                            process.wait(timeout=remaining())
                        except subprocess.TimeoutExpired:
                            pass
            for worker in workers:
                if worker is not threading.current_thread():
                    worker.join(remaining())
            from dataforge_workbench.studio.service import wait_for_active_runs

            wait_for_active_runs(timeout_s=remaining())
        finally:
            self.scheduler.shutdown(wait=True)

    def dispatch(self, request: DesktopRequest) -> dict[str, Any]:
        return self.dispatch_idempotent(request)

    def dispatch_idempotent(
        self,
        request: DesktopRequest,
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Execute a request with ARCH-04 commit-state tracking and idempotent replay."""
        workspace = request.payload.get("workspace")
        if workspace and request.method not in {"workspace.init", "workspace.check"} and self._bound_project_id:
            from dataforge_workbench.security.project_gate import verify_project_target

            verify_project_target(self._path(workspace), expected_project_id=self._bound_project_id)
        if idempotency_key and workspace:
            # A retry key can recur across workspaces or project IDs. Never replay another project's result.
            scope_key = f"{self._bound_project_id or ''}:{os.path.normpath(str(workspace))}"
            scope = hashlib.sha256(scope_key.encode()).hexdigest()
            idempotency_key = f"{scope}:{idempotency_key}"
        replayed, record = self.commit_ledger.begin(
            request.request_id,
            request.method,
            idempotency_key,
        )
        if replayed and record.result is not None:
            from copy import deepcopy

            return deepcopy(record.result)
        completed = False
        recorded_error = "INTERNAL_ERROR"
        try:
            result = self._dispatch_untracked(request)
            self.commit_ledger.mark_committed(
                request.request_id,
                request.method,
                idempotency_key,
                result,
            )
            completed = True
            return result
        except ProtocolFault as fault:
            recorded_error = fault.code
            raise
        finally:
            if not completed:
                self.commit_ledger.mark_failed(
                    request.request_id,
                    request.method,
                    idempotency_key,
                    recorded_error,
                )

    def submit_scheduled(
        self,
        request: DesktopRequest,
        *,
        idempotency_key: str | None = None,
    ) -> Future[dict[str, Any]]:
        """Schedule a request on its control/read/per-workspace write lane."""
        ws_val = request.payload.get("workspace")
        workspace_key = (
            os.path.normcase(os.path.normpath(ws_val)) if isinstance(ws_val, str) and ws_val else "__global__"
        )
        return self.scheduler.submit(
            request.method,
            lambda: self.dispatch_idempotent(request, idempotency_key=idempotency_key),
            workspace_key=workspace_key,
        )

    def _dispatch_untracked(self, request: DesktopRequest) -> dict[str, Any]:
        if request.method == "health.ping":
            return {"state": "healthy", "dataforge_version": DATAFORGE_VERSION, "vram_objective": True}
        if request.method == "workspace.check":
            value = request.payload["workspace"]
            if value is None:
                return {"state": "not_selected"}
            return self._workspace_check(self._path(value))
        if request.method == "workspace.init":
            return self._workspace_init(self._path(request.payload["workspace"]))
        if request.method == "source.ingest_file":
            return self._ingest_file(
                self._path(request.payload["workspace"]),
                self._path(request.payload["source"]),
            )
        if request.method == "source.url.inspect":
            return self._inspect_url(
                self._path(request.payload["workspace"]), request.payload["url"]
            )
        if request.method == "source.url.ingest":
            return self._ingest_url(
                self._path(request.payload["workspace"]), request.payload["url"]
            )
        if request.method == "profile.list":
            return {"profiles": self._profile_capabilities(request.payload["suffix"])}
        if request.method == "capability.path.set":
            from dataforge_workbench.desktop.capabilities import CapabilityRegistry
            from dataforge_workbench.desktop.errors import ProtocolFault

            try:
                CapabilityRegistry().set_path(str(request.payload["key"]), str(request.payload["path"]))
            except (OSError, ValueError):
                raise ProtocolFault("DF910") from None
            return {"capabilities": CapabilityRegistry().snapshot()}
        if request.method.startswith("plugin."):
            return self._plugin_request(request.method, request.payload)
        if request.method.startswith(("studio.", "secrets.")):
            return self._studio_request(request.method, request.payload)
        if request.method.startswith(("labs.", "pro.", "benchmark.")):
            from dataforge_workbench.desktop.labs_pro_handlers import dispatch_labs_pro_benchmark

            return dispatch_labs_pro_benchmark(
                request.method,
                request.payload,
                resolve_workspace=self._path,
                require_workspace=self._require_workspace,
            )
        if request.method == "job.submit":
            return self._submit_job(
                self._path(request.payload["workspace"]),
                request.payload["materialization_id"],
                request.payload["profile"],
            )
        if request.method == "job.list_recent":
            return {"jobs": self._recent_jobs(self._path(request.payload["workspace"]))}
        if request.method == "job.status":
            return self._job_status(
                self._path(request.payload["workspace"]), request.payload["job_id"]
            )
        if request.method == "job.cancel":
            return self._cancel_job(
                self._path(request.payload["workspace"]), request.payload["job_id"]
            )
        if request.method == "job.resume":
            return self._resume_job(
                self._path(request.payload["workspace"]), request.payload["job_id"]
            )
        if request.method == "job.retry":
            return self._retry_job(
                self._path(request.payload["workspace"]), request.payload["job_id"]
            )
        if request.method.startswith("dataset.") or request.method.startswith("review."):
            workspace = self._path(request.payload["workspace"])
            self._require_workspace(workspace)
            from dataforge_workbench.desktop.data_pages import (
                DatasetReviewService,
                DesktopDataError,
            )
            from dataforge_workbench.desktop.errors import ProtocolFault

            state_path, artifact_path = self._workspace_paths(workspace)
            service = DatasetReviewService(
                state_path,
                artifact_path,
                start_worker=lambda job_id: self._start_worker(workspace, job_id),
            )
            try:
                if request.method == "dataset.list":
                    return service.dataset_list(limit=request.payload["limit"], cursor=request.payload["cursor"])
                if request.method == "dataset.search_names":
                    return service.dataset_search_names(
                        query=request.payload["query"],
                        limit=request.payload["limit"],
                        cursor=request.payload["cursor"],
                    )
                if request.method == "dataset.get":
                    return service.dataset_get(manifest_artifact_id=request.payload["manifest_artifact_id"])
                if request.method == "dataset.rename":
                    return service.dataset_rename(
                        manifest_artifact_id=request.payload["manifest_artifact_id"],
                        display_name=request.payload["display_name"],
                    )
                if request.method == "dataset.page":
                    return service.dataset_page(
                        manifest_artifact_id=request.payload["manifest_artifact_id"],
                        split=request.payload["split"],
                        limit=request.payload["limit"],
                        cursor=request.payload["cursor"],
                    )
                if request.method == "review.list":
                    return service.review_list(
                        state_filter=request.payload["state"],
                        limit=request.payload["limit"],
                        cursor=request.payload["cursor"],
                    )
                if request.method == "review.get":
                    return service.review_get(review_id=request.payload["review_id"])
                if request.method == "review.accept":
                    return service.review_action(
                        review_id=request.payload["review_id"],
                        expected_version=request.payload["expected_version"],
                        action="ACCEPT",
                    )
                if request.method == "review.reject":
                    return service.review_action(
                        review_id=request.payload["review_id"],
                        expected_version=request.payload["expected_version"],
                        action="REJECT",
                        reason_code=request.payload["reason_code"],
                    )
                if request.method == "review.edit":
                    return service.review_action(
                        review_id=request.payload["review_id"],
                        expected_version=request.payload["expected_version"],
                        action="EDIT",
                        input_value=request.payload["input"],
                    )
            except DesktopDataError as exc:
                raise ProtocolFault(exc.code) from None
            raise ProtocolFault("DF619")
        if request.method.startswith(("search.", "export.", "diagnostics.")):
            from dataforge_workbench.desktop.errors import ProtocolFault
            from dataforge_workbench.desktop.operations import DesktopOperationsService

            workspace = self._path(request.payload["workspace"])
            self._require_workspace(workspace)
            service = DesktopOperationsService(workspace)
            if request.method == "search.query":
                return service.search(
                    artifact_id=request.payload["manifest_artifact_id"],
                    content_hash=request.payload["manifest_content_hash"],
                    query=request.payload["query"],
                    limit=request.payload["limit"],
                    cursor=request.payload["cursor"],
                )
            if request.method == "export.prepare":
                return service.prepare_export(
                    artifact_id=request.payload["manifest_artifact_id"],
                    content_hash=request.payload["manifest_content_hash"],
                )
            if request.method == "export.run":
                return service.run_export(
                    artifact_id=request.payload["manifest_artifact_id"],
                    content_hash=request.payload["manifest_content_hash"],
                    destination_root=self._path(request.payload["destination_root"]),
                )
            if request.method == "diagnostics.status":
                return service.diagnostic_status()
            if request.method == "diagnostics.doctor":
                return service.diagnostic_doctor()
            if request.method == "diagnostics.verify":
                return service.diagnostic_verify(
                    kind=request.payload["kind"], identifier=request.payload["identifier"]
                )
            if request.method == "diagnostics.fix_safe":
                return service.diagnostic_fix_safe(
                    confirmation=request.payload["confirmation"],
                    expected_count=request.payload["expected_count"],
                )
            raise ProtocolFault("DF619")
        if request.method == "shutdown":
            return {"state": "stopping"}

        from dataforge_workbench.desktop.errors import ProtocolFault

        raise ProtocolFault("DF619")

    @staticmethod
    def _path(value: object) -> Path:
        from dataforge_workbench.desktop.errors import ProtocolFault

        if (
            not isinstance(value, str)
            or not value
            or len(value) > _MAX_PATH_CHARS
            or "\x00" in value
        ):
            raise ProtocolFault("DF618")
        path = Path(value)
        if not path.is_absolute() or ".." in path.parts:
            raise ProtocolFault("DF618")
        return path

    @staticmethod
    def _workspace_paths(workspace: Path) -> tuple[Path, Path]:
        return workspace / "state" / "dataforge.sqlite", workspace / "artifacts"

    def _workspace_check(self, workspace: Path) -> dict[str, Any]:
        from dataforge_workbench.diagnostics.artifacts import ArtifactVerifier
        from dataforge_workbench.diagnostics.engine import DiagnosticEngine
        from dataforge_workbench.diagnostics.state import SQLiteStateInspector
        from dataforge_workbench.state.project_identity import (
            PROJECT_METADATA_DIR_NAME,
            PROJECT_METADATA_FILE_NAME,
            ProjectIdentityError,
            inspect_project_identity,
        )

        try:
            metadata = workspace.lstat()
        except FileNotFoundError:
            return {"state": "missing"}
        except OSError:
            return {"state": "invalid"}
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
            return {"state": "invalid"}
        state_path, artifact_path = self._workspace_paths(workspace)
        meta_dir = workspace / PROJECT_METADATA_DIR_NAME
        meta_file = meta_dir / PROJECT_METADATA_FILE_NAME
        try:
            root = workspace.resolve(strict=True)
            for path in (state_path.parent, state_path, artifact_path, meta_dir, meta_file):
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    return {"state": "invalid"}
        except (OSError, RuntimeError):
            return {"state": "invalid"}
        state_exists = state_path.is_file()
        artifact_exists = artifact_path.exists()
        if not state_exists and not artifact_exists:
            try:
                next(workspace.iterdir())
            except StopIteration:
                return {"state": "missing"}
            except OSError:
                return {"state": "invalid"}
            return {"state": "invalid"}
        if not state_exists or not artifact_exists or artifact_path.is_symlink():
            return {"state": "invalid"}
        try:
            with SQLiteStateInspector(state_path) as inspector:
                engine = DiagnosticEngine(state_path, artifact_path)
                if engine._migration_findings(inspector):
                    return {"state": "invalid"}
                tables = inspector.table_names()
                if not _M8_TABLES.issubset(tables):
                    return {"state": "version_mismatch"}
            verifier = ArtifactVerifier(artifact_path)
            if not verifier.physical_available():
                return {"state": "invalid"}
            identity = inspect_project_identity(workspace, require_absolute=True)
        except ProjectIdentityError:
            return {"state": "invalid"}
        except Exception:  # noqa: BLE001 - never expose file or SQLite details in UI.
            return {"state": "invalid"}
        response: dict[str, Any] = {"state": "valid"}
        if identity is not None:
            response.update(identity.to_wire_dict())
        return response

    def _workspace_init(self, workspace: Path) -> dict[str, Any]:
        from dataforge_workbench.desktop.errors import ProtocolFault
        from dataforge_workbench.state.project_identity import (
            ProjectIdentityError,
            create_project,
            ensure_project_identity,
        )

        current = self._workspace_check(workspace)
        if current["state"] == "valid":
            try:
                identity = ensure_project_identity(
                    workspace,
                    origin="opened_legacy",
                    require_absolute=True,
                )
            except ProjectIdentityError as exc:
                raise ProtocolFault(exc.diagnostic_code) from None
            except Exception:  # noqa: BLE001 - keep raw filesystem details inside the sidecar.
                raise ProtocolFault("DF002") from None
            return {"state": "valid", "created": False, **identity.to_wire_dict()}
        if current["state"] != "missing":
            raise ProtocolFault("DF003")
        try:
            mode = workspace.lstat().st_mode
            if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                raise ProtocolFault("DF003")
            if next(workspace.iterdir(), None) is not None:
                raise ProtocolFault("DF003")
            from dataforge_workbench.cli.single_node import init_workspace

            state_path, artifact_path = self._workspace_paths(workspace)
            identity = create_project(
                workspace,
                initializer=lambda ws: init_workspace(
                    ws,
                    state_db=state_path,
                    artifact_root=artifact_path,
                    persist_identity=False,
                ),
                require_absolute=True,
            )
        except ProtocolFault:
            raise
        except ProjectIdentityError as exc:
            raise ProtocolFault(exc.diagnostic_code) from None
        except Exception:  # noqa: BLE001 - keep raw filesystem details inside the sidecar.
            raise ProtocolFault("DF002") from None
        if self._workspace_check(workspace)["state"] != "valid":
            raise ProtocolFault("DF003")
        return {"state": "valid", "created": True, **identity.to_wire_dict()}

    def _require_workspace(self, workspace: Path) -> None:
        from dataforge_workbench.desktop.errors import ProtocolFault

        if self._workspace_check(workspace)["state"] != "valid":
            raise ProtocolFault("DF003")

    @staticmethod
    def _validate_source_file(source: Path) -> str:
        from dataforge_workbench.desktop.errors import ProtocolFault

        try:
            mode = source.lstat().st_mode
        except OSError:
            raise ProtocolFault("DF102") from None
        if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
            raise ProtocolFault("DF103")
        suffix = source.suffix.lower()
        if suffix not in _SUPPORTED_SUFFIXES:
            raise ProtocolFault("DF103")
        return suffix

    def _ingest_file(self, workspace: Path, source: Path) -> dict[str, Any]:
        from dataforge_workbench.artifacts.local import LocalArtifactStore
        from dataforge_workbench.connectors import ConnectionConfig
        from dataforge_workbench.connectors.errors import ConnectorError
        from dataforge_workbench.desktop.errors import ProtocolFault
        from dataforge_workbench.sources import SourceIngestionService
        from dataforge_workbench.state import SQLiteSourceStateRepository

        self._require_workspace(workspace)
        suffix = self._validate_source_file(source)
        state_path, artifact_path = self._workspace_paths(workspace)
        try:
            store = LocalArtifactStore(artifact_path, create=False)
            with SQLiteSourceStateRepository(state_path) as state:
                results = SourceIngestionService(state=state, store=store).ingest(
                    ConnectionConfig(
                        kind="local", endpoint=str(source), options={"recursive": False}
                    )
                )
        except ConnectorError as exc:
            code = exc.diagnostic_code if exc.diagnostic_code in {
                "DF102", "DF103", "DF105", "DF106", "DF107", "DF108", "DF109", "DF110", "DF111", "DF199"
            } else "DF199"
            raise ProtocolFault(code) from None
        except Exception:  # noqa: BLE001 - keep paths and traceback out of IPC responses.
            raise ProtocolFault("DF109") from None
        if len(results) != 1:
            raise ProtocolFault("DF103")
        result = results[0]
        return {
            "source_asset_id": result.materialized.asset.id,
            "materialization_id": result.materialization_id,
            "artifact_id": result.materialized.artifact.artifact_id,
            "content_hash": result.materialized.artifact.content_hash,
            "logical_suffix": suffix,
            "reused": result.reused,
        }

    def _inspect_url(self, workspace: Path, url: str) -> dict[str, Any]:
        from dataforge_workbench.artifacts.local import LocalArtifactStore
        from dataforge_workbench.connectors.errors import ConnectorError
        from dataforge_workbench.desktop.errors import ProtocolFault
        from dataforge_workbench.plugins.models import PluginError
        from dataforge_workbench.plugins.url import classify_url
        from dataforge_workbench.sources import SourceIngestionService
        from dataforge_workbench.state import SQLiteSourceStateRepository

        self._require_workspace(workspace)
        try:
            url_class, canonical_url = classify_url(url)
            capability = _url_capability(url_class)
            registry, host = self._url_plugins()
            manifest = registry.resolve(capability)
            if "source.url.inspect" not in manifest.capabilities:
                raise PluginError("permission_denied")
            state_path, artifact_path = self._workspace_paths(workspace)
            with SQLiteSourceStateRepository(state_path) as state:
                inspected = SourceIngestionService(
                    state=state,
                    store=LocalArtifactStore(artifact_path, create=False),
                ).inspect_plugin_source(
                    source_locator=canonical_url,
                    plugin_id=manifest.plugin_id,
                    inspect=lambda locked_url: _checked_url_inspection(
                        host, manifest, locked_url, url_class
                    ),
                )
            content_length = int(inspected["content_length"]) if inspected["content_length"] else None
            return {
                "canonical_url": canonical_url,
                "final_url": inspected["final_url"],
                "url_class": url_class,
                "plugin_id": manifest.plugin_id,
                "plugin_version": manifest.version,
                "permissions": list(manifest.permissions),
                "logical_suffix": inspected["logical_suffix"],
                "content_type": inspected["content_type"],
                "content_length": content_length,
            }
        except ConnectorError as exc:
            code = exc.diagnostic_code if exc.diagnostic_code in {
                "DF103", "DF106", "DF107", "DF108", "DF109", "DF110", "DF111", "DF199"
            } else "DF199"
            raise ProtocolFault(code) from None
        except PluginError as exc:
            raise ProtocolFault(exc.code) from None
        except ProtocolFault:
            raise
        except Exception:  # noqa: BLE001 - never expose URL, path, or provider details over IPC.
            raise ProtocolFault("DF910") from None

    def _ingest_url(self, workspace: Path, url: str) -> dict[str, Any]:
        from urllib.parse import urlsplit

        from dataforge_workbench.artifacts.local import LocalArtifactStore
        from dataforge_workbench.connectors.errors import ConnectorError
        from dataforge_workbench.desktop.errors import ProtocolFault
        from dataforge_workbench.plugins.models import PluginError
        from dataforge_workbench.plugins.registry import application_support_dir
        from dataforge_workbench.plugins.url import classify_url
        from dataforge_workbench.sources import SourceIngestionService
        from dataforge_workbench.state import SQLiteSourceStateRepository

        self._require_workspace(workspace)
        try:
            url_class, canonical_url = classify_url(url)
            capability = _url_capability(url_class)
            registry, host = self._url_plugins()
            manifest = registry.resolve(capability)
            if (
                "source.url.inspect" not in manifest.capabilities
                or "extract.text" not in manifest.capabilities
                or not {"network", "plugin_storage"} <= set(manifest.permissions)
            ):
                raise PluginError("permission_denied")
            source_suffix = Path(urlsplit(canonical_url).path).suffix.lower()
            suffix = ".txt" if url_class == "DIRECT_FILE" and source_suffix == ".txt" else ".md"

            def probe() -> dict[str, Any]:
                result = _checked_url_inspection(host, manifest, canonical_url, url_class)
                if result["logical_suffix"] != suffix:
                    raise PluginError("protocol_invalid")
                return result

            def acquire(destination: Path) -> dict[str, object]:
                result = host.invoke(
                    manifest.plugin_id,
                    "acquire",
                    {
                        "url": canonical_url,
                        "url_class": url_class,
                        "staging_path": str(destination),
                    },
                    timeout=900,
                )
                if result.get("url_class") != url_class or result.get("logical_suffix") != suffix:
                    raise PluginError("operation_failed")
                return result

            def extract(
                source: Path, destination: Path, acquired: dict[str, object]
            ) -> dict[str, object]:
                result = host.invoke(
                    manifest.plugin_id,
                    "extract",
                    {
                        "url": canonical_url,
                        "source_path": str(source),
                        "output_path": str(destination),
                        "content_type": acquired.get("content_type"),
                    },
                )
                expected_suffix = (
                    ".md"
                    if url_class == "WEB_PAGE" or acquired.get("content_type") == "text/html"
                    else str(suffix)
                )
                if result.get("logical_suffix") != expected_suffix:
                    raise PluginError("operation_failed")
                return result

            state_path, artifact_path = self._workspace_paths(workspace)
            store = LocalArtifactStore(artifact_path, create=False)
            with SQLiteSourceStateRepository(state_path) as state:
                result = SourceIngestionService(state=state, store=store).ingest_plugin_source(
                    source_locator=canonical_url,
                    plugin_id=manifest.plugin_id,
                    plugin_version=manifest.version,
                    plugin_source=manifest.source,
                    plugin_revision=registry.info(manifest.plugin_id).revision,
                    logical_suffix=suffix,
                    staging_root=application_support_dir() / "plugins" / "staging",
                    probe=probe,
                    acquire=acquire,
                    extract=extract,
                )
            return {
                "source_asset_id": result.materialized.asset.id,
                "materialization_id": result.materialization_id,
                "artifact_id": result.materialized.artifact.artifact_id,
                "content_hash": result.materialized.artifact.content_hash,
                "logical_suffix": result.materialized.asset.metadata["logical_suffix"],
                "reused": result.reused,
            }
        except ProtocolFault:
            raise
        except ConnectorError as exc:
            code = exc.diagnostic_code if exc.diagnostic_code in {
                "DF103", "DF106", "DF107", "DF108", "DF109", "DF110", "DF111", "DF199"
            } else "DF199"
            raise ProtocolFault(code) from None
        except PluginError as exc:
            raise ProtocolFault(exc.code) from None
        except Exception:  # noqa: BLE001 - preserve the sidecar and redact provider details.
            raise ProtocolFault("DF910") from None

    def _url_plugins(self):
        if self._plugin_registry is None:
            from dataforge_workbench.plugins.host import PluginHost
            from dataforge_workbench.plugins.registry import PluginRegistry

            self._plugin_registry = PluginRegistry(dataforge_version=DATAFORGE_VERSION)
            self._plugin_host = PluginHost(self._plugin_registry)
        return self._plugin_registry, self._plugin_host

    @staticmethod
    def _parse_optional_prompts(raw: object) -> list[str] | None:
        raw_prompts = str(raw or "").strip()
        if not raw_prompts:
            return None
        try:
            loaded_prompts = json.loads(raw_prompts)
        except (json.JSONDecodeError, TypeError, ValueError):
            raise ProtocolFault("DF618") from None
        if not isinstance(loaded_prompts, list) or not all(
            isinstance(p, str) for p in loaded_prompts
        ):
            raise ProtocolFault("DF618")
        return loaded_prompts

    @staticmethod
    def _parse_ascii_limit(raw: object, *, strip: bool = False) -> int:
        raw_limit = str(raw).strip() if strip else str(raw)
        if len(raw_limit) > 3 or not (raw_limit.isascii() and raw_limit.isdigit()):
            raise ProtocolFault("DF618")
        try:
            return int(raw_limit)
        except ValueError:
            raise ProtocolFault("DF618") from None

    def _studio_preflight_request(self, method: str, payload: dict[str, object]) -> dict[str, Any] | None:
        if method == "studio.estimate_vram":
            from dataforge_workbench.studio.preflight import estimate_training_vram
            from dataforge_workbench.studio.training_config import (
                TARGET_FAMILIES,
                GradientCheckpointing,
                QuantizationMode,
            )

            for key, choices in (
                ("target_family", TARGET_FAMILIES),
                ("quantization_mode", get_args(QuantizationMode)),
                ("gradient_checkpointing", get_args(GradientCheckpointing)),
            ):
                if key in payload and (
                    not isinstance(value := payload[key], str) or value not in choices
                ):
                    raise ProtocolFault("DF618")
            settings = {
                key: _training_int(payload[key])
                for key in ("batch_size", "max_seq_length", "lora_r", "max_pixels")
                if key in payload
            }
            vram = {
                key: _training_float(payload[key])
                for key in ("available_vram_gb", "known_model_params_b")
                if key in payload
            }
            return estimate_training_vram(
                base_model=str(payload["base_model"]),
                objective=str(payload.get("objective", "sft")),
                target_family=str(payload.get("target_family", "text_causal")),
                quantization_mode=str(payload["quantization_mode"]) if "quantization_mode" in payload else None,
                gradient_checkpointing=(
                    str(payload["gradient_checkpointing"]) if "gradient_checkpointing" in payload else None
                ),
                pro_config=_optional_pro_training_config(payload),
                **settings,
                **vram,
            )
        if method == "studio.export_training_preset":
            from dataforge_workbench.studio.recipe_io import (
                dumps_training_preset,
                export_training_preset,
            )

            config = _pro_training_config(payload.get("pro_config"))
            metadata: dict[str, Any] = {
                key: payload[key] for key in ("name", "target_family", "notes") if key in payload
            }
            if "hyperparameters" in payload:
                hyperparameters = _training_object(payload["hyperparameters"])
                _validate_preset_hyperparameters(hyperparameters)
                metadata["hyperparameters"] = hyperparameters
            return {
                "preset": export_training_preset(config, **metadata),
                "preset_json": dumps_training_preset(config, **metadata),
            }
        if method == "studio.import_training_preset":
            from dataforge_workbench.studio.recipe_io import (
                parse_training_preset_json,
            )

            raw_preset = payload["preset_json"]
            if isinstance(raw_preset, dict):
                try:
                    raw_preset = json.dumps(
                        raw_preset, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                    )
                except (TypeError, ValueError, RecursionError):
                    raise ProtocolFault("DF618") from None
            if not isinstance(raw_preset, str):
                raise ProtocolFault("DF618")
            preset = parse_training_preset_json(raw_preset)
            _validate_preset_hyperparameters(preset["hyperparameters"])
            return {**preset, "pro_config": preset["pro_config"].to_canonical_dict()}

        if method == "studio.whisper.finetune.launch":
            from dataforge_workbench.security.supply_chain import (
                validate_hf_revision,
            )
            from dataforge_workbench.studio.bundles import (
                DEFAULT_WHISPER_MAX_DURATION_MS,
            )
            from dataforge_workbench.studio.models import require_text

            output_name = str(payload.get("output_name") or "").strip()
            if len(output_name) > 128 or output_name in {".", ".."} or "/" in output_name or "\\" in output_name:
                raise ProtocolFault("DF618")
            task = str(payload.get("task", "transcribe")).strip()
            if task not in {"transcribe", "translate"}:
                raise ProtocolFault("DF618")
            revision = str(payload.get("model_revision") or "").strip()
            model_revision = validate_hf_revision(revision, required=False) or ""
            kwargs: dict[str, Any] = {
                "bundle_id": require_text(payload["bundle_id"], "bundle_id", max_chars=256),
                "base_model": require_text(payload["base_model"], "base_model"),
                "output_name": output_name or None,
                "epochs": _training_int(payload.get("epochs", "1")),
                "lora_r": _training_int(payload.get("lora_r", "16")),
                "lora_alpha": _training_int(payload["lora_alpha"]) if "lora_alpha" in payload else None,
                "learning_rate": _training_float(payload.get("learning_rate", "0.0002")),
                "batch_size": _training_int(payload.get("batch_size", "1")),
                "language": str(payload.get("language") or "").strip() or None,
                "task": task,
                "max_duration_ms": _training_int(payload.get("max_duration_ms", str(DEFAULT_WHISPER_MAX_DURATION_MS))),
                "load_in_4bit": _training_bool(payload.get("load_in_4bit", "false")),
                "model_revision": model_revision,
                "execution_mode": str(payload.get("execution_mode") or "").strip() or None,
                "runtime_spec": str(payload.get("runtime_spec") or "").strip() or None,
                "async_mode": _training_bool(payload.get("async_mode", "true")),
            }
            config = _optional_pro_training_config(payload)
            from dataforge_workbench.studio import StudioService

            workspace = self._path(payload["workspace"])
            self._require_workspace(workspace)
            service = StudioService(workspace)
            launch = getattr(service, "whisper_finetune_launch", None)
            if not callable(launch):
                raise ProtocolFault("DF619")
            return launch(**kwargs, **_pro_config_options(launch, config))
        return None

    def _studio_weights_request(self, service: Any, method: str, payload: dict[str, object]) -> dict[str, Any] | None:
        if method == "studio.weights.inspect":
            return service.weights_inspect(
                run_id=(str(payload.get("run_id") or "") or None),
                artifact_path=(str(payload.get("path") or "") or None),
            )
        if method == "studio.weights.edit":
            raw_layer_scales = str(payload.get("layer_scales") or "").strip()
            raw_zero_mods = str(payload.get("zero_modules") or "").strip()
            try:
                layer_scales = json.loads(raw_layer_scales) if raw_layer_scales else {}
                zero_modules = json.loads(raw_zero_mods) if raw_zero_mods else []
                global_scale = float(str(payload["global_scale"]))
            except (json.JSONDecodeError, TypeError, ValueError):
                raise ProtocolFault("DF618") from None
            if not isinstance(layer_scales, dict) or not isinstance(zero_modules, list):
                raise ProtocolFault("DF618")
            try:
                parsed_layer_scales = {str(k): float(v) for k, v in layer_scales.items()}
            except (TypeError, ValueError):
                raise ProtocolFault("DF618") from None
            return service.weights_edit(
                run_id=(str(payload.get("run_id") or "") or None),
                artifact_path=(str(payload.get("path") or "") or None),
                output_name=str(payload["output_name"]),
                global_scale=global_scale,
                layer_scales=parsed_layer_scales,
                zero_modules=[str(m) for m in zero_modules],
            )
        if method == "studio.weights.stream_bake":
            raw_alpha = str(payload.get("alpha") or "").strip()
            raw_scale = str(payload.get("layer_scale") or "").strip()
            raw_layers = str(payload.get("layer_indices") or "").strip()
            raw_subs = str(payload.get("target_submodules") or "").strip()
            try:
                alpha_val = float(raw_alpha) if raw_alpha else 1.0
                scale_val = float(raw_scale) if raw_scale else 1.0
            except (TypeError, ValueError):
                raise ProtocolFault("DF618") from None
            if not math.isfinite(alpha_val) or not math.isfinite(scale_val):
                raise ProtocolFault("DF618")
            parsed_layers: list[int] | None = None
            if raw_layers:
                try:
                    loaded_layers = json.loads(raw_layers)
                except (json.JSONDecodeError, TypeError, ValueError):
                    raise ProtocolFault("DF618") from None
                if not isinstance(loaded_layers, list) or not all(
                    isinstance(x, int) and not isinstance(x, bool) and x >= 0
                    for x in loaded_layers
                ):
                    raise ProtocolFault("DF618")
                parsed_layers = loaded_layers
            parsed_subs: tuple[str, ...] = ("o_proj", "down_proj")
            if raw_subs:
                try:
                    loaded_subs = json.loads(raw_subs)
                except (json.JSONDecodeError, TypeError, ValueError):
                    raise ProtocolFault("DF618") from None
                if not isinstance(loaded_subs, list) or not loaded_subs or not all(
                    isinstance(s, str) and bool(s.strip()) for s in loaded_subs
                ):
                    raise ProtocolFault("DF618")
                parsed_subs = tuple(s.strip() for s in loaded_subs)
            preserve_norm, heads, directions = parse_stream_bake_options(payload)
            return service.weights_stream_bake(
                source_path=str(payload["source_path"]),
                mode=str(payload["mode"]),
                output_name=str(payload.get("output_name") or ""),
                vector_id=(str(payload.get("vector_id") or "") or None),
                alpha=alpha_val,
                layer_indices=parsed_layers,
                target_submodules=parsed_subs,
                layer_scale=scale_val,
                preserve_norm=preserve_norm,
                head_surgery=heads,
                subspace_directions=directions,
            )
        if method == "studio.vector.inspect":
            return service.vector_inspect(vector_id=str(payload["vector_id"]))
        if method == "studio.vector.edit":
            raw_zero_idx = str(payload.get("zero_neuron_indices") or "").strip()
            raw_clamp = str(payload.get("clamp_abs") or "").strip()
            raw_top_k = str(payload.get("keep_top_k") or "").strip()
            try:
                zero_indices = json.loads(raw_zero_idx) if raw_zero_idx else []
                scale = float(str(payload["scale"]))
                clamp_abs = float(raw_clamp) if raw_clamp else None
                keep_top_k = int(raw_top_k) if raw_top_k else None
            except (json.JSONDecodeError, TypeError, ValueError):
                raise ProtocolFault("DF618") from None
            if not isinstance(zero_indices, list) or any(
                isinstance(i, bool) or not isinstance(i, int) for i in zero_indices
            ):
                raise ProtocolFault("DF618")
            return service.vector_edit(
                vector_id=str(payload["vector_id"]),
                new_trait_name=(str(payload.get("new_trait_name") or "") or None),
                scale=scale,
                clamp_abs=clamp_abs,
                zero_neuron_indices=zero_indices,
                keep_top_k=keep_top_k,
                normalize=str(payload["normalize"]).lower() == "true",
            )
        return None

    def _studio_remote_request(self, service: Any, method: str, payload: dict[str, object]) -> dict[str, Any] | None:
        if method == "studio.hf.status":
            verify = str(payload.get("verify") or "false").strip().lower() == "true"
            return service.hf_status(verify=verify)
        if method == "studio.hf.auth":
            return service.hf_auth(
                action=str(payload["action"]),
                token=str(payload.get("token") or ""),
            )
        if method == "studio.hf.search":
            raw_limit = str(payload.get("limit") or "10").strip()
            limit = int(raw_limit) if raw_limit.isdecimal() else 10
            raw_st = str(payload.get("safetensors_only") or "true").strip().lower()
            return service.hf_search(
                query=str(payload["query"]),
                kind=str(payload.get("kind") or "model").strip() or "model",
                limit=limit,
                safetensors_only=(raw_st != "false"),
            )
        if method == "studio.hf.pull":
            raw_files = str(payload.get("files") or "").strip()
            parsed_files: list[str] | None = None
            if raw_files:
                if raw_files.startswith("["):
                    try:
                        loaded = json.loads(raw_files)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        raise ProtocolFault("DF618") from None
                    if not isinstance(loaded, list) or not all(
                        isinstance(x, str) and x.strip() for x in loaded
                    ):
                        raise ProtocolFault("DF618")
                    parsed_files = [x.strip() for x in loaded]
                else:
                    parsed_files = [s.strip() for s in raw_files.split(",") if s.strip()]
            return service.hf_pull(
                repo_id=str(payload["repo_id"]),
                revision=str(payload["revision"]),
                kind=str(payload.get("kind") or "model").strip() or "model",
                files=parsed_files,
            )
        if method == "studio.hf.push":
            raw_private = str(payload.get("private") or "true").strip().lower()
            return service.hf_push(
                repo_id=str(payload["repo_id"]),
                artifact_kind=str(payload["artifact_kind"]),
                run_id=str(payload.get("run_id") or ""),
                vector_id=str(payload.get("vector_id") or ""),
                source_path=str(payload.get("source_path") or ""),
                private=(raw_private != "false"),
                license_id=str(payload.get("license") or "apache-2.0").strip() or "apache-2.0",
                commit_message=str(payload.get("commit_message") or ""),
                branch=str(payload.get("branch") or "main").strip() or "main",
            )
        if method == "studio.ssh.configure":
            raw_port = str(payload.get("port") or "").strip()
            raw_timeout = str(payload.get("connect_timeout_s") or "").strip()
            raw_policy = str(payload.get("host_key_policy") or "").strip().lower()
            return service.ssh_configure(
                host_id=str(payload["host_id"]) if "host_id" in payload else None,
                hostname=str(payload["hostname"]) if "hostname" in payload else None,
                port=int(raw_port) if raw_port else None,
                username=str(payload["username"]) if "username" in payload else None,
                remote_work_dir=(
                    str(payload["remote_work_dir"]) if "remote_work_dir" in payload else None
                ),
                remote_python=(
                    str(payload["remote_python"]) if "remote_python" in payload else None
                ),
                host_key_policy=(raw_policy or None) if "host_key_policy" in payload else None,  # type: ignore[arg-type]
                known_hosts_path=(
                    str(payload["known_hosts_path"]) if "known_hosts_path" in payload else None
                ),
                connect_timeout_s=int(raw_timeout) if raw_timeout else None,
                set_as_default_mode=(
                    str(payload.get("set_as_default_mode") or "").strip().lower() == "true"
                ),
            )
        if method == "studio.ssh.probe":
            return service.ssh_probe(host_id=str(payload.get("host_id") or ""))
        if method == "studio.kaggle.configure":
            raw_wc = str(payload.get("max_wall_clock_seconds") or "").strip()
            raw_poll = str(payload.get("poll_interval_seconds") or "").strip()
            raw_net = str(payload.get("enable_internet") or "").strip().lower()
            return service.kaggle_configure(
                username=str(payload["username"]) if "username" in payload else None,
                default_spec=(str(payload["default_spec"]).strip() or None) if "default_spec" in payload else None,  # type: ignore[arg-type]
                dataset_slug=str(payload["dataset_slug"]) if "dataset_slug" in payload else None,
                kernel_slug=str(payload["kernel_slug"]) if "kernel_slug" in payload else None,
                enable_internet=(raw_net != "false") if "enable_internet" in payload and raw_net else None,
                max_wall_clock_seconds=int(raw_wc) if raw_wc else None,
                poll_interval_seconds=int(raw_poll) if raw_poll else None,
                set_as_default_mode=(
                    str(payload.get("set_as_default_mode") or "").strip().lower() == "true"
                ),
            )
        if method == "studio.kaggle.probe":
            return service.kaggle_probe()
        if method == "studio.kaggle.poll_run":
            return service.kaggle_poll_remote_run(run_id=str(payload["run_id"]))
        if method == "studio.kaggle.reattach_run":
            return service.kaggle_reattach_remote_run(run_id=str(payload["run_id"]))
        if method == "secrets.status":
            return service.secrets_status(slot=str(payload.get("slot") or ""))
        if method == "secrets.set":
            return service.secrets_set(
                slot=str(payload["slot"]),
                value=str(payload["value"]),
            )
        if method == "secrets.delete":
            return service.secrets_delete(slot=str(payload["slot"]))
        return None

    def _studio_request(self, method: str, payload: dict[str, object]) -> dict[str, Any]:
        from dataforge_workbench.studio import StudioError, StudioService

        try:
            if (preflight := self._studio_preflight_request(method, payload)) is not None:
                return preflight

            workspace = self._path(payload["workspace"])
            self._require_workspace(workspace)
            service = StudioService(workspace)
            if method == "studio.overview":
                return service.overview()
            if method == "studio.colab.status":
                return service.colab_status()
            if method == "studio.colab.configure":
                raw_fb = payload.get("allow_gpu_fallback")
                raw_local_py = payload.get("local_python")
                raw_local_dev = str(payload.get("local_device") or "").strip()
                raw_idle = str(payload.get("idle_timeout_minutes") or "").strip()
                raw_exec = str(payload.get("execution_mode") or "").strip()
                order = payload.get("colab_gpu_fallback_order")
                return service.colab_configure(
                    client_id=str(payload["client_id"]) if "client_id" in payload else None,
                    default_spec=str(payload["default_spec"]) if "default_spec" in payload else None,
                    execution_mode=(raw_exec or None) if "execution_mode" in payload else None,  # type: ignore[arg-type]
                    allow_gpu_fallback=(str(raw_fb) == "true") if raw_fb is not None else None,
                    local_python=str(raw_local_py) if raw_local_py is not None else None,
                    local_device=raw_local_dev or None,  # type: ignore[arg-type]
                    idle_timeout_minutes=int(raw_idle) if raw_idle else None,
                    colab_gpu_fallback_order=parse_studio_fallback_order(order) if order else None,
                )
            if method == "studio.colab.exec_cell":
                raw_timeout = str(payload.get("timeout_s") or "").strip()
                raw_allow_create = str(payload.get("allow_create") or "true").strip().lower()
                return service.colab_exec_cell(
                    code=str(payload["code"]),
                    execution_mode=str(payload.get("execution_mode") or ""),
                    runtime_spec=str(payload.get("runtime_spec") or ""),
                    timeout_s=int(raw_timeout) if raw_timeout else 120,
                    reset_runtime=str(payload.get("reset_runtime") or "").lower() == "true",
                    allow_create=(raw_allow_create != "false"),
                )
            if method == "studio.colab.download_file":
                raw_timeout = str(payload.get("timeout_s") or "").strip()
                raw_size = str(payload.get("expected_size_bytes") or "").strip()
                return service.colab_download_file(
                    remote_path=str(payload["remote_path"]),
                    destination=self._path(payload["destination"]),
                    expected_sha256=str(payload.get("expected_sha256") or ""),
                    expected_size_bytes=int(raw_size) if raw_size else None,
                    timeout_s=int(raw_timeout) if raw_timeout else 300,
                )
            if method == "studio.colab.disconnect":
                raw_suppress = str(payload.get("suppress_errors") or "true").strip().lower()
                return service.colab_disconnect(suppress_errors=(raw_suppress != "false"))
            if method == "studio.notebook.export":
                return service.export_colab_notebook(
                    base_model=str(payload["base_model"]),
                    manifest_artifact_id=str(payload.get("manifest_artifact_id") or ""),
                    epochs=str(payload.get("epochs") or "1"),
                    lora_r=str(payload.get("lora_r") or "16"),
                    learning_rate=str(payload.get("learning_rate") or "0.0002"),
                    runtime_spec=str(payload.get("runtime_spec") or ""),
                    vaccine_vector_id=str(payload.get("vaccine_vector_id") or ""),
                    lisa_layers=str(payload.get("lisa_layers") or ""),
                    scratchpad_code=str(payload.get("scratchpad_code") or ""),
                    **_finetune_options(payload),
                    **_pro_config_options(service.export_colab_notebook, _optional_pro_training_config(payload)),
                )
            if method == "studio.local.probe":
                return service.local_probe(
                    python_executable=str(payload.get("python_executable") or ""),
                )
            if method == "studio.colab.login":
                raw_file = str(payload["client_id_file"]).strip()
                client_file: Path | None = None
                if raw_file:
                    client_file = self._path(raw_file)
                    try:
                        mode = client_file.lstat().st_mode
                    except OSError:
                        raise ProtocolFault("DF102") from None
                    if stat.S_ISLNK(mode) or not stat.S_ISREG(mode) or client_file.suffix.lower() != ".json":
                        raise ProtocolFault("DF103")
                return service.colab_login(
                    client_id=str(payload["client_id"]).strip() or None,
                    client_id_file=client_file,
                    open_browser=True,
                    timeout_s=180,
                )
            if method == "studio.colab.specs":
                return service.colab_list_specs()
            if method == "studio.dataset.import_pairs":
                source_path = self._path(payload["source"])
                return service.import_sft_file(
                    source_path=source_path,
                    display_name=str(payload["display_name"]).strip() or None,
                )
            if method == "studio.pairs.list":
                trait = str(payload["trait"]) or None
                return service.pairs_list(trait=trait)
            if method == "studio.pairs.add":
                return service.pairs_add(
                    trait=str(payload["trait"]),
                    prompt=str(payload["prompt"]),
                    positive_response=str(payload["positive_response"]),
                    negative_response=str(payload["negative_response"]),
                )
            if method == "studio.pairs.delete":
                return service.pairs_delete(pair_id=str(payload["pair_id"]))
            if method == "studio.pairs.from_dataset":
                return service.pairs_from_dataset(
                    manifest_artifact_id=str(payload["manifest_artifact_id"]),
                    trait=str(payload["trait"]),
                )
            if method == "studio.pairs.export_preference":
                return service.pairs_export_preference(
                    trait=str(payload.get("trait") or "").strip() or None,
                    output_name=str(payload.get("output_name") or "").strip() or None,
                )
            if method == "studio.eval.diff_runs":
                run_ids = parse_studio_json(payload["run_ids"])
                metrics = parse_studio_json(payload["metrics"]) if payload.get("metrics") else []
                if not isinstance(run_ids, list) or not isinstance(metrics, list):
                    raise ProtocolFault("DF618")
                return service.eval_diff_runs(run_ids=run_ids, metrics=metrics)
            if method == "studio.eval.run_rubric":
                rubric = parse_studio_json(payload["rubric"])
                samples = parse_studio_json(payload["samples"]) if payload.get("samples") else []
                if not isinstance(rubric, dict) or not isinstance(samples, list):
                    raise ProtocolFault("DF618")
                return service.eval_run_rubric(
                    rubric=rubric,
                    suite_name=str(payload.get("suite_name") or "").strip() or None,
                    run_id=str(payload.get("run_id") or "").strip() or None,
                    adapter_path=str(payload.get("adapter_path") or "") or None,
                    samples=samples,
                    execution_mode=str(payload.get("execution_mode") or "") or None,
                    runtime_spec=str(payload.get("runtime_spec") or "") or None,
                )
            if method == "studio.eval.results.list":
                return service.eval_results_list(
                    limit=self._parse_ascii_limit(payload.get("limit", "20")),
                    run_id=str(payload.get("run_id") or "").strip() or None,
                )
            if method == "studio.recipes.list":
                return service.recipes_list()
            if method == "studio.bundles.list":
                return service.bundles_list(
                    modality=str(payload.get("modality") or "").strip() or None,
                    limit=self._parse_ascii_limit(payload.get("limit") or "50", strip=True),
                )
            if method == "studio.bundles.get":
                from dataforge_workbench.desktop.protocol import MAX_PAYLOAD_BYTES
                from dataforge_workbench.studio import service_multimodal
                from dataforge_workbench.studio.media_preview import fit_bundle_previews

                result = service_multimodal.bundles_get(
                    service,
                    bundle_id=str(payload["bundle_id"]),
                    verify=str(payload.get("verify") or "").strip().lower() == "true",
                    preview_asset_digest=str(payload["preview_asset_digest"]) if "preview_asset_digest" in payload else None,
                    preview_max_bytes=int(str(payload.get("preview_max_bytes", "262144"))),
                    include_waveform=payload.get("include_waveform") == "true",
                    waveform_bins=int(str(payload.get("waveform_bins", "128"))),
                    include_held_out_samples=payload.get("include_held_out_samples") == "true",
                )
                if "asset_preview" in result or "held_out_samples" in result:
                    return fit_bundle_previews(result, max_bytes=MAX_PAYLOAD_BYTES - 1024)
                return result
            if method == "studio.bundles.register_asset":
                metadata = (
                    parse_studio_json(payload["metadata"])
                    if str(payload.get("metadata") or "").strip()
                    else None
                )
                rights = (
                    parse_studio_json(payload["rights"])
                    if str(payload.get("rights") or "").strip()
                    else None
                )
                if metadata is not None and not isinstance(metadata, dict):
                    raise ProtocolFault("DF618")
                if rights is not None and not isinstance(rights, dict):
                    raise ProtocolFault("DF618")
                return service.bundles_register_asset(
                    source_path=self._path(payload["source_path"]),
                    media_type=str(payload["media_type"]),
                    metadata=metadata,
                    rights=rights,
                    parent_digest=str(payload.get("parent_digest") or "").strip() or None,
                    transform_fingerprint=str(payload.get("transform_fingerprint") or "").strip(),
                )
            if method == "studio.bundles.build":
                samples = parse_studio_json(payload["samples"])
                if not isinstance(samples, list):
                    raise ProtocolFault("DF618")
                raw_shard = str(payload.get("shard_size") or "").strip()
                return service.bundles_build(
                    modality=str(payload["modality"]),
                    samples=samples,
                    shard_size=int(raw_shard) if raw_shard else None,
                )
            if method == "studio.vlm.finetune.launch":
                raw_epochs = str(payload.get("epochs") or "").strip()
                raw_lora_r = str(payload.get("lora_r") or "").strip()
                raw_lora_alpha = str(payload.get("lora_alpha") or "").strip()
                raw_lr = str(payload.get("learning_rate") or "").strip()
                raw_bs = str(payload.get("batch_size") or "").strip()
                raw_seq = str(payload.get("max_seq_length") or "").strip()
                raw_min_px = str(payload.get("min_pixels") or "").strip()
                raw_max_px = str(payload.get("max_pixels") or "").strip()
                raw_async = str(payload.get("async_mode") or "").strip().lower()
                return service.vlm_finetune_launch(
                    bundle_id=str(payload["bundle_id"]),
                    base_model=str(payload["base_model"]),
                    output_name=str(payload.get("output_name") or "").strip() or None,
                    epochs=int(raw_epochs) if raw_epochs else 1,
                    lora_r=int(raw_lora_r) if raw_lora_r else 16,
                    lora_alpha=int(raw_lora_alpha) if raw_lora_alpha else None,
                    learning_rate=float(raw_lr) if raw_lr else 2e-4,
                    batch_size=int(raw_bs) if raw_bs else 1,
                    max_seq_length=int(raw_seq) if raw_seq else 2048,
                    min_pixels=int(raw_min_px) if raw_min_px else 256 * 28 * 28,
                    max_pixels=int(raw_max_px) if raw_max_px else 1024 * 28 * 28,
                    load_in_4bit=str(payload.get("load_in_4bit") or "").strip().lower() == "true",
                    model_revision=str(payload.get("model_revision") or "").strip(),
                    execution_mode=(str(payload.get("execution_mode") or "").strip() or None),  # type: ignore[arg-type]
                    runtime_spec=str(payload.get("runtime_spec") or "").strip() or None,
                    allow_unsloth_lgpl=str(payload.get("allow_unsloth_lgpl") or "").strip().lower() == "true",
                    async_mode=(raw_async != "false"),
                    **_pro_config_options(service.vlm_finetune_launch, _optional_pro_training_config(payload)),
                )
            if method == "studio.finetune.launch":
                raw_lisa = str(payload.get("lisa_layers") or "").strip()
                return service.finetune_launch(
                    base_model=str(payload["base_model"]),
                    manifest_artifact_id=str(payload["manifest_artifact_id"]),
                    epochs=int(str(payload["epochs"])),
                    lora_r=int(str(payload["lora_r"])),
                    learning_rate=float(str(payload["learning_rate"])),
                    runtime_spec=str(payload["runtime_spec"]) or None,
                    execution_mode=(str(payload["execution_mode"]) or None),  # type: ignore[arg-type]
                    vaccine_vector_id=str(payload["vaccine_vector_id"]) or None,
                    lisa_layers=int(raw_lisa) if raw_lisa else 0,
                    async_mode=True,
                    **_finetune_options(payload),
                    **_pro_config_options(service.finetune_launch, _optional_pro_training_config(payload)),
                )
            if method == "studio.steering.extract":
                return service.steering_extract(
                    base_model=str(payload["base_model"]),
                    trait=str(payload["trait"]),
                    layer_fraction=float(str(payload["layer_fraction"])),
                    runtime_spec=str(payload["runtime_spec"]) or None,
                    execution_mode=(str(payload["execution_mode"]) or None),  # type: ignore[arg-type]
                )
            if method == "studio.steering.compare":
                return service.steering_compare(
                    vector_id=str(payload["vector_id"]),
                    prompt=str(payload["prompt"]),
                    prompts=self._parse_optional_prompts(payload.get("prompts")),
                    alpha=float(str(payload["alpha"])),
                    bake_mode=str(payload["bake_mode"]),  # type: ignore[arg-type]
                    execution_mode=(str(payload["execution_mode"]) or None),  # type: ignore[arg-type]
                )
            if method == "studio.adapter.compare":
                return service.adapter_compare(
                    run_id=str(payload["run_id"]),
                    prompt=str(payload["prompt"]),
                    prompts=self._parse_optional_prompts(payload.get("prompts")),
                    runtime_spec=str(payload["runtime_spec"]) or None,
                    execution_mode=(str(payload["execution_mode"]) or None),  # type: ignore[arg-type]
                )
            if method == "studio.model.export":
                try:
                    alpha = float(str(payload["alpha"]))
                except (TypeError, ValueError):
                    raise ProtocolFault("DF618") from None
                return service.model_export(
                    run_id=(str(payload.get("run_id") or "") or None),
                    vector_id=(str(payload.get("vector_id") or "") or None),
                    export_format=str(payload["export_format"]),  # type: ignore[arg-type]
                    bake_mode=str(payload["bake_mode"]),  # type: ignore[arg-type]
                    alpha=alpha,
                    output_name=(str(payload.get("output_name") or "") or None),
                    runtime_spec=(str(payload["runtime_spec"]) or None),
                    execution_mode=(str(payload["execution_mode"]) or None),  # type: ignore[arg-type]
                )
            if method == "studio.runs.list":
                return service.runs_list()
            if method == "studio.runs.cancel":
                return service.cancel_run(run_id=str(payload["run_id"]))
            if (result := self._studio_weights_request(service, method, payload)) is not None:
                return result
            if (result := self._studio_remote_request(service, method, payload)) is not None:
                return result
        except StudioError as exc:
            raise ProtocolFault(exc.code) from None
        raise ProtocolFault("DF619")

    def _plugin_request(self, method: str, payload: dict[str, object]) -> dict[str, Any]:
        from dataforge_workbench.desktop.errors import ProtocolFault
        from dataforge_workbench.plugins.host import PluginHost
        from dataforge_workbench.plugins.installer import (
            AdapterRequired,
            PluginInstaller,
        )
        from dataforge_workbench.plugins.models import PluginError
        from dataforge_workbench.plugins.registry import PluginRegistry

        if self._plugin_registry is None:
            self._plugin_registry = PluginRegistry(dataforge_version=DATAFORGE_VERSION)
            self._plugin_host = PluginHost(self._plugin_registry)
        registry = self._plugin_registry
        host = self._plugin_host
        installer = PluginInstaller(registry)
        try:
            if method == "plugin.invoke":
                plugin_id = str(payload["plugin_id"])
                plugin_payload = payload["payload"]
                if not isinstance(plugin_payload, dict):
                    raise ProtocolFault("DF618")
                self._last_plugin_invocation_failure = None
                try:
                    return host.invoke(plugin_id, "process", plugin_payload)
                except PluginError as exc:
                    if exc.code in {"DF904", "DF905", "DF906", "DF907", "DF908", "DF910"}:
                        self._remember_plugin_invocation_failure(
                            plugin_id, host, operation="process", diagnostic_code=exc.code,
                        )
                    if exc.code == "DF910":
                        raise ProtocolFault("DF910", plugin_details=host.invocation_diagnostic) from None
                    raise
                except Exception:  # noqa: BLE001 - plugin internals stay outside the IPC boundary.
                    self._remember_plugin_invocation_failure(
                        plugin_id, host, operation="process", diagnostic_code="DF910",
                    )
                    raise ProtocolFault("DF910", plugin_details=host.invocation_diagnostic) from None
            if method == "plugin.list":
                from dataforge_workbench.desktop.capabilities import CapabilityRegistry

                with self._plugin_install_state_lock:
                    latest_failure = next(
                        (
                            operation
                            for operation in reversed(self._plugin_install_operations.values())
                            if operation.get("state") == "FAILED"
                            and operation.get("capability") in {"documents", "asr"}
                        ),
                        None,
                    )
                    recent_capability_failure = (
                        {
                            "capability": latest_failure["capability"],
                            "error_code": latest_failure.get("error_code") or "DF910",
                            "technical_detail": (
                                latest_failure.get("technical_detail")[:4096]
                                if isinstance(latest_failure.get("technical_detail"), str)
                                else None
                            ),
                        }
                        if latest_failure is not None
                        else None
                    )
                return {
                    "plugins": [_plugin_view(registry.info(plugin_id)) for plugin_id in (item.manifest.plugin_id for item in registry.list())],
                    "developer_mode": registry.developer_mode,
                    "capabilities": CapabilityRegistry(registry.storage_root).snapshot(),
                    "recent_capability_failure": recent_capability_failure,
                    "recent_plugin_failure": self._last_plugin_invocation_failure,
                }
            if method == "plugin.developer_mode.set":
                enabled = payload["enabled"] == "true"
                registry.set_developer_mode(enabled)
                return {"developer_mode": registry.developer_mode}
            if method == "plugin.repository.inspect":
                try:
                    inspection = installer.inspect(str(payload["repository_url"]))
                except AdapterRequired:
                    return {"status": "ADAPTER_REQUIRED"}
                info = next(
                    (item for item in registry.list() if item.manifest.plugin_id == inspection.manifest.plugin_id),
                    None,
                )
                old_permissions = set(info.manifest.permissions) if info else set()
                new_permissions = set(inspection.manifest.permissions)
                return {
                    "status": "READY_TO_REVIEW",
                    **inspection.to_dict(),
                    "permission_diff": {
                        "added": sorted(new_permissions - old_permissions),
                        "removed": sorted(old_permissions - new_permissions),
                    },
                    "existing_plugin": info is not None,
                }
            if method == "plugin.repository.install":
                install_id = str(uuid4())
                with self._plugin_install_state_lock:
                    if any(
                        operation.get("state") not in {"READY", "FAILED"}
                        for operation in self._plugin_install_operations.values()
                    ):
                        raise PluginError("unavailable")
                    if len(self._plugin_install_operations) >= 32:
                        for old_id, operation in tuple(self._plugin_install_operations.items()):
                            if operation.get("state") in {"READY", "FAILED"}:
                                self._plugin_install_operations.pop(old_id, None)
                                break
                        if len(self._plugin_install_operations) >= 32:
                            raise PluginError("unavailable")
                    self._plugin_install_operations[install_id] = {
                        "install_id": install_id,
                        "state": "PREPARING",
                        "plugin": None,
                        "error_code": None,
                    }

                def progress(state: str) -> None:
                    with self._plugin_install_state_lock:
                        operation = self._plugin_install_operations.get(install_id)
                        if operation is not None:
                            operation["state"] = state

                def install() -> None:
                    try:
                        with self._plugin_install_lock:
                            plugin = installer.install(
                                repository_url=str(payload["repository_url"]),
                                revision=str(payload["revision"]),
                                manifest_sha256=str(payload["manifest_sha256"]),
                                tree_sha256=str(payload["tree_sha256"]),
                                progress=progress,
                            )
                        with self._plugin_install_state_lock:
                            operation = self._plugin_install_operations.get(install_id)
                            if operation is not None:
                                operation.update(state="READY", plugin=plugin)
                    except PluginError as exc:
                        error_code = exc.code
                        with self._plugin_install_state_lock:
                            operation = self._plugin_install_operations.get(install_id)
                            if operation is not None:
                                operation.update(state="FAILED", error_code=error_code)
                    except Exception:  # noqa: BLE001 - installer details remain local and redacted.
                        with self._plugin_install_state_lock:
                            operation = self._plugin_install_operations.get(install_id)
                            if operation is not None:
                                operation.update(state="FAILED", error_code="DF910")

                threading.Thread(target=install, name="dataforge-plugin-install", daemon=False).start()
                return {"install_id": install_id, "state": "PREPARING"}
            if method == "plugin.capability.install":
                if payload["network_consent"] != "true":
                    raise PluginError("permission_denied")
                capability = str(payload["capability"])
                install_id = str(uuid4())
                with self._plugin_install_state_lock:
                    if any(operation.get("state") not in {"READY", "FAILED"} for operation in self._plugin_install_operations.values()):
                        raise PluginError("unavailable")
                    self._plugin_install_operations[install_id] = {
                        "install_id": install_id,
                        "state": "PREPARING",
                        "plugin": None,
                        "capability": capability,
                        "error_code": None,
                        "technical_detail": None,
                    }

                def progress(state: str) -> None:
                    with self._plugin_install_state_lock:
                        operation = self._plugin_install_operations.get(install_id)
                        if operation is not None:
                            operation["state"] = state

                def install_capability() -> None:
                    try:
                        with self._plugin_install_lock:
                            result = installer.install_capability(capability, progress=progress)
                        with self._plugin_install_state_lock:
                            operation = self._plugin_install_operations.get(install_id)
                            if operation is not None:
                                operation.update(state="READY", capability_result=result)
                    except PluginError as exc:
                        with self._plugin_install_state_lock:
                            operation = self._plugin_install_operations.get(install_id)
                            if operation is not None:
                                detail = exc.detail or (
                                    f"capability={capability}; stage=CAPABILITY; "
                                    f"operation=install_capability; diagnostic={exc.code}; "
                                    "cleanup=not_started"
                                )
                                operation.update(
                                    state="FAILED",
                                    error_code=exc.code,
                                    technical_detail=detail[:4096],
                                )
                    except Exception as exc:  # noqa: BLE001 - expose only the safe error class.
                        with self._plugin_install_state_lock:
                            operation = self._plugin_install_operations.get(install_id)
                            if operation is not None:
                                operation.update(
                                    state="FAILED",
                                    error_code="DF910",
                                    technical_detail=(
                                        f"capability={capability}; stage=CAPABILITY; "
                                        "operation=install_capability; "
                                        f"failure_category=internal; error_type={type(exc).__name__}; "
                                        "cleanup=unknown"
                                    ),
                                )

                threading.Thread(target=install_capability, name="dataforge-capability-install", daemon=False).start()
                return {"install_id": install_id, "state": "PREPARING", "capability": capability}
            if method == "plugin.install.status":
                with self._plugin_install_state_lock:
                    operation = self._plugin_install_operations.get(str(payload["install_id"]))
                    if operation is None:
                        raise PluginError("unavailable")
                    return dict(operation)
            if method == "plugin.trust_revision":
                plugin_id = str(payload["plugin_id"])
                registry.trust_revision(
                    plugin_id, str(payload["repository_url"]), str(payload["revision"])
                )
                host.health(plugin_id)
                return {"plugin": _plugin_view(registry.info(plugin_id))}
            if method == "plugin.set_enabled":
                plugin_id = str(payload["plugin_id"])
                enabled = payload["enabled"] == "true"
                if enabled:
                    registry.validate_enable(plugin_id)
                    try:
                        host.health(plugin_id)
                    except PluginError as exc:
                        self._remember_plugin_invocation_failure(
                            plugin_id, host, operation="enable.health", diagnostic_code=exc.code,
                        )
                        if exc.code == "DF910":
                            raise ProtocolFault("DF910", plugin_details=host.invocation_diagnostic) from None
                        raise
                    except Exception:  # noqa: BLE001 - plugin internals stay outside the IPC boundary.
                        self._remember_plugin_invocation_failure(
                            plugin_id, host, operation="enable.health", diagnostic_code="DF910",
                        )
                        raise ProtocolFault("DF910", plugin_details=host.invocation_diagnostic) from None
                registry.set_enabled(plugin_id, enabled)
                return {"plugin": _plugin_view(registry.info(plugin_id))}
            if method == "plugin.remove":
                plugin_id = str(payload["plugin_id"])
                registry.remove_plugin(plugin_id)
                if (
                    self._last_plugin_invocation_failure is not None
                    and self._last_plugin_invocation_failure["plugin_id"] == plugin_id
                ):
                    self._last_plugin_invocation_failure = None
                return {"plugins": [_plugin_view(info) for info in registry.list()]}
        except PluginError as exc:
            raise ProtocolFault(exc.code) from None
        except ProtocolFault:
            raise
        except Exception:  # noqa: BLE001 - repository and plugin internals stay outside IPC.
            raise ProtocolFault("DF910") from None
        raise ProtocolFault("DF619")

    def _remember_plugin_invocation_failure(
        self,
        plugin_id: str,
        host,
        *,
        operation: str,
        diagnostic_code: str,
    ) -> None:
        from dataforge_workbench.plugins.host import (
            PLUGIN_FAILURE_CATEGORIES,
            PLUGIN_FAILURE_CLASSES,
            PLUGIN_INVOCATION_PHASES,
            PLUGIN_PROTOCOL_STAGES,
            PLUGIN_TIMEOUT_STAGES,
        )
        from dataforge_workbench.plugins.models import PluginError

        phase = getattr(host, "invocation_phase", "UNKNOWN")
        if phase not in PLUGIN_INVOCATION_PHASES:
            phase = "UNKNOWN"
        safe_plugin_id = (
            plugin_id
            if len(plugin_id) <= 64
            and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", plugin_id)
            else None
        )
        revision = None
        try:
            info = self._plugin_registry.info(plugin_id)
            candidate_revision = info.revision
            if isinstance(candidate_revision, str) and re.fullmatch(r"[0-9a-f]{40,64}", candidate_revision):
                revision = candidate_revision
            candidate_plugin_id = info.manifest.plugin_id
            if (
                isinstance(candidate_plugin_id, str)
                and len(candidate_plugin_id) <= 64
                and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", candidate_plugin_id)
            ):
                safe_plugin_id = candidate_plugin_id
        except PluginError:
            pass
        invocation = getattr(host, "invocation_diagnostic", {})
        if not isinstance(invocation, dict):
            invocation = {}
        child_exit_code = invocation.get("child_exit_code")
        protocol_stage = invocation.get("protocol_stage")
        error_category = invocation.get("error_category")
        timeout_stage = invocation.get("timeout_stage")
        failure_class = invocation.get("failure_class")
        failure = {
            "plugin_id": safe_plugin_id,
            "revision": revision,
            "operation": operation if operation in {"process", "enable.health"} else "unknown",
            "diagnostic_code": (
                diagnostic_code
                if re.fullmatch(r"DF9[0-1][0-9]", diagnostic_code)
                else "DF910"
            ),
            "phase": phase,
            "child_spawn_attempted": invocation.get("child_spawn_attempted") is True,
            "child_exit_code": (
                child_exit_code
                if type(child_exit_code) is int and -255 <= child_exit_code <= 65535
                else None
            ),
            "protocol_stage": protocol_stage if protocol_stage in PLUGIN_PROTOCOL_STAGES else None,
            "error_category": error_category if error_category in PLUGIN_FAILURE_CATEGORIES else "OTHER_INTERNAL",
        }
        if timeout_stage in PLUGIN_TIMEOUT_STAGES:
            failure["timeout_stage"] = timeout_stage
        if failure_class in PLUGIN_FAILURE_CLASSES:
            failure["failure_class"] = failure_class
        self._last_plugin_invocation_failure = failure

    @staticmethod
    def _profile_capabilities(suffix: str) -> list[dict[str, Any]]:
        from dataforge_workbench.desktop.capabilities import CapabilityRegistry

        return CapabilityRegistry().profiles(suffix)

    def _submit_job(
        self, workspace: Path, materialization_id: str, profile: str
    ) -> dict[str, Any]:
        from dataforge_workbench.desktop.errors import ProtocolFault
        from dataforge_workbench.multiworker.repository import MultiworkerError
        from dataforge_workbench.multiworker.service import MultiworkerService

        self._require_workspace(workspace)
        state_path, artifact_path = self._workspace_paths(workspace)
        if profile in {"document", "media"}:
            return self._submit_isolated_job(
                workspace,
                state_path,
                artifact_path,
                materialization_id,
                profile,
            )
        try:
            with MultiworkerService(
                workspace, state_db=state_path, artifact_root=artifact_path
            ) as service:
                materialization = service.repository.get_source_materialization(
                    materialization_id
                )
                suffix = str(materialization.metadata.get("logical_suffix", ""))
                capability = next(
                    (
                        item
                        for item in self._profile_capabilities(suffix)
                        if item["id"] == profile
                    ),
                    None,
                )
                if capability is None or not capability["available"]:
                    raise ProtocolFault("DF103")
                from dataforge_workbench.desktop.capabilities import CapabilityRegistry

                capability_registry = CapabilityRegistry()
                submitted = service.submit_source_profiles(
                    [materialization_id],
                    profile=profile,
                    runtime_options=capability_registry.runtime_options(profile),
                )
                status = service.status(submitted["job_id"])
        except ProtocolFault:
            raise
        except MultiworkerError as exc:
            raise ProtocolFault(exc.diagnostic_code) from None
        except Exception:  # noqa: BLE001 - no raw state, paths, or traceback cross IPC.
            raise ProtocolFault("DF027") from None
        self._start_worker(workspace, submitted["job_id"])
        return {
            "job_id": submitted["job_id"],
            "reused": submitted["reused"],
            "state": status["state"],
            "expected_task_count": status["expected_task_count"],
        }

    def _start_worker(self, workspace: Path, job_id: str) -> None:
        if not self._start_workers_enabled:
            return
        try:
            profile = self._persisted_profile(workspace, job_id)
        except Exception:  # noqa: BLE001 - keep scheduler details out of the UI boundary.
            _LOGGER.error("Desktop M8 worker profile could not be verified (DF027)")
            return
        if profile in {"document", "media"}:
            state_path, artifact_path = self._workspace_paths(workspace)
            self._start_isolated_worker(
                workspace, state_path, artifact_path, job_id
            )
            return
        worker_key = (str(workspace.resolve()), job_id)
        with self._worker_lock:
            current = self._workers.get(worker_key)
            if current is not None and current.is_alive():
                return

            def run() -> None:
                try:
                    from dataforge_workbench.multiworker.service import (
                        MultiworkerService,
                    )

                    state_path, artifact_path = self._workspace_paths(workspace)
                    with MultiworkerService(
                        workspace, state_db=state_path, artifact_root=artifact_path
                    ) as service:
                        service.run_available(job_id, max_tasks=1000)
                except Exception:  # noqa: BLE001 - contain worker failures without leaking details.
                    _LOGGER.error(
                        "Desktop M8 worker stopped unexpectedly; canonical status remains authoritative (DF027)"
                    )
                finally:
                    with self._worker_lock:
                        if self._workers.get(worker_key) is threading.current_thread():
                            self._workers.pop(worker_key, None)

            thread = threading.Thread(
                target=run, name="dataforge-m8-job", daemon=False
            )
            self._workers[worker_key] = thread
            thread.start()

    def _persisted_profile(self, workspace: Path, job_id: str) -> str | None:
        from dataforge_workbench.multiworker.work_spec import read_work_spec

        with self._service(workspace) as service:
            rows = service.repository.list_tasks_page(job_id, limit=1)
            if not rows:
                return None
            task = service.repository.get_task(job_id, rows[0]["task_id"])
            if task["task_kind"] != "SOURCE_PROFILE":
                return None
            artifact = service.repository.get_artifact(task["work_spec_artifact_id"])
            spec = read_work_spec(
                service.store,
                artifact,
                expected_artifact_id=task["work_spec_artifact_id"],
            )
            profile = spec["profile_projection"].get("profile_id")
            return profile if isinstance(profile, str) else None

    @staticmethod
    def _read_line_with_timeout(
        stream: Any, timeout_seconds: float, max_bytes: int
    ) -> bytes:
        from dataforge_workbench.desktop.errors import ProtocolFault

        if os.name == "posix":
            ready, _, _ = select.select([stream], [], [], timeout_seconds)
            if not ready:
                raise ProtocolFault("DF027")
            return stream.readline(max_bytes + 1)
        result: queue.Queue[bytes | BaseException] = queue.Queue(maxsize=1)

        def _reader() -> None:
            try:
                result.put_nowait(stream.readline(max_bytes + 1))
            except BaseException as exc:  # noqa: BLE001
                result.put_nowait(exc)

        threading.Thread(
            target=_reader, name="dataforge-capability-readline", daemon=True
        ).start()
        try:
            item = result.get(timeout=timeout_seconds)
        except queue.Empty:
            raise ProtocolFault("DF027") from None
        if isinstance(item, BaseException):
            raise ProtocolFault("DF027") from None
        return item

    def _submit_isolated_job(
        self,
        workspace: Path,
        state_path: Path,
        artifact_path: Path,
        materialization_id: str,
        profile: str,
    ) -> dict[str, Any]:
        from dataforge_workbench.desktop.errors import ProtocolFault

        request = {
            "operation": "submit",
            "workspace": str(workspace),
            "state_db": str(state_path),
            "artifact_root": str(artifact_path),
            "materialization_id": materialization_id,
            "profile": profile,
        }
        process = self._spawn_capability_process()
        try:
            process.stdin.write(json.dumps(request, separators=(",", ":")).encode() + b"\n")
            process.stdin.flush()
            line = self._read_line_with_timeout(process.stdout, 8, 64 * 1024)
            if len(line) > 64 * 1024 or not line.endswith(b"\n"):
                raise ProtocolFault("DF027")
            response = json.loads(line.decode("utf-8"))
            if not isinstance(response, dict) or response.get("ok") is not True:
                code = response.get("code") if isinstance(response, dict) else None
                raise ProtocolFault(code if code in {"DF026", "DF027", "DF103"} else "DF027")
            job_id = response.get("job_id")
            if not isinstance(job_id, str) or len(job_id) > 256:
                raise ProtocolFault("DF027")
            self._finish_isolated_submission(process, workspace, job_id)
            return response
        except Exception:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            raise

    def _finish_isolated_submission(
        self, process: subprocess.Popen[bytes], workspace: Path, job_id: str
    ) -> None:
        if not self._start_workers_enabled:
            process.stdin.write(b"NOOP\n")
            process.stdin.close()
            process.wait(timeout=5)
            return
        worker_key = (str(workspace.resolve()), job_id)
        with self._worker_lock:
            current = self._workers.get(worker_key)
            active = current is not None and current.is_alive()
            if active:
                process.stdin.write(b"NOOP\n")
                process.stdin.close()
                threading.Thread(
                    target=process.wait,
                    name="dataforge-capability-reaper",
                    daemon=True,
                ).start()
                return

            def wait_for_worker() -> None:
                try:
                    process.wait()
                finally:
                    with self._worker_lock:
                        if self._worker_processes.get(worker_key) is process:
                            self._worker_processes.pop(worker_key, None)
                        if self._workers.get(worker_key) is threading.current_thread():
                            self._workers.pop(worker_key, None)

            worker = threading.Thread(
                target=wait_for_worker,
                name="dataforge-capability-worker",
                daemon=True,
            )
            self._workers[worker_key] = worker
            self._worker_processes[worker_key] = process
            worker.start()
            process.stdin.write(b"RUN\n")
            process.stdin.close()

    def _start_isolated_worker(
        self,
        workspace: Path,
        state_path: Path,
        artifact_path: Path,
        job_id: str,
    ) -> None:
        from dataforge_workbench.desktop.errors import ProtocolFault

        worker_key = (str(workspace.resolve()), job_id)
        with self._worker_lock:
            current = self._workers.get(worker_key)
            if current is not None and current.is_alive():
                return

            request = {
                "operation": "run",
                "workspace": str(workspace),
                "state_db": str(state_path),
                "artifact_root": str(artifact_path),
                "job_id": job_id,
            }

            def run() -> None:
                process = None
                try:
                    process = self._spawn_capability_process(capture_stdout=False)
                    with self._worker_lock:
                        self._worker_processes[worker_key] = process
                    process.communicate(
                        json.dumps(request, separators=(",", ":")).encode() + b"\n",
                        timeout=None,
                    )
                except (OSError, ProtocolFault, subprocess.SubprocessError):
                    _LOGGER.error("Desktop isolated M8 worker stopped (DF027)")
                    if process is not None and process.poll() is None:
                        process.kill()
                        process.wait()
                finally:
                    with self._worker_lock:
                        if self._worker_processes.get(worker_key) is process:
                            self._worker_processes.pop(worker_key, None)
                        if self._workers.get(worker_key) is threading.current_thread():
                            self._workers.pop(worker_key, None)

            worker = threading.Thread(
                target=run, name="dataforge-capability-worker", daemon=False
            )
            self._workers[worker_key] = worker
            worker.start()

    @staticmethod
    def _spawn_capability_process(
        *, capture_stdout: bool = True
    ) -> subprocess.Popen[bytes]:
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--capability-worker"]
        else:
            command = [sys.executable, "-m", "dataforge_workbench.desktop", "--capability-worker"]
        environment = {
            key: os.environ[key]
            for key in (
                "HOME",
                "PATH",
                "TMPDIR",
                "TEMP",
                "TMP",
                "APPDATA",
                "LOCALAPPDATA",
                "USERPROFILE",
                "SYSTEMROOT",
                "WINDIR",
                "COMSPEC",
                "PATHEXT",
                "XDG_DATA_HOME",
                "LANG",
            )
            if key in os.environ
        }
        environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        if not getattr(sys, "frozen", False):
            environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE if capture_stdout else subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "env": environment,
            "cwd": Path(__file__).resolve().parents[2],
            "close_fds": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen(command, **popen_kwargs)

    def _service(self, workspace: Path):
        from dataforge_workbench.multiworker.service import MultiworkerService

        state_path, artifact_path = self._workspace_paths(workspace)
        return MultiworkerService(
            workspace, state_db=state_path, artifact_root=artifact_path
        )

    def _job_status(self, workspace: Path, job_id: str) -> dict[str, Any]:
        from dataforge_workbench.desktop.errors import ProtocolFault

        self._require_workspace(workspace)
        try:
            with self._service(workspace) as service:
                result = service.desktop_job_detail(job_id)
        except Exception as exc:  # noqa: BLE001 - expose only registered safe errors.
            code = getattr(exc, "diagnostic_code", None)
            raise ProtocolFault(code if isinstance(code, str) and code in {"DF021", "DF026", "DF027"} else "DF021") from None
        active = self._worker_is_active(workspace, job_id)
        state = result["state"]
        result["can_cancel"] = state in {"QUEUED", "RUNNING"}
        result["can_resume"] = state in {"QUEUED", "RUNNING", "CANCELLING"} and not active
        result["can_retry"] = result["metrics"].get("task_retryable", 0) > 0 and not active
        return result

    def _recent_jobs(self, workspace: Path) -> list[dict[str, Any]]:
        from dataforge_workbench.desktop.errors import ProtocolFault

        self._require_workspace(workspace)
        try:
            with self._service(workspace) as service:
                jobs = service.desktop_recent_jobs(limit=20)
        except Exception:  # noqa: BLE001 - redact internal state and filesystem details at IPC.
            raise ProtocolFault("DF027") from None
        for job in jobs:
            active = self._worker_is_active(workspace, job["job_id"])
            job["can_cancel"] = job["state"] in {"QUEUED", "RUNNING"}
            job["can_resume"] = job["state"] in {"QUEUED", "RUNNING", "CANCELLING"} and not active
            job["can_retry"] = job["metrics"].get("task_retryable", 0) > 0 and not active
        return jobs

    def _worker_is_active(self, workspace: Path, job_id: str) -> bool:
        worker_key = (str(workspace.resolve()), job_id)
        with self._worker_lock:
            worker = self._workers.get(worker_key)
            return worker is not None and worker.is_alive()

    def _cancel_job(self, workspace: Path, job_id: str) -> dict[str, Any]:
        from dataforge_workbench.desktop.errors import ProtocolFault
        from dataforge_workbench.multiworker.repository import MultiworkerError

        self._require_workspace(workspace)
        try:
            with self._service(workspace) as service:
                service.status(job_id)
                service.cancel(job_id)
            return self._job_status(workspace, job_id)
        except MultiworkerError as exc:
            raise ProtocolFault(exc.diagnostic_code) from None
        except ProtocolFault:
            raise
        except Exception:  # noqa: BLE001 - redact internal state and filesystem details at IPC.
            raise ProtocolFault("DF021") from None

    def _resume_job(self, workspace: Path, job_id: str) -> dict[str, Any]:
        from dataforge_workbench.desktop.errors import ProtocolFault

        current = self._job_status(workspace, job_id)
        if self._worker_is_active(workspace, job_id):
            return current
        if current["state"] not in {"QUEUED", "RUNNING", "CANCELLING"}:
            raise ProtocolFault("DF021")
        try:
            with self._service(workspace) as service:
                service.recover_interrupted(job_id)
            recovered = self._job_status(workspace, job_id)
            if recovered["state"] == "CANCELLED":
                return recovered
            self._start_worker(workspace, job_id)
            return self._job_status(workspace, job_id)
        except ProtocolFault:
            raise
        except Exception:  # noqa: BLE001 - redact internal recovery details at IPC.
            raise ProtocolFault("DF027") from None

    def _retry_job(self, workspace: Path, job_id: str) -> dict[str, Any]:
        from dataforge_workbench.desktop.errors import ProtocolFault

        current = self._job_status(workspace, job_id)
        if current["metrics"].get("task_retryable", 0) <= 0:
            raise ProtocolFault("DF021")
        self._start_worker(workspace, job_id)
        return self._job_status(workspace, job_id)
