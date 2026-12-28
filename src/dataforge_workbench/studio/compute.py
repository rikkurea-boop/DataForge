"""Unified ComputeBackend protocol, registry, and built-in Colab/Local backends."""

from __future__ import annotations

import ast
import contextlib
import inspect
import json
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from dataforge_workbench.security.paths import atomic_write_bytes

from .colab import (
    DEFAULT_COLAB_SPECS,
    GPU_FALLBACK_ORDER,
    ColabApiClient,
    ColabStreamingUnavailableError,
    ColabTokenStore,
    _is_runtime_disconnect,
    _is_transient_runtime_error,
    _redact_colab_output,
    build_colab_fallback_candidates,
    redact_colab_sensitive_text,
    to_colab_runtime_key,
)
from .local import StudioRunCancelled, probe_local_compute, terminate_local_process_tree
from .models import (
    DEFAULT_COLAB_FALLBACK_ORDER,
    ColabConfig,
    ColabFallbackState,
    StudioError,
    normalize_colab_fallback_order,
    utc_now_iso,
    validate_checkpoint_path,
)
from .resume_contract import verify_colab_fallback_resume
from .telemetry import (
    DATAFORGE_EVENT_PREFIX,
    EXPORT_DIRECT_DOWNLOAD_CAP_BYTES,
    EXPORT_STREAM_DOWNLOAD_CAP_BYTES,
    LARGE_ARTIFACT_GUIDANCE_THRESHOLD_BYTES,
    MAX_LIVE_TELEMETRY_EVENTS,
    build_large_artifact_guidance,
    consume_dataforge_event_lines,
    extract_emitted_artifact_targets,
    format_dataforge_event,
    parse_dataforge_events,
    to_jupyter_contents_path,
)

__all__ = [
    "DATAFORGE_EVENT_PREFIX",
    "EXPORT_DIRECT_DOWNLOAD_CAP_BYTES",
    "EXPORT_STREAM_DOWNLOAD_CAP_BYTES",
    "GPU_FALLBACK_ORDER",
    "LARGE_ARTIFACT_GUIDANCE_THRESHOLD_BYTES",
    "MAX_LIVE_TELEMETRY_EVENTS",
    "ColabComputeBackend",
    "ComputeBackend",
    "ComputeBackendRegistry",
    "ComputeLaunchRequest",
    "ComputeRunHandle",
    "LocalComputeBackend",
    "LocalMlxComputeBackend",
    "build_large_artifact_guidance",
    "consume_dataforge_event_lines",
    "extract_emitted_artifact_targets",
    "format_dataforge_event",
    "parse_dataforge_events",
    "to_jupyter_contents_path",
]


_DEFAULT_REQUEST_FALLBACK_ORDER = (*DEFAULT_COLAB_FALLBACK_ORDER,)


def _sample_progress_events(
    events: list[dict[str, Any]],
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Bound persisted progress events while always preserving first and final updates."""
    if len(events) <= limit:
        return list(events)
    if limit <= 1:
        return [events[-1]]
    indices = [0]
    step = (len(events) - 1) / (limit - 1)
    for slot in range(1, limit - 1):
        indices.append(round(slot * step))
    indices.append(len(events) - 1)
    return [events[idx] for idx in dict.fromkeys(indices)]


@dataclass(frozen=True)
class ComputeLaunchRequest:
    """Normalized execution payload passed to any registered ``ComputeBackend``."""

    script: str
    uploads: tuple[tuple[str, bytes | Path], ...] = ()
    job_tag: str = "studio_job"
    download_dir: Path | None = None
    runtime_spec: str = ""
    on_stage: Callable[[str], None] | None = None
    on_event: Callable[[dict[str, Any]], None] | None = None
    cancel_event: threading.Event | None = None
    on_process_start: Callable[[Any], None] | None = None
    allow_gpu_fallback: bool = False
    extra: Mapping[str, Any] = field(default_factory=dict)
    colab_gpu_fallback_order: tuple[str, ...] = _DEFAULT_REQUEST_FALLBACK_ORDER
    resume_from_checkpoint: str | None = None
    strict_resume_on_fallback: bool = False
    readonly_mount_dirs: tuple[Path, ...] = ()
    bundle_manifest_path: Path | None = None
    allow_network: bool = True


@dataclass
class ComputeRunHandle:
    """Active run tracking handle supporting cooperative backend cancellation."""

    run_id: str
    backend_name: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    proc: Any = None
    cancel_callback: Callable[[], None] | None = None
    worker: threading.Thread | None = None


@runtime_checkable
class ComputeBackend(Protocol):
    """Common interface implemented by Studio compute backends (local, Colab, MLX, SSH)."""

    name: str

    def probe(self) -> dict[str, Any]:
        """Return backend readiness and hardware/credential capabilities."""
        ...

    def launch(self, request: ComputeLaunchRequest) -> dict[str, Any]:
        """Execute ``request`` on the backend and return events/downloaded artifacts."""
        ...

    def cancel(self, handle: ComputeRunHandle) -> bool:
        """Request cooperative/process-level cancellation for an active run handle."""
        ...


class ComputeBackendRegistry:
    """Registry mapping execution_mode names to concrete ``ComputeBackend`` instances."""

    def __init__(self) -> None:
        self._backends: dict[str, ComputeBackend] = {}

    def register(self, backend: ComputeBackend) -> None:
        name = str(getattr(backend, "name", "") or "").strip()
        if not name:
            raise StudioError("DF618", "ComputeBackend must define a non-empty name")
        self._backends[name] = backend

    def get(self, mode: str) -> ComputeBackend:
        backend = self._backends.get(mode)
        if backend is None:
            raise StudioError("DF618", f"Unsupported compute backend: {mode}")
        return backend

    def has(self, mode: str) -> bool:
        return mode in self._backends

    def modes(self) -> tuple[str, ...]:
        return tuple(self._backends.keys())


class LocalComputeBackend:
    """Compute backend executing scripts in an isolated local Python subprocess."""

    name: str = "local"

    def __init__(
        self,
        *,
        workspace: Path,
        studio_dir: Path,
        get_config: Callable[[], ColabConfig],
        runner_getter: Callable[[], Callable[..., dict[str, Any]]],
    ) -> None:
        self._workspace = workspace
        self._studio_dir = studio_dir
        self._get_config = get_config
        self._runner_getter = runner_getter

    def probe(self, *, python_executable: str = "") -> dict[str, Any]:
        cfg = self._get_config()
        target_py = str(python_executable or "").strip() or cfg.local_python
        report = probe_local_compute(target_py)
        return {
            **report,
            "configured_local_python": cfg.local_python,
            "configured_local_device": cfg.local_device,
            "execution_mode": cfg.execution_mode,
        }

    def _launch_with_options(
        self,
        request: ComputeLaunchRequest,
        *,
        device_preference: str,
        execution_mode: str,
    ) -> dict[str, Any]:
        cfg = self._get_config()
        runner = self._runner_getter()
        work_dir = self._studio_dir / "local_work" / request.job_tag
        kwargs: dict[str, Any] = {
            "script": request.script,
            "work_dir": work_dir,
            "uploads": request.uploads,
            "python_executable": cfg.local_python,
            "job_tag": request.job_tag,
            "device_preference": device_preference,
            "download_dir": request.download_dir,
            "on_stage": request.on_stage,
            "on_event": request.on_event,
        }
        try:
            params = inspect.signature(runner).parameters
            accepts_var_kw = any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            if accepts_var_kw or "execution_mode" in params:
                kwargs["execution_mode"] = execution_mode
            if request.cancel_event is not None and (accepts_var_kw or "cancel_event" in params):
                kwargs["cancel_event"] = request.cancel_event
            if request.on_process_start is not None and (accepts_var_kw or "on_process_start" in params):
                kwargs["on_process_start"] = request.on_process_start
            if accepts_var_kw or "workspace_dir" in params:
                kwargs["workspace_dir"] = self._workspace
            if request.readonly_mount_dirs and (accepts_var_kw or "readonly_mount_dirs" in params):
                kwargs["readonly_mount_dirs"] = request.readonly_mount_dirs
            if not request.allow_network and (accepts_var_kw or "allow_network" in params):
                kwargs["allow_network"] = request.allow_network
        except (TypeError, ValueError):
            pass
        return runner(**kwargs)

    def launch(self, request: ComputeLaunchRequest) -> dict[str, Any]:
        cfg = self._get_config()
        return self._launch_with_options(
            request,
            device_preference=cfg.local_device,
            execution_mode="local",
        )

    def cancel(self, handle: ComputeRunHandle) -> bool:
        handle.cancel_event.set()
        if handle.proc is not None:
            terminate_local_process_tree(handle.proc)
        if handle.cancel_callback is not None:
            handle.cancel_callback()
        return True


class LocalMlxComputeBackend(LocalComputeBackend):
    """Compute backend executing Apple Silicon MLX scripts in a sandboxed local Python subprocess."""

    name: str = "local_mlx"

    def probe(self, *, python_executable: str = "") -> dict[str, Any]:
        report = super().probe(python_executable=python_executable)
        return {**report, "backend": self.name}

    def launch(self, request: ComputeLaunchRequest) -> dict[str, Any]:
        result = self._launch_with_options(
            request,
            device_preference="mps",
            execution_mode="local_mlx",
        )
        normalized = dict(result)
        if not normalized.get("resolved_runtime_spec"):
            normalized["resolved_runtime_spec"] = "local_mlx"
        if "local_compute" not in normalized:
            normalized["local_compute"] = True
        return normalized


class _ColabRuntimeDisconnected(StudioError):
    """Retryable loss of a Colab runtime during execution."""


def _with_fallback_checkpoint(script: str, checkpoint: str, *, strict_resume: bool = False) -> str:
    """Update the generated training config while keeping the path as JSON data."""
    try:
        assignments = ast.parse(script).body
    except SyntaxError:
        return script
    for node in assignments:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "CONFIG"):
            continue
        call = node.value
        if not (isinstance(call, ast.Call) and ast.unparse(call.func) == "json.loads"
                and len(call.args) == 1 and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[0].value, str)):
            continue
        try:
            config = json.loads(call.args[0].value)
        except ValueError:
            continue
        if isinstance(config, dict) and "resume_from_checkpoint" in config:
            config["fallback_resume_checkpoint"] = checkpoint
            if strict_resume:
                config["strict_resume"] = True
            lines = script.splitlines(keepends=True)
            lines[node.lineno - 1:node.end_lineno] = [f"CONFIG = json.loads({json.dumps(config)!r})\n"]
            return "".join(lines)
    return script


class ColabComputeBackend:
    """Compute backend orchestrating ephemeral BYO-account Google Colab GPU runtimes."""

    name: str = "colab_api"

    def __init__(
        self,
        *,
        get_config: Callable[[], ColabConfig],
        token_store: ColabTokenStore,
        client_factory_getter: Callable[[], Callable[[str], ColabApiClient]],
        save_runtime: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self._get_config = get_config
        self._token_store = token_store
        self._client_factory_getter = client_factory_getter
        self._save_runtime = save_runtime

    def probe(self) -> dict[str, Any]:
        cfg = self._get_config()
        return {
            "backend": self.name,
            "default_spec": cfg.default_spec,
            "allow_gpu_fallback": cfg.allow_gpu_fallback,
            "token": self._token_store.redacted_status(),
            "specs_count": len(DEFAULT_COLAB_SPECS),
        }

    @staticmethod
    def _check_cancelled(request: ComputeLaunchRequest) -> None:
        if request.cancel_event is not None and request.cancel_event.is_set():
            raise StudioRunCancelled("Cancelled by user")

    def launch(self, request: ComputeLaunchRequest) -> dict[str, Any]:
        try:
            return _redact_colab_output(self._launch(request))
        except StudioError as exc:
            raise type(exc)(exc.code, redact_colab_sensitive_text(exc.message)) from None
        except Exception as exc:
            clean = redact_colab_sensitive_text(str(exc))
            if clean != str(exc):
                if isinstance(exc, OSError):
                    raise OSError(clean) from None
                raise StudioError("DF099", clean) from None
            raise

    def _launch(self, request: ComputeLaunchRequest) -> dict[str, Any]:
        self._check_cancelled(request)
        cfg = self._get_config()
        token = str(request.extra.get("token") or "")
        if not token:
            token = self._token_store.ensure_fresh_access_token(client_id=cfg.client_id)
        spec_id = request.runtime_spec or cfg.default_spec
        primary_key = to_colab_runtime_key(spec_id)
        allow_fallback = request.allow_gpu_fallback and primary_key["variant"] == "VARIANT_GPU"
        # The dataclass's shared default lets existing callers inherit the workspace setting.
        order = request.colab_gpu_fallback_order
        if not order or order is _DEFAULT_REQUEST_FALLBACK_ORDER:
            order = cfg.colab_gpu_fallback_order
        order = normalize_colab_fallback_order(order)

        explicit_checkpoint = request.resume_from_checkpoint
        if explicit_checkpoint is not None:
            validate_checkpoint_path(explicit_checkpoint)
            if not explicit_checkpoint.strip():
                explicit_checkpoint = None
        resumed_checkpoint = None
        latest_checkpoint = None

        def track_checkpoint(event: Mapping[str, Any]) -> None:
            nonlocal latest_checkpoint, resumed_checkpoint
            stage = event.get("stage")
            if stage in ("checkpoint", "checkpoint_resumed"):
                path = event.get("checkpoint_path") or event.get("path") or event.get("checkpoint")
                if (
                    isinstance(path, str) and path.strip() and "[REDACTED" not in path
                    and redact_colab_sensitive_text(path) == path
                ):
                    with contextlib.suppress(StudioError):
                        validate_checkpoint_path(path)
                        if stage == "checkpoint_resumed":
                            resumed_checkpoint = path
                        else:
                            latest_checkpoint = path

        def on_event(event: dict[str, Any]) -> None:
            track_checkpoint(event)
            if request.on_event is not None:
                request.on_event(_redact_colab_output(event))

        client = self._client_factory_getter()(token)
        eligible_specs = None
        self._check_cancelled(request)
        if allow_fallback and hasattr(client, "list_runtime_specs"):
            with contextlib.suppress(StudioError):
                eligible_specs = client.list_runtime_specs()
        candidates = (
            build_colab_fallback_candidates(spec_id, fallback_order=order, eligible_specs=eligible_specs)
            if allow_fallback else [spec_id]
        )
        # One allocation per candidate lets the backend observe and cancel each transition.
        create_kwargs: dict[str, Any] = {"fallback_specs": None}
        if allow_fallback and isinstance(client, ColabApiClient):
            create_kwargs["max_retries"] = 0
        attempted: list[str] = []
        fallback_events: list[dict[str, Any]] = []
        reason = ""
        attempt_request = request
        for index, candidate in enumerate(candidates):
            self._check_cancelled(request)
            if request.on_stage is not None:
                request.on_stage("allocating_gpu")
            self._check_cancelled(request)
            attempted.append(candidate)
            has_next = index + 1 < len(candidates)
            try:
                runtime = client.create_runtime(to_colab_runtime_key(candidate), **create_kwargs)
            except StudioError as exc:
                self._check_cancelled(request)
                reason = redact_colab_sensitive_text(exc.message)
                if not _is_transient_runtime_error(exc.message):
                    raise
                if not has_next:
                    if not request.allow_gpu_fallback:
                        reason += " — Enable Auto GPU fallback or select another eligible GPU (e.g. gpu_t4_highmem, gpu_l4)."
                    raise StudioError(exc.code, reason) from None
                active_spec = candidate
            else:
                active_spec = str(runtime.get("_resolved_spec_id") or candidate)
                resumed_checkpoint = None
                try:
                    result = self._run_on_runtime(
                        attempt_request, client=client, token=token, runtime=runtime,
                        resolved_spec_id=active_spec, on_event=on_event,
                    )
                except _ColabRuntimeDisconnected as exc:
                    self._check_cancelled(request)
                    if not has_next:
                        raise StudioError(exc.code, exc.message) from None
                    reason = exc.message
                    if latest_checkpoint is not None:
                        attempt_request = replace(
                            request,
                            script=_with_fallback_checkpoint(
                                request.script,
                                latest_checkpoint,
                                strict_resume=request.strict_resume_on_fallback,
                            ),
                        )
                else:
                    for event in result.get("events") or ():
                        if isinstance(event, Mapping):
                            track_checkpoint(event)
                    result["fallback_state"] = ColabFallbackState(
                        requested_spec=spec_id,
                        active_spec=active_spec,
                        fallback_order=order,
                        attempted_specs=tuple(attempted),
                        fallback_triggered=bool(fallback_events),
                        reason=reason,
                        resumed_checkpoint=resumed_checkpoint or (explicit_checkpoint if fallback_events else None),
                        last_checkpoint=latest_checkpoint,
                    ).to_dict()
                    if fallback_events:
                        result["events"] = [*fallback_events, *(result.get("events") or ())]
                    if request.strict_resume_on_fallback:
                        verify_colab_fallback_resume(
                            result["fallback_state"],
                            require_resume_when_checkpoint_seen=True,
                        )
                    return result

            self._check_cancelled(request)
            event = {
                "stage": "gpu_fallback",
                "from_spec": active_spec,
                "to_spec": candidates[index + 1],
                "reason": reason,
                "resumed_checkpoint": resumed_checkpoint,
                "last_checkpoint": latest_checkpoint,
            }
            fallback_events.append(event)
            on_event(event)
        raise StudioError("DF099", "No Colab GPU candidates available")

    def _run_on_runtime(
        self,
        request: ComputeLaunchRequest,
        *,
        client: ColabApiClient,
        token: str,
        runtime: Mapping[str, Any],
        resolved_spec_id: str,
        on_event: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        if "max_direct_download_bytes" in request.extra:
            raw_cap = request.extra.get("max_direct_download_bytes")
            max_direct_bytes = (
                raw_cap
                if (isinstance(raw_cap, int) and not isinstance(raw_cap, bool)) or raw_cap is None
                else EXPORT_DIRECT_DOWNLOAD_CAP_BYTES
            )
        else:
            max_direct_bytes = None
        raw_stream_cap = request.extra.get("max_stream_download_bytes", EXPORT_STREAM_DOWNLOAD_CAP_BYTES)
        max_stream_bytes = (
            raw_stream_cap
            if (isinstance(raw_stream_cap, int) and not isinstance(raw_stream_cap, bool)) or raw_stream_cap is None
            else EXPORT_STREAM_DOWNLOAD_CAP_BYTES
        )
        raw_fallback_cap = request.extra.get("max_direct_fallback_bytes", EXPORT_DIRECT_DOWNLOAD_CAP_BYTES)
        max_direct_fallback_bytes = (
            raw_fallback_cap
            if isinstance(raw_fallback_cap, int) and not isinstance(raw_fallback_cap, bool)
            else EXPORT_DIRECT_DOWNLOAD_CAP_BYTES
        )
        raw_chunk = request.extra.get("download_chunk_bytes")
        download_chunk_bytes = (
            raw_chunk
            if isinstance(raw_chunk, int) and not isinstance(raw_chunk, bool) and raw_chunk > 0
            else None
        )
        runtime_name = str(runtime.get("name") or "")
        connection_info = runtime.get("connectionInfo")

        had_error = False
        preserve_runtime = False
        try:
            self._check_cancelled(request)
            if not isinstance(connection_info, Mapping):
                raise StudioError("DF099", "Colab runtime missing connectionInfo")
            base_url = str(connection_info.get("url") or connection_info.get("baseUrl") or "").lower()
            in_colab = "colab.dev" in base_url
            if request.on_stage is not None:
                request.on_stage("uploading_dataset")
            for remote_name, content in request.uploads:
                self._check_cancelled(request)
                target_path = to_jupyter_contents_path(remote_name, in_colab=in_colab)
                client.upload_file_to_jupyter(connection_info, target_path, content)
            if request.on_stage is not None:
                request.on_stage("running_training")
            self._check_cancelled(request)
            execution_done = threading.Event()

            def interrupt_on_cancel() -> None:
                while not execution_done.wait(0.1):
                    if request.cancel_event is not None and request.cancel_event.is_set():
                        with contextlib.suppress(Exception):
                            client.interrupt_jupyter(connection_info)

            watcher = threading.Thread(target=interrupt_on_cancel, daemon=True)
            if request.cancel_event is not None:
                watcher.start()
            try:
                res = client.execute_code_on_jupyter(
                    connection_info, request.script, job_tag=request.job_tag, on_event=on_event,
                )
            except StudioError as exc:
                self._check_cancelled(request)
                if _is_runtime_disconnect(exc.message):
                    reason = redact_colab_sensitive_text(exc.message)
                    raise _ColabRuntimeDisconnected(exc.code, reason) from None
                raise
            except ConnectionError as exc:
                self._check_cancelled(request)
                reason = redact_colab_sensitive_text(f"Colab runtime connection lost: {exc}")
                raise _ColabRuntimeDisconnected("DF099", reason) from None
            finally:
                execution_done.set()
                if watcher.ident is not None:
                    watcher.join(timeout=1)
            self._check_cancelled(request)
            retrieval_error: Exception | None = None
            downloaded: dict[str, str] = {}
            download_metadata: dict[str, dict[str, Any]] = {}
            persisted_dl_events: list[dict[str, Any]] = []
            if request.download_dir is not None:
                events = res.get("events") or ()
                targets, target_meta = extract_emitted_artifact_targets(
                    events,
                    max_direct_bytes=max_direct_bytes,
                    max_stream_bytes=max_stream_bytes,
                )
                if target_meta.get("download_skipped_reason"):
                    res["download_skipped_reason"] = target_meta["download_skipped_reason"]
                if target_meta.get("remote_artifact_path"):
                    res["remote_artifact_path"] = target_meta["remote_artifact_path"]
                if target_meta.get("large_artifact_guidance"):
                    res["large_artifact_guidance"] = target_meta["large_artifact_guidance"]

                artifact_meta_map = target_meta.get("artifact_metadata") or {}
                if targets:
                    if request.on_stage is not None:
                        if target_meta.get("has_training_completed"):
                            request.on_stage("downloading_adapter")
                        else:
                            request.on_stage("downloading_artifacts")
                    request.download_dir.mkdir(parents=True, exist_ok=True)
                    for local_key, remote_p in targets:
                        self._check_cancelled(request)
                        safe_name = Path(remote_p).name
                        if not safe_name or safe_name in {".", ".."}:
                            raise StudioError("DF618", f"Invalid emitted artifact filename: {remote_p}")
                        local_path = request.download_dir / safe_name
                        jpath = to_jupyter_contents_path(remote_p, in_colab=in_colab)
                        ameta = artifact_meta_map.get(local_key) if isinstance(artifact_meta_map, Mapping) else None
                        expected_sha = ameta.get("sha256") if isinstance(ameta, Mapping) else None
                        declared_size = ameta.get("size_bytes") if isinstance(ameta, Mapping) else None
                        use_streaming = (
                            local_key == "exported_model_path"
                            or expected_sha is not None
                            or (
                                isinstance(declared_size, int)
                                and not isinstance(declared_size, bool)
                                and declared_size > max_direct_fallback_bytes
                            )
                        )
                        try:
                            if (
                                use_streaming and not hasattr(client, "download_file_to_path")
                                and isinstance(declared_size, int) and declared_size > max_direct_fallback_bytes
                            ):
                                res["download_skipped_reason"] = "streaming_endpoint_unavailable_for_large_artifact"
                                res["remote_artifact_path"] = remote_p
                                res["large_artifact_guidance"] = build_large_artifact_guidance(
                                    remote_p, size_bytes=declared_size,
                                    reason=res["download_skipped_reason"],
                                )
                                continue
                            if use_streaming and hasattr(client, "download_file_to_path"):
                                allow_fallback = not (
                                    isinstance(declared_size, int)
                                    and not isinstance(declared_size, bool)
                                    and declared_size > max_direct_fallback_bytes
                                )
                                artifact_dl_events: list[dict[str, Any]] = []

                                def _on_dl_progress(
                                    ev: dict[str, Any],
                                    bucket: list[dict[str, Any]] = artifact_dl_events,
                                ) -> None:
                                    bucket.append(ev)
                                    on_event(ev)

                                dl_kwargs: dict[str, Any] = {
                                    "expected_sha256": expected_sha,
                                    "allow_contents_fallback": allow_fallback,
                                    "on_progress": _on_dl_progress,
                                    "cancel_event": request.cancel_event,
                                }
                                if download_chunk_bytes is not None:
                                    dl_kwargs["chunk_size"] = download_chunk_bytes
                                try:
                                    dl_info = client.download_file_to_path(
                                        connection_info,
                                        jpath,
                                        local_path,
                                        **dl_kwargs,
                                    )
                                except ColabStreamingUnavailableError:
                                    res["download_skipped_reason"] = "streaming_endpoint_unavailable_for_large_artifact"
                                    res["remote_artifact_path"] = remote_p
                                    res["large_artifact_guidance"] = build_large_artifact_guidance(
                                        remote_p,
                                        size_bytes=declared_size if isinstance(declared_size, int) else None,
                                        reason="streaming_endpoint_unavailable_for_large_artifact",
                                    )
                                    continue
                                downloaded[local_key] = str(dl_info["path"])
                                download_metadata[local_key] = dict(dl_info)
                                persisted_dl_events.extend(_sample_progress_events(artifact_dl_events))
                            else:
                                raw_bytes = client.download_file_from_jupyter(connection_info, jpath)
                                atomic_write_bytes(local_path, raw_bytes)
                                downloaded[local_key] = str(local_path)
                        except StudioRunCancelled:
                            raise
                        except (StudioError, OSError) as exc:
                            retrieval_error = exc
                            res["download_skipped_reason"] = "artifact_retrieval_failed"
                            res["remote_artifact_path"] = remote_p
                            res["large_artifact_guidance"] = build_large_artifact_guidance(
                                remote_p, size_bytes=declared_size if isinstance(declared_size, int) else None,
                                reason="artifact_retrieval_failed",
                            )
                if persisted_dl_events:
                    merged_events = [*list(events), *persisted_dl_events]
                    if len(merged_events) > MAX_LIVE_TELEMETRY_EVENTS:
                        del merged_events[:-MAX_LIVE_TELEMETRY_EVENTS]
                    res["events"] = merged_events
            if download_metadata:
                res["download_metadata"] = download_metadata
            if downloaded:
                res["downloaded_artifacts"] = downloaded
            res["resolved_runtime_spec"] = resolved_spec_id
            self._check_cancelled(request)
            if res.get("download_skipped_reason"):
                res["runtime_name"] = runtime_name
                res["runtime_preserved"] = True
                if self._save_runtime is None:
                    raise StudioError("DF099", "Cannot preserve Colab runtime without durable runtime storage")
                now = utc_now_iso()
                self._save_runtime({
                    "runtime_name": runtime_name, "spec_id": resolved_spec_id,
                    "started_at": now, "last_used_at": now,
                    "connection_info": dict(connection_info),
                })
                preserve_runtime = True
            res["gpu_auto_shutdown"] = not preserve_runtime
            if retrieval_error is not None:
                raise retrieval_error
            return res
        except Exception:
            had_error = True
            raise
        finally:
            if runtime_name and not preserve_runtime:
                self.release_runtime(
                    client=client,
                    token=token,
                    runtime_name=runtime_name,
                    suppress_errors=had_error,
                )

    def release_runtime(
        self,
        *,
        client: ColabApiClient,
        token: str,
        runtime_name: str,
        suppress_errors: bool,
        verify: bool | None = None,
    ) -> bool:
        """Verify deletion when supported, retrying once for asynchronous teardown."""
        def delete_and_check(active: ColabApiClient) -> bool:
            try:
                active.delete_runtime(runtime_name)
            except StudioError as exc:
                if not exc.message.startswith("Colab HTTP 404 "):
                    raise
            should_verify = getattr(active, "verify_runtime_release", True) if verify is None else verify
            if not should_verify or not hasattr(active, "list_runtimes"):
                return True
            return all(item.get("name") != runtime_name for item in active.list_runtimes())

        try:
            for attempt in range(2):
                if attempt:
                    time.sleep(1.0)
                try:
                    released = delete_and_check(client)
                except (StudioError, OSError):
                    fresh_token = self._token_store.ensure_fresh_access_token(
                        client_id=self._get_config().client_id, within_seconds=4000,
                    )
                    if not fresh_token or fresh_token == token:
                        raise
                    token = fresh_token
                    client = self._client_factory_getter()(token)
                    released = delete_and_check(client)
                if released:
                    return True
            raise StudioError("DF099", f"Colab runtime still listed after two deletes: {runtime_name}")
        except (StudioError, OSError):
            if not suppress_errors:
                raise
            return False

    def release_all_runtimes(self, client: ColabApiClient, *, token: str = "") -> dict[str, bool]:
        """Explicit account-wide cleanup. Return verified outcomes for the initial snapshot."""
        names = dict.fromkeys(str(row["name"]) for row in client.list_runtimes() if row.get("name"))
        return {
            name: self.release_runtime(client=client, token=token, runtime_name=name, suppress_errors=True, verify=True)
            for name in names
        }

    def cancel(self, handle: ComputeRunHandle) -> bool:
        handle.cancel_event.set()
        if handle.cancel_callback is not None:
            handle.cancel_callback()
        return True
