from __future__ import annotations

import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from dataforge_workbench.security.sandbox import (
    SandboxPolicy,
    prepare_sandboxed_command,
    sanitized_subprocess_env,
    spawn_sandboxed_process,
)

from .models import PLUGIN_API_VERSION, PLUGIN_PROTOCOL, PluginError
from .protocol import (
    ASYNC_JOB_OPERATIONS,
    encode_frame,
    normalize_health_result,
    normalize_job_result,
    read_frame,
    validate_envelope,
    validate_secret_handles,
)
from .registry import PluginRegistry

_OPERATIONS = frozenset({
    "health", "capabilities", "inspect_source", "acquire", "extract", "process",
}) | ASYNC_JOB_OPERATIONS
_NETWORK_OPERATIONS = frozenset({"inspect_source", "acquire"})
_MAX_OPERATION_TIMEOUT = 900.0
PLUGIN_INVOCATION_PHASES = frozenset({
    "INPUT_VALIDATION", "MANIFEST_VALIDATION", "HEALTH_CHECK", "TIMEOUT_VALIDATION",
    "REGISTRY_VERIFICATION", "CHILD_SPAWN", "STARTUP_HANDSHAKE", "REQUEST_SEND",
    "RESPONSE_WAIT", "SHUTDOWN", "TEARDOWN", "HEALTH_RESPONSE_VALIDATION", "COMPLETE",
})
PLUGIN_PROTOCOL_STAGES = frozenset({
    "MANIFEST_VALIDATION", "REGISTRY_VERIFICATION", "CHILD_SPAWN",
    "READY_REQUEST_WRITE", "READY_RESPONSE_READ", "READY_RESPONSE_VALIDATE",
    "HEALTH_REQUEST_WRITE", "HEALTH_RESPONSE_READ", "HEALTH_RESPONSE_VALIDATE",
    "OPERATION_REQUEST_WRITE", "OPERATION_RESPONSE_READ", "OPERATION_RESPONSE_VALIDATE",
    "STDIN_EOF", "STDOUT_DRAIN", "CHILD_REAP",
})
PLUGIN_FAILURE_CATEGORIES = frozenset({
    "SPAWN_FAILED", "BOOTSTRAP_FAILED", "HEALTH_REQUEST_WRITE_FAILED",
    "HEALTH_RESPONSE_READ_FAILED", "CHILD_EXITED", "RESPONSE_INVALID", "HEALTH_FAILED",
    "TIMEOUT", "OUTPUT_LIMIT", "IO_FAILURE", "OTHER_INTERNAL",
})
PLUGIN_OPERATION_PHASES = frozenset({
    "SPAWN", "REQUEST_WRITE", "RESPONSE_READ", "RESPONSE_VALIDATE",
    "OPERATION_COMPLETE", "TEARDOWN", "REAP",
})
PLUGIN_TEARDOWN_OUTCOMES = frozenset({
    "CLEAN_EXIT", "PEER_ALREADY_EXITED_CLEANLY", "PEER_EXITED_NONZERO",
    "PEER_CLOSED_DURING_EOF", "FORCED_REAP",
})
PLUGIN_TIMEOUT_STAGES = frozenset({
    "HANDSHAKE_WRITE", "HANDSHAKE_READ", "REQUEST_WRITE", "RESPONSE_READ",
    "STDIN_CLOSE", "STDOUT_DRAIN", "STDERR_DRAIN", "WAIT", "TERM", "KILL", "REAP",
})
PLUGIN_FAILURE_CLASSES = frozenset({
    "TIMEOUT", "PROTOCOL", "CHILD_EXIT", "IO", "OUTPUT_LIMIT", "CANCELLED",
})


class PluginHost:
    def __init__(self, registry: PluginRegistry, *, timeout: float = 30.0) -> None:
        self.registry = registry
        self.timeout = timeout
        self._lock = threading.Lock()
        self._active: dict[str, subprocess.Popen[bytes]] = {}
        self._cancelled: set[str] = set()
        self._invocation_local = threading.local()

    @property
    def invocation_phase(self) -> str:
        phase = getattr(self._invocation_local, "phase", "UNKNOWN")
        return phase if phase in PLUGIN_INVOCATION_PHASES else "UNKNOWN"

    @property
    def invocation_diagnostic(self) -> dict[str, object]:
        exit_code = getattr(self._invocation_local, "child_exit_code", None)
        protocol_stage = getattr(self._invocation_local, "protocol_stage", None)
        error_category = getattr(self._invocation_local, "error_category", None)
        operation_phase = getattr(self._invocation_local, "operation_phase", None)
        teardown = getattr(self._invocation_local, "teardown", None)
        timeout_stage = getattr(self._invocation_local, "timeout_stage", None)
        failure_class = getattr(self._invocation_local, "failure_class", None)
        diagnostic: dict[str, object] = {
            "child_spawn_attempted": getattr(self._invocation_local, "child_spawn_attempted", False) is True,
            "child_exit_code": exit_code if type(exit_code) is int and -255 <= exit_code <= 65535 else None,
            "protocol_stage": protocol_stage if protocol_stage in PLUGIN_PROTOCOL_STAGES else None,
            "error_category": error_category if error_category in PLUGIN_FAILURE_CATEGORIES else None,
            "response_received": getattr(self._invocation_local, "response_received", False) is True,
            "response_valid": getattr(self._invocation_local, "response_valid", False) is True,
            "operation_completed": getattr(self._invocation_local, "operation_completed", False) is True,
            "operation_phase": operation_phase if operation_phase in PLUGIN_OPERATION_PHASES else None,
            "teardown_class": teardown if teardown in PLUGIN_TEARDOWN_OUTCOMES else None,
        }
        if timeout_stage in PLUGIN_TIMEOUT_STAGES:
            diagnostic["timeout_stage"] = timeout_stage
        if failure_class in PLUGIN_FAILURE_CLASSES:
            diagnostic["failure_class"] = failure_class
        return diagnostic

    def _set_invocation_phase(self, phase: str) -> None:
        self._invocation_local.phase = phase

    def _reset_invocation_diagnostic(self, operation: str) -> None:
        self._invocation_local.operation = operation
        self._invocation_local.child_spawn_attempted = False
        self._invocation_local.child_exit_code = None
        self._invocation_local.protocol_stage = None
        self._invocation_local.error_category = None
        self._invocation_local.teardown = None
        self._invocation_local.response_received = False
        self._invocation_local.response_valid = False
        self._invocation_local.operation_completed = False
        self._invocation_local.operation_phase = None
        self._invocation_local.timeout_stage = None
        self._invocation_local.failure_class = None

    def _set_operation_phase(self, phase: str) -> None:
        self._invocation_local.operation_phase = (
            phase if phase in PLUGIN_OPERATION_PHASES else None
        )

    def _set_protocol_stage(self, stage: str) -> None:
        self._invocation_local.protocol_stage = stage if stage in PLUGIN_PROTOCOL_STAGES else None

    def _record_invocation_failure(self, kind: str) -> None:
        operation = getattr(self._invocation_local, "operation", "")
        phase = self.invocation_phase
        stage = getattr(self._invocation_local, "protocol_stage", None)
        exit_code = getattr(self._invocation_local, "child_exit_code", None)
        failure_class = getattr(self._invocation_local, "failure_class", None)
        if failure_class == "TIMEOUT":
            category = "TIMEOUT"
        elif failure_class == "OUTPUT_LIMIT":
            category = "OUTPUT_LIMIT"
        elif failure_class == "IO":
            category = "IO_FAILURE"
        elif failure_class == "CHILD_EXIT":
            category = "CHILD_EXITED"
        elif failure_class == "PROTOCOL":
            category = "RESPONSE_INVALID"
        elif kind == "process_start_failed":
            category = "SPAWN_FAILED"
        elif kind == "process_crashed":
            category = (
                "HEALTH_REQUEST_WRITE_FAILED" if stage == "HEALTH_REQUEST_WRITE" else
                "CHILD_EXITED" if exit_code is not None else
                "BOOTSTRAP_FAILED" if phase == "STARTUP_HANDSHAKE" else "OTHER_INTERNAL"
            )
        elif kind == "timeout" and stage == "HEALTH_RESPONSE_READ":
            category = "HEALTH_RESPONSE_READ_FAILED"
        elif kind == "timeout" and stage == "READY_RESPONSE_READ":
            category = "BOOTSTRAP_FAILED"
        elif kind == "protocol_invalid":
            category = "RESPONSE_INVALID"
        elif kind in {"health_failed", "operation_failed"} and operation == "health":
            category = "HEALTH_FAILED"
        else:
            category = "OTHER_INTERNAL"
        self._invocation_local.error_category = category

    def _reap_after_failure(
        self,
        process: subprocess.Popen[bytes],
        threads: tuple[threading.Thread, ...] = (),
        write_queue: queue.Queue[tuple[dict[str, object] | None, threading.Event]] | None = None,
    ) -> None:
        failure_phase = getattr(self._invocation_local, "operation_phase", None)
        self._set_operation_phase("REAP")
        if write_queue is not None:
            write_queue.put_nowait((None, threading.Event()))
        if (
            getattr(self._invocation_local, "failure_class", None) == "CHILD_EXIT"
            and process.poll() is None
        ):
            try:
                process.wait(timeout=0.5)
            except (subprocess.TimeoutExpired, AttributeError):
                pass
        reaped = self._terminate(process)
        _join_bounded(threads)
        exit_code = process.poll()
        self._invocation_local.child_exit_code = exit_code
        if not reaped:
            self._invocation_local.timeout_stage = "KILL"
            self._invocation_local.failure_class = "TIMEOUT"
            self._invocation_local.error_category = "TIMEOUT"
        if getattr(self._invocation_local, "teardown", None) not in PLUGIN_TEARDOWN_OUTCOMES:
            self._invocation_local.teardown = (
                "FORCED_REAP" if getattr(self._invocation_local, "failure_class", None) == "TIMEOUT"
                else
                "PEER_EXITED_NONZERO" if exit_code not in (None, 0) else
                "PEER_ALREADY_EXITED_CLEANLY" if exit_code == 0 else "FORCED_REAP"
            )
        if getattr(self._invocation_local, "failure_class", None) == "TIMEOUT":
            self._invocation_local.operation_phase = failure_phase

    def health(self, plugin_id: str, *, timeout: float | None = None) -> dict[str, object]:
        try:
            result = self.invoke(plugin_id, "health", {}, timeout=timeout)
        except PluginError as exc:
            self._record_invocation_failure(exc.kind)
            self._mark_failed(plugin_id)
            raise
        except Exception:
            self._record_invocation_failure("internal")
            self._mark_failed(plugin_id)
            raise
        try:
            normalized = normalize_health_result(result)
        except PluginError:
            self._set_invocation_phase("HEALTH_RESPONSE_VALIDATION")
            self._set_protocol_stage("HEALTH_RESPONSE_VALIDATE")
            self._record_invocation_failure("health_failed")
            self._mark_failed(plugin_id)
            raise
        if normalized["state"] == "unhealthy":
            self._set_invocation_phase("HEALTH_RESPONSE_VALIDATION")
            self._set_protocol_stage("HEALTH_RESPONSE_VALIDATE")
            self._record_invocation_failure("health_failed")
            self._mark_failed(plugin_id)
            raise PluginError("health_failed")
        registry_health = "DEGRADED" if normalized["state"] == "degraded" else "READY"
        cap_health = normalized.get("capabilities")
        self.registry.set_health(
            plugin_id,
            registry_health,
            capability_health=cap_health if isinstance(cap_health, dict) else None,
        )
        return normalized

    def cancel(self, plugin_id: str) -> bool:
        with self._lock:
            process = self._active.get(plugin_id)
            if process is None:
                return False
            self._cancelled.add(plugin_id)
            process.terminate()
            return True

    def prepare_job(
        self,
        plugin_id: str,
        spec: dict[str, object],
        *,
        secret_handles: list[dict[str, object]] | list[str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, object]:
        payload = dict(spec)
        if secret_handles is not None:
            payload["secret_handles"] = secret_handles
        return self.invoke(plugin_id, "prepare_job", payload, timeout=timeout)

    def start_job(
        self,
        plugin_id: str,
        job_id: str,
        *,
        spec: dict[str, object] | None = None,
        secret_handles: list[dict[str, object]] | list[str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, object]:
        payload: dict[str, object] = dict(spec) if spec is not None else {}
        payload["job_id"] = job_id
        if secret_handles is not None:
            payload["secret_handles"] = secret_handles
        return self.invoke(plugin_id, "start", payload, timeout=timeout)

    def job_status(
        self,
        plugin_id: str,
        job_id: str,
        *,
        timeout: float | None = None,
    ) -> dict[str, object]:
        return self.invoke(plugin_id, "status", {"job_id": job_id}, timeout=timeout)

    def cancel_job(
        self,
        plugin_id: str,
        job_id: str,
        *,
        timeout: float | None = None,
        fallback_terminate: bool = True,
    ) -> dict[str, object]:
        try:
            return self.invoke(plugin_id, "cancel", {"job_id": job_id}, timeout=timeout)
        except PluginError:
            if fallback_terminate:
                self.cancel(plugin_id)
            raise

    def invoke(
        self,
        plugin_id: str,
        operation: str,
        payload: dict[str, object],
        *,
        timeout: float | None = None,
    ) -> dict[str, object]:
        self._reset_invocation_diagnostic(operation)
        self._set_invocation_phase("INPUT_VALIDATION")
        if not isinstance(payload, dict):
            self._record_invocation_failure("protocol_invalid")
            raise PluginError("protocol_invalid")
        if operation in {"prepare_job", "start"} and "secret_handles" in payload:
            try:
                normalized_handles = validate_secret_handles(payload["secret_handles"])
            except PluginError as exc:
                self._record_invocation_failure(exc.kind)
                raise
            payload = {**payload, "secret_handles": normalized_handles}
        if operation in {"status", "cancel"} or (operation == "start" and "job_id" in payload):
            job_id = payload.get("job_id")
            if not isinstance(job_id, str) or not job_id or "\x00" in job_id:
                self._record_invocation_failure("protocol_invalid")
                raise PluginError("protocol_invalid")
        self._set_invocation_phase("MANIFEST_VALIDATION")
        self._set_protocol_stage("MANIFEST_VALIDATION")
        try:
            manifest = self._manifest(plugin_id, operation, payload)
        except PluginError as exc:
            self._record_invocation_failure(exc.kind)
            raise
        except Exception:
            self._record_invocation_failure("internal")
            raise
        operation_timeout = self.timeout if timeout is None else timeout
        if (
            isinstance(operation_timeout, bool)
            or not isinstance(operation_timeout, (int, float))
            or not 0 < operation_timeout <= _MAX_OPERATION_TIMEOUT
        ):
            self._record_invocation_failure("protocol_invalid")
            raise PluginError("protocol_invalid")
        deadline = time.monotonic() + float(operation_timeout)
        if operation != "health":
            self._set_invocation_phase("HEALTH_CHECK")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._set_timeout("HEALTH_RESPONSE_READ", "HEALTH_RESPONSE_READ", "HEALTH_CHECK")
                raise PluginError("operation_failed")
            self.health(plugin_id, timeout=remaining)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._reset_invocation_diagnostic(operation)
                self._set_timeout("HEALTH_RESPONSE_READ", "HEALTH_RESPONSE_READ", "HEALTH_CHECK")
                raise PluginError("operation_failed")
            self._reset_invocation_diagnostic(operation)
            self._set_invocation_phase("MANIFEST_VALIDATION")
            self._set_protocol_stage("MANIFEST_VALIDATION")
            manifest = self._manifest(plugin_id, operation, payload)
            info = self.registry.info(plugin_id)
            if info.capability_health:
                for cap in _required_capabilities(operation, payload):
                    cap_info = info.capability_health.get(cap)
                    if cap_info is not None and cap_info.get("state") == "unhealthy":
                        self._record_invocation_failure("unavailable")
                        raise PluginError("unavailable")
        request_id = str(uuid4())
        input_messages = (
            {"protocol": PLUGIN_PROTOCOL, "type": "hello", "api_version": PLUGIN_API_VERSION},
            {
                "protocol": PLUGIN_PROTOCOL, "type": "request", "id": request_id,
                "operation": operation, "payload": payload,
            },
        )
        try:
            for message in input_messages:
                encode_frame(message)
        except PluginError:
            self._record_invocation_failure("protocol_invalid")
            raise
        with self._lock:
            if plugin_id in self._active:
                self._record_invocation_failure("unavailable")
                raise PluginError("unavailable")
            self._cancelled.discard(plugin_id)
            try:
                if manifest.runtime_type == "python":
                    self._set_invocation_phase("REGISTRY_VERIFICATION")
                    self._set_protocol_stage("REGISTRY_VERIFICATION")
                    info = self.registry.info(plugin_id)
                    runtime, environment = self.registry.verify_installed_plugin(plugin_id)
                    self._set_invocation_phase("CHILD_SPAWN")
                    self._set_protocol_stage("CHILD_SPAWN")
                    self._set_operation_phase("SPAWN")
                    self._invocation_local.child_spawn_attempted = True
                    process = self._spawn_python(manifest, info, runtime, environment)
                else:
                    self._set_invocation_phase("CHILD_SPAWN")
                    self._set_protocol_stage("CHILD_SPAWN")
                    self._set_operation_phase("SPAWN")
                    self._invocation_local.child_spawn_attempted = True
                    process = self._spawn(manifest.entrypoint)
            except PluginError as exc:
                self._record_invocation_failure(exc.kind)
                raise
            except Exception:
                self._record_invocation_failure("internal")
                raise
            self._active[plugin_id] = process
        frames: queue.Queue[object] = queue.Queue(maxsize=3)
        reader_done = threading.Event()
        stderr_done = threading.Event()
        writer_done = threading.Event()
        reader_failed = threading.Event()
        output_limit = threading.Event()
        writer_failed = threading.Event()
        reader = threading.Thread(
            target=_read_frames_bounded,
            args=(process.stdout, frames, reader_done, reader_failed, output_limit),
            daemon=True,
        )
        stderr = threading.Thread(
            target=_drain_until_eof, args=(process.stderr, stderr_done), daemon=True
        )
        write_queue: queue.Queue[tuple[dict[str, object] | None, threading.Event]] = queue.Queue()
        close_failed = threading.Event()
        writer = threading.Thread(
            target=_write_frames,
            args=(process.stdin, write_queue, writer_done, writer_failed, close_failed, self._send),
            daemon=True,
        )
        threads = (reader, stderr, writer)
        try:
            reader.start()
            stderr.start()
            writer.start()
            self._set_invocation_phase("STARTUP_HANDSHAKE")
            self._set_protocol_stage("READY_REQUEST_WRITE")
            self._set_operation_phase("REQUEST_WRITE")
            self._send_frame_until(
                write_queue, input_messages[0], deadline, plugin_id,
                "HANDSHAKE_WRITE", "READY_REQUEST_WRITE", writer_failed,
            )
            self._set_protocol_stage("READY_RESPONSE_READ")
            self._set_operation_phase("RESPONSE_READ")
            ready = self._next_frame_until(
                frames, process, deadline, plugin_id, reader_done, reader_failed,
                output_limit, writer_failed, "HANDSHAKE_READ",
            )
            self._set_protocol_stage("READY_RESPONSE_VALIDATE")
            self._set_operation_phase("RESPONSE_VALIDATE")
            validate_envelope(ready, "ready")
            if set(ready) != {"protocol", "type", "api_version"} or ready.get("api_version") != manifest.plugin_api:
                raise PluginError("api_incompatible")
            self._set_invocation_phase("REQUEST_SEND")
            self._set_protocol_stage("HEALTH_REQUEST_WRITE" if operation == "health" else "OPERATION_REQUEST_WRITE")
            self._set_operation_phase("REQUEST_WRITE")
            self._send_frame_until(
                write_queue, input_messages[1], deadline, plugin_id,
                "REQUEST_WRITE", self._invocation_local.protocol_stage, writer_failed,
            )
            self._set_invocation_phase("RESPONSE_WAIT")
            self._set_protocol_stage("HEALTH_RESPONSE_READ" if operation == "health" else "OPERATION_RESPONSE_READ")
            self._set_operation_phase("RESPONSE_READ")
            response = self._next_frame_until(
                frames, process, deadline, plugin_id, reader_done, reader_failed,
                output_limit, writer_failed, "RESPONSE_READ",
            )
            self._invocation_local.response_received = True
            self._set_protocol_stage("HEALTH_RESPONSE_VALIDATE" if operation == "health" else "OPERATION_RESPONSE_VALIDATE")
            self._set_operation_phase("RESPONSE_VALIDATE")
            validate_envelope(response, "response")
            if set(response) not in (
                {"protocol", "type", "id", "ok", "result"},
                {"protocol", "type", "id", "ok", "error"},
            ) or response.get("id") != request_id or not isinstance(response.get("ok"), bool):
                raise PluginError("protocol_invalid")
            if response.get("ok") is not True:
                error = response.get("error")
                if not isinstance(error, str):
                    raise PluginError("protocol_invalid")
                self._invocation_local.response_valid = True
                response_stage = self._invocation_local.protocol_stage
                self._finish_one_shot(
                    process, deadline, plugin_id, frames, reader_done, stderr_done,
                    writer_done, reader_failed, output_limit, writer_failed, close_failed,
                    write_queue, threads,
                )
                self._set_protocol_stage(response_stage)
                raise PluginError(error)
            if not isinstance(response.get("result"), dict):
                raise PluginError("operation_failed")
            result = response["result"]
            if operation in ASYNC_JOB_OPERATIONS:
                result = normalize_job_result(operation, result)
            self._invocation_local.response_valid = True
            self._invocation_local.operation_completed = True
            self._set_operation_phase("OPERATION_COMPLETE")
            self._finish_one_shot(
                process, deadline, plugin_id, frames, reader_done, stderr_done,
                writer_done, reader_failed, output_limit, writer_failed, close_failed,
                write_queue, threads,
            )
            self._set_invocation_phase("COMPLETE")
            return result
        except PluginError as exc:
            self._invocation_local.child_exit_code = process.poll()
            self._record_invocation_failure(exc.kind)
            self._reap_after_failure(process, threads, write_queue)
            if plugin_id in self._cancelled:
                raise PluginError("cancelled") from None
            is_clean_remote_url_error = (
                exc.kind == "operation_failed"
                and operation in _NETWORK_OPERATIONS
                and getattr(self._invocation_local, "response_valid", False) is True
                and getattr(self._invocation_local, "child_exit_code", None) == 0
            )
            if not is_clean_remote_url_error and exc.kind in {
                "health_failed",
                "process_crashed",
                "process_start_failed",
                "protocol_invalid",
                "timeout",
                "operation_failed",
            }:
                self._mark_failed(plugin_id)
            if exc.kind == "process_crashed":
                raise PluginError("operation_failed") from None
            raise
        except (OSError, queue.Empty, subprocess.TimeoutExpired, ValueError, TypeError):
            self._invocation_local.child_exit_code = process.poll()
            self._invocation_local.failure_class = "IO"
            self._record_invocation_failure("operation_failed")
            self._reap_after_failure(process, threads, write_queue)
            if plugin_id in self._cancelled:
                raise PluginError("cancelled") from None
            self._mark_failed(plugin_id)
            raise PluginError("operation_failed") from None
        except Exception:
            self._invocation_local.child_exit_code = process.poll()
            self._record_invocation_failure("internal")
            self._reap_after_failure(process, threads, write_queue)
            raise
        finally:
            with self._lock:
                self._active.pop(plugin_id, None)
                self._cancelled.discard(plugin_id)

    def _manifest(
        self,
        plugin_id: str,
        operation: str,
        payload: dict[str, object] | None = None,
    ):
        info = self.registry.info(plugin_id)
        trusted_revision = (
            self.registry.developer_mode
            and info.trusted_revision == info.revision
            and info.trusted_repository_url == info.repository_url
            and info.repository_url is not None
        )
        if (
            info.state == "BLOCKED_BY_TRUST"
            or (not info.enabled and operation != "health")
            or (not info.enabled and operation == "health"
                and info.trust_class != "DATAFORGE_VERIFIED" and not trusted_revision)
            or (operation != "health"
                and info.state in {"FAILED", "INCOMPATIBLE", "MISSING_DEPENDENCY", "NEEDS_DOWNLOAD"})
        ):
            raise PluginError("unavailable")
        if info.manifest.plugin_api != PLUGIN_API_VERSION:
            raise PluginError("api_incompatible")
        if info.manifest.runtime_type == "python":
            self.registry.verify_installed_plugin(plugin_id)
        if operation not in _OPERATIONS:
            raise PluginError("protocol_invalid")
        capabilities = _required_capabilities(operation, payload or {})
        if any(capability not in info.manifest.capabilities for capability in capabilities):
            raise PluginError("permission_denied")
        if operation in _NETWORK_OPERATIONS and "network" not in info.manifest.permissions:
            raise PluginError("permission_denied")
        if info.manifest.network_posture == "required" and "network" not in info.manifest.permissions:
            raise PluginError("permission_denied")
        if (
            operation in {"prepare_job", "start"}
            and (payload or {}).get("network_required") is True
            and (info.manifest.network_posture == "none" or "network" not in info.manifest.permissions)
        ):
            raise PluginError("permission_denied")
        return info.manifest

    def _set_timeout(self, timeout_stage: str, protocol_stage: str, phase: str) -> None:
        self._invocation_local.timeout_stage = (
            timeout_stage if timeout_stage in PLUGIN_TIMEOUT_STAGES else None
        )
        self._invocation_local.failure_class = "TIMEOUT"
        self._set_invocation_phase(phase)
        self._set_protocol_stage(protocol_stage)

    def _send_frame_until(
        self,
        write_queue: queue.Queue[tuple[dict[str, object] | None, threading.Event]],
        message: dict[str, object],
        deadline: float,
        plugin_id: str,
        timeout_stage: str,
        protocol_stage: str,
        writer_failed: threading.Event,
    ) -> None:
        sent = threading.Event()
        write_queue.put_nowait((message, sent))
        while not sent.is_set():
            if plugin_id in self._cancelled:
                self._invocation_local.failure_class = "CANCELLED"
                raise PluginError("cancelled") from None
            if time.monotonic() >= deadline:
                phase = "STARTUP_HANDSHAKE" if timeout_stage == "HANDSHAKE_WRITE" else "REQUEST_SEND"
                self._set_timeout(timeout_stage, protocol_stage, phase)
                raise PluginError("operation_failed") from None
            sent.wait(timeout=min(0.025, max(0.0, deadline - time.monotonic())))
        if writer_failed.is_set():
            self._invocation_local.failure_class = "IO"
            raise PluginError("operation_failed") from None

    def _next_frame_until(
        self,
        frames: queue.Queue[object],
        process: subprocess.Popen[bytes],
        deadline: float,
        plugin_id: str,
        reader_done: threading.Event,
        reader_failed: threading.Event,
        output_limit: threading.Event,
        writer_failed: threading.Event,
        timeout_stage: str,
    ) -> dict[str, object]:
        while True:
            if plugin_id in self._cancelled:
                self._invocation_local.failure_class = "CANCELLED"
                raise PluginError("cancelled") from None
            try:
                value = frames.get_nowait()
            except queue.Empty:
                value = ...
            if value is not ...:
                if isinstance(value, PluginError):
                    self._invocation_local.failure_class = "PROTOCOL"
                    raise value
                if value is None:
                    self._invocation_local.failure_class = "CHILD_EXIT"
                    raise PluginError("operation_failed") from None
                if isinstance(value, dict):
                    return value
                self._invocation_local.failure_class = "PROTOCOL"
                raise PluginError("protocol_invalid")
            if output_limit.is_set():
                self._invocation_local.failure_class = "OUTPUT_LIMIT"
                raise PluginError("operation_failed") from None
            if reader_failed.is_set():
                self._invocation_local.failure_class = "PROTOCOL"
                raise PluginError("operation_failed") from None
            if writer_failed.is_set() and frames.empty():
                self._invocation_local.failure_class = "IO"
                raise PluginError("operation_failed") from None
            if reader_done.is_set() and frames.empty():
                self._invocation_local.child_exit_code = process.poll()
                self._invocation_local.failure_class = "CHILD_EXIT"
                raise PluginError("operation_failed") from None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stage = timeout_stage
                protocol_stage = (
                    "READY_RESPONSE_READ" if timeout_stage == "HANDSHAKE_READ"
                    else "HEALTH_RESPONSE_READ" if getattr(self._invocation_local, "operation", None) == "health"
                    else "OPERATION_RESPONSE_READ"
                )
                self._set_timeout(stage, protocol_stage, "RESPONSE_WAIT")
                raise PluginError("operation_failed") from None
            try:
                value = frames.get(timeout=min(0.025, remaining))
            except queue.Empty:
                continue
            if isinstance(value, PluginError):
                self._invocation_local.failure_class = "PROTOCOL"
                raise value
            if value is None:
                self._invocation_local.child_exit_code = process.poll()
                self._invocation_local.failure_class = "CHILD_EXIT"
                raise PluginError("operation_failed") from None
            if not isinstance(value, dict):
                self._invocation_local.failure_class = "PROTOCOL"
                raise PluginError("protocol_invalid")
            return value

    def _finish_one_shot(
        self,
        process: subprocess.Popen[bytes],
        deadline: float,
        plugin_id: str,
        frames: queue.Queue[object],
        reader_done: threading.Event,
        stderr_done: threading.Event,
        writer_done: threading.Event,
        reader_failed: threading.Event,
        output_limit: threading.Event,
        writer_failed: threading.Event,
        close_failed: threading.Event,
        write_queue: queue.Queue[tuple[dict[str, object] | None, threading.Event]],
        threads: tuple[threading.Thread, ...],
    ) -> None:
        self._set_operation_phase("TEARDOWN")
        self._set_invocation_phase("TEARDOWN")
        self._set_protocol_stage("STDOUT_DRAIN")
        child_exited_before_reap = process.poll() is not None
        close_complete = threading.Event()
        if not writer_done.is_set():
            write_queue.put_nowait((None, close_complete))
        while True:
            if plugin_id in self._cancelled:
                self._invocation_local.failure_class = "CANCELLED"
                raise PluginError("cancelled") from None
            if output_limit.is_set():
                self._invocation_local.failure_class = "OUTPUT_LIMIT"
                raise PluginError("protocol_invalid") from None
            if reader_failed.is_set():
                self._invocation_local.failure_class = "PROTOCOL"
                raise PluginError("protocol_invalid") from None
            if not writer_done.is_set():
                self._set_protocol_stage("STDIN_EOF")
            elif not reader_done.is_set():
                self._set_protocol_stage("STDOUT_DRAIN")
            elif not stderr_done.is_set():
                self._set_protocol_stage("STDERR_DRAIN")
            else:
                self._set_protocol_stage("CHILD_REAP")
                self._set_operation_phase("REAP")
            if process.poll() is not None and writer_done.is_set() and reader_done.is_set() and stderr_done.is_set():
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stage = (
                    "STDIN_CLOSE" if not close_complete.is_set() else
                    "STDOUT_DRAIN" if not reader_done.is_set() else
                    "STDERR_DRAIN" if not stderr_done.is_set() else "REAP"
                )
                stage_to_protocol = {
                    "STDIN_CLOSE": "STDIN_EOF",
                    "STDOUT_DRAIN": "STDOUT_DRAIN",
                    "STDERR_DRAIN": "STDOUT_DRAIN",
                    "REAP": "CHILD_REAP",
                }
                self._set_timeout(stage, stage_to_protocol[stage], "TEARDOWN")
                reaped = self._terminate(process)
                _join_bounded(threads)
                self._invocation_local.child_exit_code = process.poll()
                self._invocation_local.teardown = "FORCED_REAP"
                if not reaped:
                    self._invocation_local.timeout_stage = "KILL"
                    self._invocation_local.failure_class = "TIMEOUT"
                    self._invocation_local.error_category = "TIMEOUT"
                if (
                    self._invocation_local.response_valid
                    and self._invocation_local.operation_completed
                    and reaped
                ):
                    return
                raise PluginError("operation_failed") from None
            time.sleep(min(0.01, remaining))

        self._invocation_local.child_exit_code = process.wait(timeout=0)
        self._set_operation_phase("REAP")
        if self._invocation_local.child_exit_code != 0:
            self._invocation_local.teardown = "PEER_EXITED_NONZERO"
            self._invocation_local.failure_class = "CHILD_EXIT"
            raise PluginError("operation_failed")
        unexpected_frame = False
        while True:
            try:
                frame = frames.get_nowait()
            except queue.Empty:
                break
            if frame is not None:
                unexpected_frame = True
        if output_limit.is_set() or unexpected_frame:
            self._invocation_local.failure_class = "OUTPUT_LIMIT" if output_limit.is_set() else "PROTOCOL"
            raise PluginError("protocol_invalid")
        self._invocation_local.teardown = (
            "PEER_CLOSED_DURING_EOF" if close_failed.is_set() or writer_failed.is_set()
            else "PEER_ALREADY_EXITED_CLEANLY" if child_exited_before_reap
            else "CLEAN_EXIT"
        )

    def _mark_failed(self, plugin_id: str) -> None:
        try:
            self.registry.set_health(plugin_id, "FAILED")
        except (OSError, PluginError):
            pass

    @staticmethod
    def _plugin_subprocess_env() -> dict[str, str]:
        env = {
            "HOME": str(Path.home()),
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        }
        optional_keys = (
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
        )
        for key in optional_keys:
            if value := os.environ.get(key):
                env[key] = value
        return sanitized_subprocess_env(env, allow_hf_cache=True)

    @staticmethod
    def _spawn_process(
        command: list[str],
        *,
        cwd: Path,
        sandbox_policy: SandboxPolicy | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.Popen[bytes]:
        env = PluginHost._plugin_subprocess_env()
        if extra_env:
            env.update(extra_env)
        launch_argv = command
        cleanup_fn = None
        preexec_fn = None
        launch_obj = None
        if sandbox_policy is not None:
            try:
                launch_obj = prepare_sandboxed_command(command, sandbox_policy)
            except (OSError, RuntimeError):
                raise PluginError("process_start_failed") from None
            launch_argv = launch_obj.argv
            cleanup_fn = getattr(launch_obj, "cleanup", None)
            preexec_fn = getattr(launch_obj, "preexec_fn", None)
        popen_kwargs: dict[str, object] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "cwd": cwd,
            "env": env,
            "close_fds": True,
            "start_new_session": os.name == "posix",
        }
        if preexec_fn is not None and os.name == "posix":
            popen_kwargs["preexec_fn"] = preexec_fn
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            if launch_obj is not None and getattr(launch_obj, "launcher", None) is not None:
                process = spawn_sandboxed_process(launch_obj, **popen_kwargs)
            else:
                process = subprocess.Popen(launch_argv, **popen_kwargs)  # type: ignore[arg-type]
            process._dataforge_new_session = os.name == "posix"  # type: ignore[attr-defined]
            if cleanup_fn is not None:
                process._dataforge_sandbox_cleanup = cleanup_fn  # type: ignore[attr-defined]
            return process
        except (OSError, RuntimeError, subprocess.SubprocessError):
            if cleanup_fn is not None:
                cleanup_fn()
            raise PluginError("process_start_failed") from None

    @staticmethod
    def _spawn(entrypoint: str) -> subprocess.Popen[bytes]:
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--plugin-runtime", entrypoint]
        else:
            command = [sys.executable, "-m", "dataforge_workbench.desktop", "--plugin-runtime", entrypoint]
        return PluginHost._spawn_process(command, cwd=Path(__file__).resolve().parents[2])

    @staticmethod
    def _spawn_python(manifest, info, runtime: Path, environment: Path) -> subprocess.Popen[bytes]:
        if getattr(sys, "frozen", False):
            command = [
                sys.executable, "--plugin-runtime-python", manifest.entrypoint,
                str(runtime), str(environment), ",".join(manifest.capabilities),
            ]
        else:
            command = [
                sys.executable, "-m", "dataforge_workbench.desktop", "--plugin-runtime-python",
                manifest.entrypoint, str(runtime), str(environment),
                ",".join(manifest.capabilities),
            ]
        storage_root = runtime.parents[1] if runtime.parent.name == "installed" and len(runtime.parents) >= 2 else environment.parent
        plugin_tmp = storage_root / "tmp" / manifest.plugin_id
        plugin_tmp.mkdir(parents=True, exist_ok=True, mode=0o700)
        if plugin_tmp.is_symlink():
            raise PluginError("process_start_failed")
        if os.name == "posix":
            plugin_tmp.chmod(0o700)
        readable_dirs = [runtime, environment]
        if not getattr(sys, "frozen", False):
            readable_dirs.append(Path(__file__).resolve().parents[2])
        policy = SandboxPolicy(
            workspace_dir=storage_root,
            writable_dirs=(plugin_tmp,),
            readable_dirs=tuple(readable_dirs),
            allow_network=("network" in manifest.permissions),
            mode="enforce",
            read_workspace=False,
        )
        return PluginHost._spawn_process(
            command,
            cwd=runtime,
            sandbox_policy=policy,
            extra_env={"TMPDIR": str(plugin_tmp), "TEMP": str(plugin_tmp), "TMP": str(plugin_tmp)},
        )

    @staticmethod
    def _send(stream: BinaryIO | None, value: dict[str, object]) -> None:
        if stream is None:
            raise PluginError("process_crashed")
        try:
            stream.write(encode_frame(value))
            stream.flush()
        except OSError:
            raise PluginError("process_crashed") from None

    @staticmethod
    def _terminate(process: subprocess.Popen[bytes]) -> bool:
        process_group = (
            getattr(process, "_dataforge_new_session", False) is True
            and os.name != "nt"
            and hasattr(os, "killpg")
            and hasattr(signal, "SIGKILL")
        )

        def signal_group(sig: int) -> bool:
            if not process_group:
                return False
            try:
                os.killpg(process.pid, sig)
                return True
            except ProcessLookupError:
                return False
            except OSError:
                return False

        if process_group:
            signal_group(signal.SIGTERM)
        elif process.poll() is None:
            process.terminate()

        def group_alive() -> bool:
            if not process_group:
                return process.poll() is None
            try:
                os.killpg(process.pid, 0)
                return True
            except (ProcessLookupError, OSError):
                return False

        term_deadline = time.monotonic() + 0.2
        while time.monotonic() < term_deadline:
            if not group_alive():
                break
            time.sleep(0.01)
        if process_group:
            signal_group(signal.SIGKILL)
        elif process.poll() is None:
            process.kill()
        kill_deadline = time.monotonic() + 0.5
        while group_alive() and time.monotonic() < kill_deadline:
            time.sleep(0.01)
        try:
            process.wait(timeout=max(0.01, kill_deadline - time.monotonic()))
        except (subprocess.TimeoutExpired, AttributeError):
            return process.poll() is not None and not group_alive()
        finally:
            cleanup_fn = getattr(process, "_dataforge_sandbox_cleanup", None)
            if callable(cleanup_fn):
                cleanup_fn()
        return process.poll() is not None and not group_alive()


def _read_frames_bounded(
    stream: BinaryIO | None,
    target: queue.Queue[object],
    done: threading.Event,
    failed: threading.Event,
    output_limit: threading.Event,
) -> None:
    if stream is None:
        failed.set()
        target.put_nowait(PluginError("protocol_invalid"))
        done.set()
        return
    frame_count = 0
    try:
        while True:
            try:
                frame = read_frame(stream)
            except PluginError:
                failed.set()
                _drain(stream)
                return
            if frame is None:
                target.put_nowait(None)
                return
            frame_count += 1
            if frame_count > 2:
                output_limit.set()
                _drain(stream)
                return
            target.put_nowait(frame)
    except (OSError, ValueError):
        failed.set()
    finally:
        done.set()


def _drain(stream: BinaryIO | None) -> None:
    if stream is None:
        return
    while stream.read(8192):
        pass


def _drain_until_eof(stream: BinaryIO | None, done: threading.Event) -> None:
    try:
        _drain(stream)
    except OSError:
        pass
    finally:
        done.set()


def _write_frames(
    stream: BinaryIO | None,
    commands: queue.Queue[tuple[dict[str, object] | None, threading.Event]],
    done: threading.Event,
    failed: threading.Event,
    close_failed: threading.Event,
    send,
) -> None:
    try:
        if stream is None:
            failed.set()
            return
        while True:
            message, command_done = commands.get()
            if message is None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    close_failed.set()
                finally:
                    command_done.set()
                return
            try:
                send(stream, message)
            except (OSError, ValueError, PluginError):
                failed.set()
                command_done.set()
                return
            else:
                command_done.set()
    finally:
        done.set()


def _join_bounded(threads: tuple[threading.Thread, ...]) -> None:
    for thread in threads:
        if thread.is_alive():
            thread.join(timeout=0.1)


def _next_frame(
    frames: queue.Queue[object],
    process: subprocess.Popen[bytes],
    timeout: float,
    plugin_id: str,
    cancelled: set[str],
) -> dict[str, object]:
    try:
        value = frames.get(timeout=timeout)
    except queue.Empty:
        if plugin_id in cancelled:
            raise PluginError("cancelled") from None
        raise PluginError("timeout") from None
    if plugin_id in cancelled:
        raise PluginError("cancelled") from None
    if isinstance(value, PluginError):
        raise value
    if value is None or not isinstance(value, dict):
        if plugin_id in cancelled:
            raise PluginError("cancelled") from None
        if process.poll() is not None:
            raise PluginError("process_crashed")
        raise PluginError("protocol_invalid")
    return value


def _required_capabilities(operation: str, payload: dict[str, object]) -> tuple[str, ...]:
    if operation in {"health", "capabilities"}:
        return ()
    if operation == "inspect_source":
        capability = {
            "DIRECT_FILE": "source.url.direct-file",
            "WEB_PAGE": "source.url.web",
        }.get(payload.get("url_class"))
        if capability is None:
            raise PluginError("protocol_invalid")
        return "source.url.inspect", capability
    if operation == "acquire":
        capability = {
            "DIRECT_FILE": "source.url.direct-file",
            "WEB_PAGE": "source.url.web",
        }.get(payload.get("url_class"))
        if capability is None:
            raise PluginError("protocol_invalid")
        return (capability,)
    if operation == "extract":
        return ("extract.text",)
    if operation == "process":
        return ("transform",)
    if operation in {"prepare_job", "start"}:
        capability = payload.get("capability")
        if capability is None:
            return ()
        if not isinstance(capability, str) or not capability:
            raise PluginError("protocol_invalid")
        return (capability,)
    return ()
