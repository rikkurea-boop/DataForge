from __future__ import annotations

import sys
from collections.abc import Callable, Collection, Mapping
from typing import BinaryIO
from uuid import UUID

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

PluginHandler = Callable[[str, dict[str, object]], dict[str, object]]
HealthHandler = Callable[[dict[str, object]], dict[str, object]]
SecretResolver = Callable[[str], str]


def resolve_secret_handles(
    payload: Mapping[str, object],
    resolver: SecretResolver,
) -> dict[str, str]:
    """Resolve opaque secret_handles inside the runtime boundary."""
    handles = validate_secret_handles(payload.get("secret_handles", []))
    resolved: dict[str, str] = {}
    for entry in handles:
        handle_id = str(entry["handle_id"])
        try:
            secret = resolver(handle_id)
        except KeyError:
            raise PluginError("permission_denied") from None
        if not isinstance(secret, str):
            raise PluginError("operation_failed")
        resolved[handle_id] = secret
    return resolved


def serve(
    handler: PluginHandler,
    *,
    capabilities: Collection[str],
    input_stream: BinaryIO | None = None,
    output_stream: BinaryIO | None = None,
    health_handler: HealthHandler | None = None,
    secret_resolver: SecretResolver | None = None,
) -> int:
    """Serve one framed plugin process; the DataForge host still allowlists entrypoints."""
    source = input_stream or sys.stdin.buffer
    target = output_stream or sys.stdout.buffer
    try:
        hello = read_frame(source)
        if hello is None or set(hello) != {"protocol", "type", "api_version"}:
            return 2
        validate_envelope(hello, "hello")
        if hello["api_version"] != PLUGIN_API_VERSION:
            return 2
        _write(target, {"protocol": PLUGIN_PROTOCOL, "type": "ready", "api_version": PLUGIN_API_VERSION})
    except Exception:  # noqa: BLE001 - malformed startup input must not leak details.
        return 2

    while True:
        try:
            request = read_frame(source)
            if request is None:
                return 0
            if request.get("type") == "shutdown":
                validate_envelope(request, "shutdown")
                if set(request) != {"protocol", "type", "id"} or not _valid_request_id(request.get("id")):
                    return 2
                _write(target, {"protocol": PLUGIN_PROTOCOL, "type": "stopped"})
                return 0
            validate_envelope(request, "request")
            if set(request) != {"protocol", "type", "id", "operation", "payload"}:
                return 2
            request_id = request.get("id")
            operation = request.get("operation")
            payload = request.get("payload")
            if not _valid_request_id(request_id) or not isinstance(operation, str) or not isinstance(payload, dict):
                return 2
            if operation == "health":
                if health_handler is None:
                    result: dict[str, object] = {"state": "healthy"}
                else:
                    try:
                        raw_health = health_handler(payload)
                        result = normalize_health_result(raw_health)
                    except PluginError as exc:
                        _write(target, _error_response(request_id, exc.kind))
                        continue
                    except Exception:  # noqa: BLE001 - plugin failures stay inside the host protocol.
                        _write(target, _error_response(request_id, "health_failed"))
                        continue
            elif operation == "capabilities":
                result = {"capabilities": sorted(set(capabilities))}
            else:
                try:
                    handler_payload = payload
                    if operation in {"prepare_job", "start"} and "secret_handles" in payload:
                        normalized_handles = validate_secret_handles(payload["secret_handles"])
                        handler_payload = dict(payload)
                        handler_payload["secret_handles"] = normalized_handles
                        if secret_resolver is not None:
                            handler_payload["resolved_secrets"] = resolve_secret_handles(
                                handler_payload, secret_resolver
                            )
                    result = handler(operation, handler_payload)
                    if not isinstance(result, dict):
                        raise PluginError("operation_failed")
                    if operation in ASYNC_JOB_OPERATIONS:
                        result = normalize_job_result(operation, result)
                except PluginError as exc:
                    _write(target, _error_response(request_id, exc.kind))
                    continue
                except Exception:  # noqa: BLE001 - plugin failures stay inside the host protocol.
                    _write(target, _error_response(request_id, "operation_failed"))
                    continue
            _write(target, {
                "protocol": PLUGIN_PROTOCOL, "type": "response", "id": request_id,
                "ok": True, "result": result,
            })
        except Exception:  # noqa: BLE001 - malformed frames terminate without exposing details.
            return 2


def _valid_request_id(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def _error_response(request_id: str, kind: str) -> dict[str, object]:
    return {
        "protocol": PLUGIN_PROTOCOL, "type": "response", "id": request_id,
        "ok": False, "error": kind,
    }


def _write(stream: BinaryIO, value: dict[str, object]) -> None:
    stream.write(encode_frame(value))
    stream.flush()
