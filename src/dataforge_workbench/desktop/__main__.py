from __future__ import annotations

import json
import multiprocessing
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future
from inspect import getattr_static
from typing import Any, BinaryIO

from dataforge_workbench.desktop.adapter import DATAFORGE_VERSION, DesktopAdapter
from dataforge_workbench.desktop.commit_state import CommitConflictError
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import (
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    decode_payload,
    encode_frame,
    parse_request,
    read_frame,
    request_id_hint,
)
from dataforge_workbench.desktop.scheduler import (
    BackpressureError,
    BoundedRequestScheduler,
    RequestLane,
    classify_request_lane,
)

# Keep room for the desktop bridge's three-second shutdown deadline.
_DRAIN_TIMEOUT_S = 2.0
# Workspace write lanes reserve queue capacity for reads and controls.
_INFLIGHT_LIMITS = {RequestLane.WRITE: 128, RequestLane.READ: 160, RequestLane.CONTROL: 192}


def _write_message(stream: BinaryIO, message: dict[str, object]) -> None:
    payload = json.dumps(
        message,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ProtocolFault("DF627")
    stream.write(encode_frame(payload))
    stream.flush()


def _error_response(fault: ProtocolFault, request_id: str | None = None) -> dict[str, object]:
    return {
        "protocol": PROTOCOL_VERSION,
        "type": "response",
        "id": request_id,
        "ok": False,
        "result": None,
        "diagnostics": [fault.diagnostic()],
    }


def _accept_hello(payload: bytes) -> None:
    value = decode_payload(payload)
    if value.get("protocol") != PROTOCOL_VERSION:
        raise ProtocolFault("DF614")
    if set(value) != {"protocol", "type"} or value.get("type") != "hello":
        raise ProtocolFault("DF622")


def serve(input_stream: BinaryIO, output_stream: BinaryIO) -> int:
    try:
        hello = read_frame(input_stream)
        if hello is None:
            raise ProtocolFault("DF622")
        _accept_hello(hello)
        _write_message(
            output_stream,
            {"protocol": PROTOCOL_VERSION, "type": "ready", "dataforge_version": DATAFORGE_VERSION},
        )
    except ProtocolFault as fault:
        try:
            _write_message(output_stream, _error_response(fault))
        except (OSError, ProtocolFault):
            pass
        return 2
    except OSError:
        return 2

    adapter = DesktopAdapter()
    drain_timed_out = threading.Event()
    try:
        return _serve_requests(adapter, input_stream, output_stream, drain_timed_out=drain_timed_out)
    finally:
        if isinstance(getattr(adapter, "scheduler", None), BoundedRequestScheduler):
            adapter.close(wait=not drain_timed_out.is_set(), timeout_s=_DRAIN_TIMEOUT_S)
        else:
            adapter.close()


def _serve_requests(
    adapter: DesktopAdapter,
    input_stream: BinaryIO,
    output_stream: BinaryIO,
    *,
    drain_timed_out: threading.Event | None = None,
) -> int:
    # Static lookup keeps dispatch-only test doubles with dynamic attributes compatible.
    submit = (
        getattr(adapter, "submit_scheduled", None)
        if getattr_static(adapter, "submit_scheduled", None) is not None
        else None
    )
    write_lock = threading.Lock()
    pending = threading.Condition()
    inflight: set[Future[dict[str, Any]]] = set()
    output_failed = threading.Event()
    send_async_responses = True

    def write(message: dict[str, object], *, asynchronous: bool = False) -> None:
        with write_lock:
            if not asynchronous or send_async_responses:
                try:
                    _write_message(output_stream, message)
                except OSError:
                    output_failed.set()
                    raise

    def respond(
        request_id: str, execute: Callable[[], dict[str, Any]], *, asynchronous: bool = False,
    ) -> bool:
        try:
            try:
                result = execute()
            except OSError:
                raise ProtocolFault("DF629") from None
            write(
                {
                    "protocol": PROTOCOL_VERSION,
                    "type": "response",
                    "id": request_id,
                    "ok": True,
                    "result": result,
                    "diagnostics": [],
                },
                asynchronous=asynchronous,
            )
        except ProtocolFault as fault:
            write(_error_response(fault, request_id), asynchronous=asynchronous)
        except CommitConflictError:
            write(_error_response(ProtocolFault("DF618"), request_id), asynchronous=asynchronous)
        except OSError:
            raise
        except Exception:  # noqa: BLE001 - Contain unexpected failures at the IPC boundary.
            write(_error_response(ProtocolFault("DF629"), request_id), asynchronous=asynchronous)
            return False
        return True

    def finish(future: Future[dict[str, Any]], request_id: str) -> None:
        try:
            if not future.cancelled():
                respond(request_id, future.result, asynchronous=True)
        except OSError:
            output_failed.set()
        finally:
            with pending:
                inflight.remove(future)
                pending.notify_all()

    def drain() -> None:
        nonlocal send_async_responses
        with pending:
            pending.wait_for(lambda: not inflight, timeout=_DRAIN_TIMEOUT_S)
            unfinished = tuple(inflight)
        if not unfinished:
            return
        if drain_timed_out is not None:
            drain_timed_out.set()
        with write_lock:
            send_async_responses = False
        for future in unfinished:
            future.cancel()

    request_id: str | None = None
    try:
        while not output_failed.is_set():
            request_id = None
            payload = read_frame(input_stream)
            if payload is None:
                break
            request_id = request_id_hint(payload)
            try:
                request = parse_request(payload)
            except ProtocolFault as fault:
                write(_error_response(fault, request_id))
                continue
            request_id = request.request_id
            if request.method == "shutdown":
                drain()
                respond(request_id, lambda request=request: adapter.dispatch(request))
                return 0
            if not callable(submit):
                if not respond(request_id, lambda request=request: adapter.dispatch(request)):
                    return 1
                continue

            try:
                with pending:
                    if len(inflight) >= _INFLIGHT_LIMITS[classify_request_lane(request.method)]:
                        raise BackpressureError("IPC inflight limit reached")
                    future = submit(request, idempotency_key=request_id)
                    inflight.add(future)
                future.add_done_callback(lambda done, rid=request_id: finish(done, rid))
            except (BackpressureError, CommitConflictError):
                write(_error_response(ProtocolFault("DF618"), request_id))
        drain()
        return 1 if output_failed.is_set() else 0
    except ProtocolFault as fault:
        drain()
        try:
            write(_error_response(fault, request_id))
        except OSError:
            pass
        return 2
    except OSError:
        drain()
        return 1
    except Exception:  # noqa: BLE001 - Contain unexpected reader/submission failures.
        drain()
        try:
            write(_error_response(ProtocolFault("DF629"), request_id))
        except OSError:
            pass
        return 1


def main() -> int:
    multiprocessing.freeze_support()
    if sys.argv[1:] == ["--capability-worker"]:
        from dataforge_workbench.desktop.capability_worker import run

        return run(sys.stdin.buffer, sys.stdout.buffer)
    if sys.argv[1:] == ["--package-worker"]:
        from dataforge_workbench.plugins.package_worker import run

        return run(sys.stdin.buffer)
    if len(sys.argv) == 3 and sys.argv[1] == "--plugin-runtime":
        from dataforge_workbench.plugins.runtime import serve as serve_plugin

        return serve_plugin(sys.argv[2])
    if len(sys.argv) == 6 and sys.argv[1] == "--plugin-runtime-python":
        from dataforge_workbench.plugins.runtime import serve_python

        return serve_python(
            sys.argv[2], sys.argv[3], sys.argv[4], tuple(sys.argv[5].split(","))
        )
    if len(sys.argv) >= 2 and sys.argv[1] == "--cli":
        from dataforge_workbench.cli import main as cli_main

        return int(cli_main(sys.argv[2:]))
    if sys.argv[1:]:
        return 2
    return serve(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    raise SystemExit(main())
