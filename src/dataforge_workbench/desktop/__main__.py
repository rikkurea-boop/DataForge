from __future__ import annotations

import json
import multiprocessing
import sys
from typing import BinaryIO

from dataforge_workbench.desktop.adapter import DATAFORGE_VERSION, DesktopAdapter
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
    try:
        return _serve_requests(adapter, input_stream, output_stream)
    finally:
        adapter.close()


def _serve_requests(adapter: DesktopAdapter, input_stream: BinaryIO, output_stream: BinaryIO) -> int:
    while True:
        request_id: str | None = None
        try:
            payload = read_frame(input_stream)
            if payload is None:
                return 0
            request_id = request_id_hint(payload)
            try:
                request = parse_request(payload)
            except ProtocolFault as fault:
                _write_message(output_stream, _error_response(fault, request_id))
                continue
            request_id = request.request_id
            try:
                result = adapter.dispatch(request)
                _write_message(
                    output_stream,
                    {
                        "protocol": PROTOCOL_VERSION,
                        "type": "response",
                        "id": request_id,
                        "ok": True,
                        "result": result,
                        "diagnostics": [],
                    },
                )
            except ProtocolFault as fault:
                _write_message(output_stream, _error_response(fault, request_id))
                continue
            if request.method == "shutdown":
                return 0
        except ProtocolFault as fault:
            try:
                _write_message(output_stream, _error_response(fault, request_id))
            except (OSError, ProtocolFault):
                pass
            return 2
        except (BrokenPipeError, OSError):
            return 1
        except Exception:  # noqa: BLE001 - contain unexpected failures at the IPC boundary.
            try:
                _write_message(
                    output_stream,
                    _error_response(ProtocolFault("DF629"), request_id),
                )
            except (OSError, ProtocolFault):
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
    if sys.argv[1:]:
        return 2
    return serve(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    raise SystemExit(main())
