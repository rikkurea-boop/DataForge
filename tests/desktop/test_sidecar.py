from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest

from dataforge_workbench.desktop.__main__ import serve
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import (
    PROTOCOL_VERSION,
    encode_frame,
    read_frame,
)

_ID = "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"


def _request(
    method: str, request_id: str, payload: dict[str, object] | None = None
) -> bytes:
    return encode_frame(
        json.dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "type": "request",
                "id": request_id,
                "method": method,
                "payload": {} if payload is None else payload,
            }
        ).encode()
    )


@pytest.mark.parametrize("shutdown", [False, True])
def test_sidecar_closes_adapter_before_returning_on_eof_or_shutdown(monkeypatch, shutdown):
    closed = []

    class Adapter:
        def close(self):
            closed.append(True)

        def dispatch(self, request):
            assert request.method == "shutdown"
            return {"state": "stopping"}

    monkeypatch.setattr("dataforge_workbench.desktop.__main__.DesktopAdapter", Adapter)
    data = encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
    if shutdown:
        data += _request("shutdown", _ID)
    assert serve(io.BytesIO(data), io.BytesIO()) == 0
    assert closed == [True]


def test_stdio_handshake_allowlisted_calls_and_shutdown_emit_frames_only() -> None:
    incoming = io.BytesIO(
        encode_frame(
            json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode()
        )
        + _request("health.ping", _ID)
        + _request(
            "workspace.check",
            "a0e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            {"workspace": None},
        )
        + _request("shutdown", "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 0

    output.seek(0)
    messages = []
    while (frame := read_frame(output)) is not None:
        messages.append(json.loads(frame))
    assert [message["type"] for message in messages] == [
        "ready",
        "response",
        "response",
        "response",
    ]
    assert messages[0]["protocol"] == PROTOCOL_VERSION
    assert [message["id"] for message in messages[1:]] == [
        _ID,
        "a0e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
    ]
    assert messages[1]["result"]["state"] == "healthy"
    assert messages[2]["result"] == {"state": "not_selected"}
    assert messages[3]["result"] == {"state": "stopping"}
    assert b"\n" not in output.getvalue()


def test_invalid_request_returns_safe_diagnostic_and_sidecar_continues() -> None:
    incoming = io.BytesIO(
        encode_frame(
            json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode()
        )
        + encode_frame(b'{"protocol":"dataforge.desktop.v1","type":"request"}')
        + _request("health.ping", "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
        + _request("shutdown", "c0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 0

    output.seek(0)
    ready = json.loads(read_frame(output))
    error = json.loads(read_frame(output))
    healthy = json.loads(read_frame(output))
    assert ready["type"] == "ready"
    assert error["id"] is None
    assert error["diagnostics"] == [
        {"code": "DF618", "severity": "ERROR", "summary": "DESKTOP_REQUEST_INVALID"}
    ]
    assert healthy["id"] == "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    assert healthy["ok"] is True


def test_malformed_plugin_invoke_is_reported_without_stopping_sidecar() -> None:
    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + _request(
            "plugin.invoke",
            _ID,
            {"plugin_id": "sample-plugin", "payload": ["not an object"]},
        )
        + _request("health.ping", "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
        + _request("shutdown", "c7f6c0c7-5e2d-49c2-92ec-0ab1e18b795d")
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 0
    output.seek(0)
    messages = []
    while (frame := read_frame(output)) is not None:
        messages.append(json.loads(frame))

    assert messages[1]["ok"] is False
    assert messages[1]["id"] == _ID
    assert messages[1]["diagnostics"][0]["code"] == "DF618"
    assert messages[2]["id"] == "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    assert messages[2]["ok"] is True


def test_plugin_failure_is_returned_and_sidecar_remains_usable(monkeypatch) -> None:
    class FailingPluginAdapter:
        def __init__(self) -> None:
            pass

        def close(self) -> None:
            pass

        def dispatch(self, request) -> dict[str, str]:
            if request.method == "plugin.invoke":
                raise ProtocolFault("DF906")
            return {"state": "healthy"}

    monkeypatch.setattr("dataforge_workbench.desktop.__main__.DesktopAdapter", FailingPluginAdapter)
    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + _request("plugin.invoke", _ID, {"plugin_id": "sample-plugin", "payload": {"text": "hello"}})
        + _request("health.ping", "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
        + _request("shutdown", "c0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 0
    output.seek(0)
    messages = []
    while (frame := read_frame(output)) is not None:
        messages.append(json.loads(frame))
    assert messages[1]["id"] == _ID
    assert messages[1]["diagnostics"][0]["code"] == "DF906"
    assert messages[2]["result"] == {"state": "healthy"}


def test_plugin_df910_details_cross_sidecar_and_next_request_still_works(monkeypatch) -> None:
    safe_details = {
        "response_received": True,
        "response_valid": True,
        "operation_completed": False,
        "operation_phase": "REAP",
        "protocol_stage": "OPERATION_RESPONSE_VALIDATE",
        "child_spawn_attempted": True,
        "child_exit_code": 0,
        "teardown_class": "CLEAN_EXIT",
        "raw_path": "/Users/private/secret",
    }

    class FailingPluginAdapter:
        def __init__(self) -> None:
            pass

        def close(self) -> None:
            pass

        def dispatch(self, request) -> dict[str, str]:
            if request.method == "plugin.invoke":
                raise ProtocolFault("DF910", plugin_details=safe_details)
            return {"state": "healthy"}

    monkeypatch.setattr("dataforge_workbench.desktop.__main__.DesktopAdapter", FailingPluginAdapter)
    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + _request("plugin.invoke", _ID, {"plugin_id": "sample-plugin", "payload": {"text": "hello"}})
        + _request("health.ping", "a0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
        + _request("shutdown", "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 0
    output.seek(0)
    messages = []
    while (frame := read_frame(output)) is not None:
        messages.append(json.loads(frame))

    diagnostic = messages[1]["diagnostics"][0]
    assert diagnostic["code"] == "DF910"
    assert diagnostic["details"] == {
        key: value for key, value in safe_details.items() if key != "raw_path"
    }
    assert messages[2]["result"] == {"state": "healthy"}


def test_dispatch_error_preserves_request_id_for_native_bridge(monkeypatch) -> None:
    class FailingAdapter:
        def __init__(self) -> None:
            pass

        def close(self) -> None:
            pass

        def dispatch(self, request) -> dict[str, str]:
            if request.method == "export.run":
                raise ProtocolFault("DF612")
            return {"state": "healthy"}

    monkeypatch.setattr("dataforge_workbench.desktop.__main__.DesktopAdapter", FailingAdapter)
    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + _request(
            "export.run",
            _ID,
            {
                "workspace": os.path.abspath("/tmp/workspace"),
                "manifest_artifact_id": "manifest-1",
                "manifest_content_hash": "sha256:abc",
                "destination_root": os.path.abspath("/tmp/exports"),
            },
        )
        + _request("health.ping", "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 0
    output.seek(0)
    assert json.loads(read_frame(output))["type"] == "ready"
    error = json.loads(read_frame(output))
    assert error["id"] == _ID
    assert error["diagnostics"] == [
        {"code": "DF612", "severity": "ERROR", "summary": "EXPORT_DESTINATION_CONFLICT"}
    ]
    healthy = json.loads(read_frame(output))
    assert healthy["id"] == "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    assert healthy["result"] == {"state": "healthy"}


def test_unsupported_url_is_a_valid_diagnostic_and_sidecar_remains_healthy(
    monkeypatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    from dataforge_workbench.desktop.adapter import DesktopAdapter

    class PreparedAdapter(DesktopAdapter):
        def __init__(self) -> None:
            super().__init__(start_workers=False)
            self._workspace_init(workspace)

    monkeypatch.setattr("dataforge_workbench.desktop.__main__.DesktopAdapter", PreparedAdapter)
    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + _request(
            "source.url.inspect",
            _ID,
            {"workspace": str(workspace), "url": "file:///tmp/private.txt"},
        )
        + _request("health.ping", "b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
        + _request("shutdown", "c0e5b9b6-4df6-47c5-92ec-0ab1e18b795d")
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 0
    output.seek(0)
    assert json.loads(read_frame(output))["type"] == "ready"
    responses = {
        msg["id"]: msg
        for msg in (json.loads(read_frame(output)), json.loads(read_frame(output)))
    }
    error = responses[_ID]
    assert error["diagnostics"] == [
        {"code": "DF911", "severity": "ERROR", "summary": "PLUGIN_URL_UNSUPPORTED"}
    ]
    assert responses["b0e5b9b6-4df6-47c5-92ec-0ab1e18b795d"]["result"] == {
        "state": "healthy", "dataforge_version": "0.7.1"
    }
    assert json.loads(read_frame(output))["result"] == {"state": "stopping"}


def test_unexpected_dispatch_error_preserves_request_id(monkeypatch) -> None:
    class FailingAdapter:
        def __init__(self) -> None:
            pass

        def close(self) -> None:
            pass

        def dispatch(self, _request) -> None:
            raise RuntimeError("private failure detail")

    monkeypatch.setattr("dataforge_workbench.desktop.__main__.DesktopAdapter", FailingAdapter)
    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + _request("health.ping", _ID)
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 1
    output.seek(0)
    read_frame(output)
    error = json.loads(read_frame(output))
    assert error["id"] == _ID
    assert error["diagnostics"] == [
        {"code": "DF629", "severity": "ERROR", "summary": "DESKTOP_INTERNAL_ERROR"}
    ]
    assert "private failure detail" not in json.dumps(error)


def test_invalid_handshake_fails_without_reporting_untrusted_content() -> None:
    incoming = io.BytesIO(encode_frame(b'{"protocol":"secret","type":"hello"}'))
    output = io.BytesIO()

    assert serve(incoming, output) == 2

    output.seek(0)
    error = json.loads(read_frame(output))
    assert error["diagnostics"][0]["code"] == "DF614"
    assert "secret" not in json.dumps(error)


def test_read_line_with_timeout_supports_non_posix_pipe_streams(monkeypatch) -> None:
    import time

    from dataforge_workbench.desktop.adapter import DesktopAdapter

    monkeypatch.setattr("dataforge_workbench.desktop.adapter.os.name", "nt")
    stream = io.BytesIO(b'{"ok":true}\n')
    assert DesktopAdapter._read_line_with_timeout(stream, 1.0, 1024) == b'{"ok":true}\n'

    class HangingStream:
        def readline(self, _limit: int) -> bytes:
            time.sleep(0.3)
            return b""

    try:
        DesktopAdapter._read_line_with_timeout(HangingStream(), 0.05, 1024)
    except ProtocolFault as fault:
        assert fault.code == "DF027"
    else:
        raise AssertionError("expected DF027 timeout on hanging non-POSIX stream")
