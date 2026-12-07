from __future__ import annotations

import io

from dataforge_workbench.plugins.models import PLUGIN_API_VERSION, PLUGIN_PROTOCOL, PluginError
from dataforge_workbench.plugins.protocol import encode_frame, read_frame
from dataforge_workbench.plugins.sdk import serve

_ID = "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"


def _frame(message: dict[str, object]) -> bytes:
    return encode_frame(message)


def test_sdk_handshake_capabilities_process_error_and_shutdown() -> None:
    process_id = "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    fail_id = "c6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    incoming = io.BytesIO(
        _frame({"protocol": PLUGIN_PROTOCOL, "type": "hello", "api_version": PLUGIN_API_VERSION})
        + _frame({"protocol": PLUGIN_PROTOCOL, "type": "request", "id": _ID, "operation": "capabilities", "payload": {}})
        + _frame({"protocol": PLUGIN_PROTOCOL, "type": "request", "id": process_id, "operation": "process", "payload": {"text": "hello"}})
        + _frame({"protocol": PLUGIN_PROTOCOL, "type": "request", "id": fail_id, "operation": "fail", "payload": {}})
        + _frame({"protocol": PLUGIN_PROTOCOL, "type": "shutdown", "id": "d6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"})
    )
    output = io.BytesIO()

    def handler(operation: str, payload: dict[str, object]) -> dict[str, object]:
        if operation == "process":
            return {"text": str(payload["text"]).upper()}
        raise PluginError("url_unsupported")

    assert serve(handler, capabilities={"transform"}, input_stream=incoming, output_stream=output) == 0
    output.seek(0)
    messages = []
    while (frame := read_frame(output)) is not None:
        messages.append(frame)
    assert messages[0] == {
        "protocol": PLUGIN_PROTOCOL, "type": "ready", "api_version": PLUGIN_API_VERSION,
    }
    assert messages[1]["result"] == {"capabilities": ["transform"]}
    assert messages[2]["result"] == {"text": "HELLO"}
    assert messages[3]["error"] == "url_unsupported"
    assert messages[4] == {"protocol": PLUGIN_PROTOCOL, "type": "stopped"}


def test_sdk_rejects_malformed_handshake_without_emitting_ready() -> None:
    incoming = io.BytesIO(_frame({"protocol": PLUGIN_PROTOCOL, "type": "hello", "api_version": 99}))
    output = io.BytesIO()

    assert serve(lambda _operation, _payload: {}, capabilities=set(), input_stream=incoming, output_stream=output) == 2
    assert output.getvalue() == b""
