from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from dataforge_workbench.desktop.protocol import PROTOCOL_VERSION, encode_frame, read_frame


def test_real_module_process_keeps_stdout_protocol_only() -> None:
    repository_root = Path(__file__).parents[2]
    environment = {
        "PYTHONPATH": str(repository_root / "src"),
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
    }
    request_id = "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    shutdown_id = "b6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
    messages = [
        {"protocol": PROTOCOL_VERSION, "type": "hello"},
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": request_id,
            "method": "health.ping",
            "payload": {},
        },
        {
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": shutdown_id,
            "method": "shutdown",
            "payload": {},
        },
    ]
    input_bytes = b"".join(
        encode_frame(json.dumps(message, separators=(",", ":")).encode())
        for message in messages
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "dataforge_workbench.desktop"],
        cwd=repository_root,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    stdout, stderr = process.communicate(input_bytes, timeout=5)
    assert process.returncode == 0
    assert stderr == b""

    from io import BytesIO

    output = BytesIO(stdout)
    ready = json.loads(read_frame(output))
    health = json.loads(read_frame(output))
    shutdown = json.loads(read_frame(output))
    assert read_frame(output) is None
    assert ready == {
        "protocol": PROTOCOL_VERSION,
        "type": "ready",
        "dataforge_version": "0.6.1",
    }
    assert health["type"] == "response" and health["id"] == request_id
    assert health["result"] == {"state": "healthy", "dataforge_version": "0.6.1"}
    assert shutdown["id"] == shutdown_id
    assert shutdown["result"] == {"state": "stopping"}


def test_desktop_adapter_import_does_not_load_optional_runtime_modules() -> None:
    import importlib

    importlib.import_module("dataforge_workbench.desktop")
    optional_roots = {"argilla", "docling", "faster_whisper", "torch", "transformers"}
    assert not optional_roots.intersection(sys.modules)
