from __future__ import annotations

import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import pytest

from dataforge_workbench.desktop.capability_worker import _read_request


def _request(**fields: object) -> bytes:
    import json

    return json.dumps(fields, separators=(",", ":")).encode() + b"\n"


@pytest.mark.parametrize(
    "payload",
    [
        b'{"operation":"run","workspace":"relative","state_db":"/state","artifact_root":"/artifacts","job_id":"j"}\n',
        b'{"operation":"submit","workspace":"/w","state_db":"/s","artifact_root":"/a","profile":"arbitrary","materialization_id":"m"}\n',
        b'{"operation":"run","workspace":"/w","state_db":"/s","artifact_root":"/a","job_id":"j","command":"sh"}\n',
        b'{"operation":"run","operation":"submit","workspace":"/w","state_db":"/s","artifact_root":"/a","job_id":"j"}\n',
    ],
)
def test_capability_worker_rejects_invalid_or_expansive_requests(payload: bytes) -> None:
    with pytest.raises((TypeError, ValueError)):
        _read_request(BytesIO(payload))


def test_capability_worker_request_has_a_fixed_byte_limit() -> None:
    payload = b"{" + b" " * (64 * 1024) + b"}\n"
    with pytest.raises(ValueError):
        _read_request(BytesIO(payload))


def test_optional_packages_are_loaded_only_in_the_child_process(tmp_path: Path) -> None:
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    (site_packages / "capability_marker.py").write_text('VALUE = "isolated"\n', encoding="utf-8")
    source_root = Path(__file__).resolve().parents[2] / "src"
    code = (
        "import sys; from dataforge_workbench.desktop.capability_worker import _activate_site_packages; "
        "_activate_site_packages([sys.argv[1]]); import capability_marker; "
        "print(capability_marker.VALUE)"
    )
    environment = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(source_root),
    }
    result = subprocess.run(
        [sys.executable, "-c", code, str(site_packages)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=environment,
        timeout=10,
        check=False,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "isolated"
    assert "capability_marker" not in sys.modules
