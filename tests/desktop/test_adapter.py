from __future__ import annotations

import pytest

from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.protocol import ProtocolFault, parse_request


def _parsed(method: str, payload: dict[str, object] | None = None):
    import json

    return parse_request(
        json.dumps(
            {
                "protocol": "dataforge.desktop.v1",
                "type": "request",
                "id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
                "method": method,
                "payload": payload or {},
            }
        ).encode()
    )


def test_health_ping_reports_bounded_backend_health() -> None:
    result = DesktopAdapter().dispatch(_parsed("health.ping"))
    assert result["state"] == "healthy"
    assert result["dataforge_version"]
    assert all("path" not in key.lower() for key in result)


def test_workspace_check_is_read_only_and_truthfully_not_selected(tmp_path) -> None:
    before = tuple(tmp_path.iterdir())
    result = DesktopAdapter().dispatch(
        parse_request(
            b'{"protocol":"dataforge.desktop.v1","type":"request",'
            b'"id":"a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",'
            b'"method":"workspace.check","payload":{"workspace":null}}'
        )
    )
    after = tuple(tmp_path.iterdir())

    assert result == {"state": "not_selected"}
    assert after == before


def test_shutdown_returns_bounded_acknowledgement() -> None:
    result = DesktopAdapter().dispatch(_parsed("shutdown"))
    assert result == {"state": "stopping"}


def test_adapter_rejects_unknown_method_before_any_backend_work() -> None:
    adapter = DesktopAdapter()
    with pytest.raises(ProtocolFault) as exc_info:
        adapter.dispatch(_parsed("start_job"))
    assert exc_info.value.code == "DF619"


def test_worker_tracking_uses_workspace_identity_and_job_id(tmp_path, monkeypatch):
    import dataforge_workbench.desktop.adapter as module
    started = []
    class Worker:
        def __init__(self, **kwargs):
            self.target = kwargs["target"]
        def start(self):
            started.append(self)
        def is_alive(self):
            return True
    monkeypatch.setattr(module.threading, "Thread", Worker)
    adapter = DesktopAdapter()
    monkeypatch.setattr(adapter, "_persisted_profile", lambda *a: "text")
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(first, target_is_directory=True)
    adapter._start_worker(first, "identical-job")
    adapter._start_worker(second, "identical-job")
    adapter._start_worker(alias, "identical-job")
    assert len(started) == 2
    assert adapter._worker_is_active(first, "identical-job")
    assert adapter._worker_is_active(second, "identical-job")
    assert not adapter._worker_is_active(tmp_path / "third", "identical-job")
