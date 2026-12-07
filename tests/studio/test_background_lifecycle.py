from __future__ import annotations

import json
import subprocess
import sys
import threading

import pytest

from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.studio import StudioError, StudioService


def _launch(service):
    return service.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct", records=[{"input": "Q", "output": "A"}],
        execution_mode="local", async_mode=True,
    )["run"]["run_id"]


def test_async_finetuning_survives_immediate_caller_exit(tmp_path):
    script = """
import json, sys, time
from dataforge_workbench.studio import StudioService

def runner(**kwargs):
    time.sleep(0.2)
    return {"events": [], "local_compute": True}

service = StudioService(sys.argv[1], local_runner=runner)
result = service.finetune_launch(
    base_model="Qwen/Qwen2.5-0.5B-Instruct", records=[{"input": "Q", "output": "A"}],
    execution_mode="local", async_mode=True,
)
print(json.dumps(result["run"]["run_id"]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=15, check=True,
    )
    run_id = json.loads(result.stdout.strip())
    assert StudioService(tmp_path)._load_run(run_id).status == "completed"


@pytest.mark.parametrize("fail", [False, True])
def test_adapter_close_waits_for_finetuning_to_persist_terminal_status(tmp_path, fail):
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()
    errors = []

    def runner(**kwargs):
        started.set()
        assert release.wait(3)
        if fail:
            raise RuntimeError("fixture failure")
        return {"events": [], "local_compute": True}

    service = StudioService(tmp_path, local_runner=runner)
    run_id = _launch(service)
    adapter = DesktopAdapter(start_workers=False)

    def close():
        try:
            adapter.close()
        except Exception as exc:
            errors.append(exc)
        finally:
            closed.set()

    closer = threading.Thread(target=close)
    try:
        assert started.wait(3)
        assert service.wait_for_background_jobs(timeout_s=0) is False
        closer.start()
        assert not closed.wait(0.05)
    finally:
        release.set()
        if closer.ident is not None:
            closer.join(3)
        service.wait_for_background_jobs(timeout_s=3)
    assert not errors
    assert closed.is_set()
    assert service._load_run(run_id).status == ("failed" if fail else "completed")
    assert service.wait_for_background_jobs(timeout_s=0) is True


def test_finetuning_thread_start_failure_clears_tracking_and_persists_failure(tmp_path, monkeypatch):
    service = StudioService(tmp_path, local_runner=lambda **kwargs: pytest.fail("must not execute"))

    def cannot_start(_thread):
        raise RuntimeError("fixture cannot start thread")

    monkeypatch.setattr(threading.Thread, "start", cannot_start)
    with pytest.raises(StudioError, match="worker could not start"):
        _launch(service)
    assert service.runs_list()["runs"][0]["status"] == "failed"
    assert service.wait_for_background_jobs(timeout_s=0) is True
