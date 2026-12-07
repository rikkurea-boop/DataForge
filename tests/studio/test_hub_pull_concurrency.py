import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from dataforge_workbench.studio.huggingface import HuggingFaceHubClient


REVISION = "a" * 40


class FixtureHub(HuggingFaceHubClient):
    def list_tree(self, *args, **kwargs):
        return [{"type": "file", "path": "train.txt"}]

    def _download_one_file(self, **kwargs):
        path = kwargs["dest_path"]
        path.write_text("fixture", encoding="utf-8")
        return {"path": "train.txt", "size": 7, "sha256": "fixture"}


def test_same_process_pulls_use_independent_staging_and_leave_complete_artifact(tmp_path):
    barrier = threading.Barrier(2)
    seen = []

    class Hub(FixtureHub):
        def _download_one_file(self, **kwargs):
            seen.append(kwargs["dest_path"].parent)
            barrier.wait(timeout=3)
            return super()._download_one_file(**kwargs)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(Hub().pull, "demo/data", REVISION, tmp_path, kind="dataset") for _ in range(2)]
        results = [future.result(timeout=5) for future in futures]
    assert len(set(seen)) == 2
    final = Path(results[0]["local_dir"])
    assert (final / "train.txt").read_text() == "fixture"
    assert json.loads((final / "manifest.json").read_text())["revision"] == REVISION
    assert not list((tmp_path / ".staging").iterdir())


def test_failed_promotion_restores_previous_destination(tmp_path, monkeypatch):
    hub = FixtureHub()
    previous = hub.pull("demo/data", REVISION, tmp_path, kind="dataset")
    final = Path(previous["local_dir"])
    (final / "train.txt").write_text("previous")
    before = (final / "manifest.json").read_bytes()
    replace = os.replace

    def fail_promotion(source, destination, *args, **kwargs):
        if Path(destination) == final and not Path(source).name.endswith(".previous"):
            raise OSError("fixture promotion failed")
        return replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_promotion)
    with pytest.raises(OSError, match="promotion failed"):
        hub.pull("demo/data", REVISION, tmp_path, kind="dataset")
    assert (final / "train.txt").read_text() == "previous"
    assert (final / "manifest.json").read_bytes() == before
    assert not list((tmp_path / ".staging").iterdir())


def test_destination_promotion_lock_is_shared_across_processes(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    replace = os.replace
    marker = tmp_path / "child-downloaded"
    final = tmp_path / "datasets" / f"demo--data--{REVISION[:12]}"

    def paused_promotion(source, destination, *args, **kwargs):
        if Path(destination) == final:
            entered.set()
            assert release.wait(5)
        return replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", paused_promotion)
    script = """
import sys
from pathlib import Path
from dataforge_workbench.studio.huggingface import HuggingFaceHubClient
class Hub(HuggingFaceHubClient):
    def list_tree(self, *args, **kwargs):
        return [{"type": "file", "path": "train.txt"}]
    def _download_one_file(self, **kwargs):
        kwargs["dest_path"].write_text("fixture")
        Path(sys.argv[2]).touch()
        return {"path": "train.txt", "size": 7, "sha256": "fixture"}
Hub().pull("demo/data", "a" * 40, Path(sys.argv[1]), kind="dataset")
"""
    child = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(FixtureHub().pull, "demo/data", REVISION, tmp_path, kind="dataset")
        try:
            assert entered.wait(3)
            child = subprocess.Popen([sys.executable, "-c", script, str(tmp_path), str(marker)], stderr=subprocess.PIPE)
            deadline = time.monotonic() + 3
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert marker.exists()
            with pytest.raises(subprocess.TimeoutExpired):
                child.wait(timeout=0.1)
        finally:
            release.set()
            if child is not None:
                _, stderr = child.communicate(timeout=5)
        first.result(timeout=5)
    assert child.returncode == 0, stderr.decode()
    assert (final / "train.txt").read_text() == "fixture"
    assert (final / "manifest.json").is_file()
