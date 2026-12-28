"""Regression tests for atomic temp files, download sinks, and RPC destination validation."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import PROTOCOL_VERSION, parse_request
from dataforge_workbench.labs.budget_optimizer import BudgetCap, BudgetOptimizer
from dataforge_workbench.labs.experiment_editor import ExperimentEditor
from dataforge_workbench.labs.node_graph import NodeGraph
from dataforge_workbench.labs.notebook_sync import export_workspace_to_notebook
from dataforge_workbench.security.paths import (
    atomic_write_text,
    validate_local_destination,
)
from dataforge_workbench.studio import kaggle as kaggle_mod
from dataforge_workbench.studio import local, recipes_advanced
from dataforge_workbench.studio.colab import ColabApiClient, _handle_oauth_callback_path
from dataforge_workbench.studio.huggingface import HuggingFaceHubClient
from dataforge_workbench.studio.kaggle import KaggleApiClient
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.models import (
    atomic_write_text as studio_atomic_write_text,
)
from dataforge_workbench.studio.service import StudioService


def _predictable_tmp(target: Path) -> Path:
    return target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _assert_victim_untouched(victim: Path, target: Path) -> None:
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"
    assert not target.is_symlink()


def test_atomic_write_text_ignores_preplanted_predictable_temp_symlink(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    target = tmp_path / "config.json"
    _predictable_tmp(target).symlink_to(victim)

    atomic_write_text(target, "SAFE")
    assert target.read_text(encoding="utf-8") == "SAFE"
    assert not target.is_symlink()
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    victim2 = tmp_path / "victim2.txt"
    victim2.write_text("ORIGINAL", encoding="utf-8")
    target2 = tmp_path / "studio-config.json"
    _predictable_tmp(target2).symlink_to(victim2)
    studio_atomic_write_text(target2, "SAFE2")
    assert target2.read_text(encoding="utf-8") == "SAFE2"
    assert victim2.read_text(encoding="utf-8") == "ORIGINAL"


def test_fixed_tmp_writers_do_not_follow_symlinks(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")

    recipe = tmp_path / "recipe.json"
    (tmp_path / "recipe.json.tmp").symlink_to(victim)
    recipes_advanced.save_and_reload_recipe({"a": 1}, recipe)
    assert not recipe.is_symlink()
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    graph_path = tmp_path / "dag.json"
    (tmp_path / "dag.json.tmp").symlink_to(victim)
    NodeGraph().save(graph_path)
    assert not graph_path.is_symlink()
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    editor_path = tmp_path / "editor.json"
    (tmp_path / "editor.json.tmp").symlink_to(victim)
    ExperimentEditor({"lr": 1e-4}).save(editor_path)
    assert not editor_path.is_symlink()
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    budget_path = tmp_path / "budget.json"
    (tmp_path / "budget.json.tmp").symlink_to(victim)
    BudgetOptimizer(BudgetCap(max_wall_seconds=5.0, max_memory_mb=2000.0, max_trials=1)).export_history(
        budget_path
    )
    assert not budget_path.is_symlink()
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    notebook = tmp_path / "sync.ipynb"
    (tmp_path / "sync.ipynb.tmp").symlink_to(victim)
    export_workspace_to_notebook({"config": {"a": 1}, "logs": [], "results": {}}, notebook)
    assert not notebook.is_symlink()
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


def test_kaggle_download_ignores_part_symlink_and_caps_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    dest = tmp_path / "output.bin"
    dest.with_name(f".{dest.name}.part").symlink_to(victim)

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
        return 200, {}, b"KAGGLE_PAYLOAD"

    client = KaggleApiClient(creds={"auth_type": "bearer", "token": "x"}, transport=transport)
    returned, sha, size = client.download_output_file("https://www.kaggle.com/api/v1/x", dest)
    assert returned == dest
    assert dest.read_bytes() == b"KAGGLE_PAYLOAD"
    assert sha.startswith("sha256:") and size == len(b"KAGGLE_PAYLOAD")
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    class OversizedResponse:
        status = 200

        def __init__(self) -> None:
            self.headers: dict[str, str] = {}
            self.sent = 0

        def read(self, n: int = -1) -> bytes:
            if self.sent > 100_000:
                return b""
            chunk = b"x" * min(n, 128)
            self.sent += len(chunk)
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Opener:
        def open(self, req, timeout=None):
            return OversizedResponse()

    monkeypatch.setattr(kaggle_mod.urllib.request, "build_opener", lambda *a, **k: Opener())
    with pytest.raises(StudioError) as exc_info:
        kaggle_mod._download_kaggle_bytes("https://www.kaggle.com/api/v1/file", {}, timeout=5.0, max_bytes=1024)
    assert "exceeds download cap" in exc_info.value.message


def test_colab_download_streaming_and_fallback_use_private_temp(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")

    dest = tmp_path / "model.gguf"
    _predictable_tmp(dest).symlink_to(victim)

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        return 200, {"Content-Length": "5"}, b"HELLO"

    client = ColabApiClient("tok", transport=transport)
    info = client.download_file_to_path(
        {"url": "https://rt-dl.prod.colab.dev", "token": "t"},
        "content/model.gguf",
        dest,
    )
    assert info["size_bytes"] == 5
    assert dest.read_bytes() == b"HELLO"
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"

    victim2 = tmp_path / "victim2.txt"
    victim2.write_text("ORIGINAL", encoding="utf-8")
    dest2 = tmp_path / "fallback.bin"
    _predictable_tmp(dest2).symlink_to(victim2)

    def fallback_client(method: str, url: str, headers: dict[str, str], body: bytes | None):
        return 404, {}, b""

    client2 = ColabApiClient("tok", transport=fallback_client)
    client2.download_file_from_jupyter = MagicMock(return_value=b"FALLBACK")  # type: ignore[method-assign]
    info2 = client2.download_file_to_path(
        {"url": "https://rt-dl.prod.colab.dev", "token": "t"},
        "content/model.gguf",
        dest2,
    )
    assert info2["transfer_mode"] == "jupyter_contents"
    assert dest2.read_bytes() == b"FALLBACK"
    assert victim2.read_text(encoding="utf-8") == "ORIGINAL"


def test_local_run_ignores_predictable_script_and_upload_symlinks(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    script_path = work / "local_job.py"
    _predictable_tmp(script_path).symlink_to(victim)
    upload_path = work / "data.txt"
    _predictable_tmp(upload_path).symlink_to(victim)

    result = local.run_local_script(
        script="print('hi')",
        work_dir=work,
        uploads=[("data.txt", b"UPLOADED")],
        python_executable=__import__("sys").executable,
        sandbox_policy=local.SandboxPolicy(
            workspace_dir=tmp_path,
            writable_dirs=(work,),
            readable_dirs=(work,),
            allow_network=False,
            mode="off",
        ),
    )
    assert "script" in result or result.get("ok") is None or isinstance(result, dict)
    assert "print" in script_path.read_text(encoding="utf-8")
    assert upload_path.read_bytes() == b"UPLOADED"
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


def test_huggingface_resume_download_rejects_symlinked_part(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    dest = tmp_path / "weights.bin"
    part = tmp_path / f".{dest.name}.part"
    part.symlink_to(victim)

    class Response:
        status = 200

        def __init__(self) -> None:
            self.headers = {"Content-Length": "5"}
            self.buf = b"HELLO"

        def read(self, n: int = -1) -> bytes:
            if not self.buf:
                return b""
            out, self.buf = self.buf[:n], self.buf[n:]
            return out

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    client = HuggingFaceHubClient(token="tok")
    client._open_request = lambda *a, **k: Response()  # type: ignore[method-assign]
    with pytest.raises(StudioError) as exc_info:
        client._download_one_file(
            repo_id="org/model",
            revision="0" * 40,
            kind="model",
            rfilename="weights.bin",
            dest_path=dest,
            resume=True,
        )
    assert "Unsafe Hugging Face partial" in exc_info.value.message
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"
    assert part.is_symlink()


def _service_with_active_colab(tmp_path: Path) -> tuple[StudioService, MagicMock]:
    svc = StudioService(tmp_path / "ws")
    svc._save_active_runtime(
        {
            "runtime_name": "runtimes/r-warm",
            "spec_id": "gpu_t4",
            "started_at": "2026-12-26T00:00:00Z",
            "last_used_at": "2026-12-26T00:00:00Z",
            "connection_info": {"url": "https://example.colab.test", "token": "tok"},
        }
    )
    fake = MagicMock()
    fake.download_file_to_path.return_value = {"path": "x", "size_bytes": 1, "sha256": "a" * 64}
    svc._colab_client_factory = lambda _tok: fake
    svc.token_store.ensure_fresh_access_token = MagicMock(return_value="tok-test")
    return svc, fake


def test_colab_download_file_rejects_relative_traversal_and_symlink_destinations(tmp_path: Path) -> None:
    svc, fake = _service_with_active_colab(tmp_path)
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    symlink_dest = tmp_path / "link.zip"
    symlink_dest.symlink_to(victim)
    dir_dest = tmp_path / "existing_dir"
    dir_dest.mkdir()
    ancestor_link = tmp_path / "linked_dir"
    ancestor_link.symlink_to(tmp_path, target_is_directory=True)
    outside_file = tmp_path / "outside" / "nested.zip"

    for bad in (
        "relative/a.zip",
        str(tmp_path / ".." / "escape.zip"),
        str(symlink_dest),
        str(dir_dest),
        str(ancestor_link / "nested.zip"),
        str(tmp_path / "with\x00nul.zip"),
    ):
        with pytest.raises(StudioError) as exc_info:
            svc.colab_download_file(remote_path="/content/a.zip", destination=bad)
        assert exc_info.value.code == "DF618"
    fake.download_file_to_path.assert_not_called()

    with pytest.raises(ValueError):
        validate_local_destination("relative/a.zip")
    with pytest.raises(ValueError):
        validate_local_destination(symlink_dest)

    dest = tmp_path / "downloads" / "adapter.zip"
    res = svc.colab_download_file(remote_path="/content/a.zip", destination=str(dest))
    assert res["ok"] is True
    fake.download_file_to_path.assert_called_once()
    passed_dest = fake.download_file_to_path.call_args.args[2]
    assert passed_dest == dest
    assert not outside_file.exists()


def test_protocol_rejects_relative_download_destination(tmp_path: Path) -> None:
    payload = {
        "protocol": PROTOCOL_VERSION,
        "type": "request",
        "id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
        "method": "studio.colab.download_file",
        "payload": {
            "workspace": str(tmp_path),
            "remote_path": "/content/a.zip",
            "destination": "relative/a.zip",
        },
    }
    with pytest.raises(ProtocolFault):
        parse_request(json.dumps(payload).encode())
    payload["payload"]["destination"] = str(tmp_path / "a.zip")
    assert parse_request(json.dumps(payload).encode()).method == "studio.colab.download_file"
    with pytest.raises(ProtocolFault):
        DesktopAdapter._path(str(tmp_path / ".." / "escape.zip"))
    with pytest.raises(ProtocolFault):
        DesktopAdapter._path(123)


def test_colab_login_does_not_follow_global_oauth_client_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    link = tmp_path / "google_oauth_client.json"
    link.symlink_to(victim)
    monkeypatch.setenv("DATAFORGE_GLOBAL_OAUTH_CLIENT", str(link))
    client_file = tmp_path / "client.json"
    client_file.write_text(
        json.dumps({"installed": {"client_id": "cid-123.apps.googleusercontent.com", "client_secret": "SECRET-XYZ"}}),
        encoding="utf-8",
    )

    class StopAfterWrite(Exception):
        pass

    def bad_server(*args, **kwargs):
        raise StopAfterWrite()

    svc = StudioService(tmp_path / "ws")
    with pytest.raises(StopAfterWrite):
        svc.colab_login(client_id_file=str(client_file), open_browser=False, server_factory=bad_server)

    assert victim.read_text(encoding="utf-8") == "ORIGINAL"
    assert not link.is_symlink()
    assert json.loads(link.read_text(encoding="utf-8"))["installed"]["client_id"] == "cid-123.apps.googleusercontent.com"
    if os.name != "nt":
        assert stat.S_IMODE(link.stat().st_mode) == 0o600


def test_oauth_callback_state_mismatch_and_non_ascii_state() -> None:
    status, _, code, error = _handle_oauth_callback_path(
        "/callback?state=wrong&code=abc",
        expected_state="expected-state",
    )
    assert status == 400 and code is None and error is not None and "state mismatch" in error.lower()

    status, _, code, error = _handle_oauth_callback_path(
        "/callback?state=%C3%A9&code=abc",
        expected_state="expected-state",
    )
    assert status == 400 and code is None and error is not None

    status, _, code, error = _handle_oauth_callback_path(
        "/callback?state=expected-state&code=abc",
        expected_state="expected-state",
    )
    assert status == 200 and code == "abc" and error is None
