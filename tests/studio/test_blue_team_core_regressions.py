"""Regression coverage for Team 1B / 2A Python trust boundaries and recovery."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import struct
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.security import paths, sandbox, secrets, supply_chain
from dataforge_workbench.studio import local
from dataforge_workbench.studio.compute import ColabComputeBackend, ComputeLaunchRequest
from dataforge_workbench.studio.huggingface import HuggingFaceHubClient, _StripAuthRedirectHandler
from dataforge_workbench.studio.models import ColabConfig, StudioError
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.ssh import _safe_remote_rel_path
from dataforge_workbench.studio.telemetry import format_dataforge_event
from dataforge_workbench.studio.weights import _extract_vector_values


@pytest.mark.parametrize("name", ["CON", "nul.txt", "dir/PRN.json", "COM1.log", "LPT9", "aux", "a. /x", "a.", "a ", "x\x1fy", "x\x7fy"])
def test_portable_paths_reject_windows_aliases(name):
    with pytest.raises(ValueError):
        paths.external_relative_path(name)
    with pytest.raises(StudioError) as error:
        _safe_remote_rel_path(name)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("name", ["C:/escape", "C:escape", "dir/C:/escape", "\\\\server\\share\\escape"])
def test_ssh_upload_names_reject_windows_drives(name):
    with pytest.raises(StudioError) as error:
        _safe_remote_rel_path(name)
    assert error.value.code == "DF618"


def test_local_requires_kernel_filesystem_sandbox_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("DATAFORGE_SANDBOX_MODE", raising=False)
    if os.name != "nt":
        monkeypatch.setattr(sandbox.sys, "platform", "unsupported")
    monkeypatch.setattr(local, "_collect_local_cache_dirs", lambda: (tmp_path / "cache",) * 4)
    with pytest.raises(RuntimeError, match="sandbox is unavailable"):
        local.run_local_script(script="raise AssertionError('executed')", uploads=[], work_dir=tmp_path / "run", python_executable=sys.executable)


def test_local_explicit_sandbox_override_remains_available(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.sys, "platform", "unsupported")
    monkeypatch.setattr(local, "_collect_local_cache_dirs", lambda: (tmp_path / "cache",) * 4)
    result = local.run_local_script(script="print('fixture')", uploads=[], work_dir=tmp_path / "run", python_executable=sys.executable,
        sandbox_policy=sandbox.SandboxPolicy(tmp_path, mode="off"))
    assert result["sandbox"]["engine"] == "disabled"


@pytest.mark.skipif(os.name != "posix", reason="descriptor traversal requires POSIX")
@pytest.mark.parametrize("directory", [False, True])
def test_local_collection_uses_work_handle_after_ancestor_swap(tmp_path, monkeypatch, directory):
    monkeypatch.setenv("DATAFORGE_SANDBOX_MODE", "off")
    monkeypatch.setattr(local, "_collect_local_cache_dirs", lambda: (tmp_path / "cache",) * 4)
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    outside.mkdir()
    name = "adapter" if directory else "adapter.zip"
    if directory:
        (outside / name).mkdir()
        (outside / name / "model").write_bytes(b"private")
        setup = "p.mkdir(); (p/'model').write_bytes(b'safe')"
    else:
        (outside / name).write_bytes(b"private")
        setup = "p.write_bytes(b'safe')"
    event = format_dataforge_event("training_completed", adapter_zip_path=name)
    script = f"from pathlib import Path\np=Path({name!r})\n{setup}\nprint({event!r})"

    def on_stage(stage):
        if stage == "downloading_adapter":
            work.rename(tmp_path / "original")
            work.symlink_to(outside, target_is_directory=True)

    result = local.run_local_script(script=script, uploads=[], work_dir=work, python_executable=sys.executable,
        download_dir=tmp_path / "output", on_stage=on_stage)
    output = Path(result["downloaded_artifacts"]["adapter_zip_path"])
    assert (output / "model" if directory else output).read_bytes() == b"safe"


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="POSIX process groups require os.killpg")
def test_terminate_worker_group_even_after_leader_exit(monkeypatch):
    calls = []
    monkeypatch.setattr(local.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    proc = SimpleNamespace(pid=23456, poll=lambda: 0, kill=lambda: pytest.fail("group kill required"))
    local.terminate_local_process_tree(proc)
    assert calls == [(23456, 9)]


@pytest.mark.skipif(not hasattr(os, "O_PATH"), reason="Linux path-only directory handles")
def test_artifact_store_can_traverse_ancestors_without_listing_access(tmp_path, monkeypatch):
    store = LocalArtifactStore(tmp_path / "artifacts")
    original_open = os.open

    def restricted_open(path, flags, *args, **kwargs):
        if flags & os.O_DIRECTORY and not flags & os.O_PATH:
            raise PermissionError("directory listings are forbidden")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(paths.os, "open", restricted_open)
    writer = store.put_temp()
    writer.write(b"safe")
    writer.close()
    ref = store.publish_atomic(writer, artifact_id="fixture")
    with store.open(ref) as stream:
        assert stream.read() == b"safe"

    alias = tmp_path / "alias"
    alias.symlink_to(store.objects_dir, target_is_directory=True)
    with pytest.raises(OSError):
        paths.open_artifact_file(alias / store._path_for_id(ref.artifact_id).name)


@pytest.mark.skipif(os.name != "posix", reason="descriptor traversal requires POSIX")
def test_snapshot_cannot_be_redirected_by_ancestor_swap(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "weights").write_bytes(b"safe")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "weights").write_bytes(b"private")
    original_open = os.open

    def swap(name, flags, *args, **kwargs):
        if name == "weights" and kwargs.get("dir_fd") is not None:
            parent.rename(tmp_path / "previous")
            parent.symlink_to(outside, target_is_directory=True)
        return original_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(paths.os, "open", swap)
    paths.snapshot_artifact(parent / "weights", tmp_path / "snapshot")
    assert (tmp_path / "snapshot").read_bytes() == b"safe"


class Response(io.BytesIO):
    def __init__(self, payload=b""):
        super().__init__(json.dumps(payload).encode() if isinstance(payload, dict) else payload)


def safetensors_bytes():
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(header)) + header + bytes(4)


@pytest.mark.parametrize("mode", ["regular", "lfs"])
def test_hf_uploads_private_snapshot_after_source_replacement(tmp_path, mode):
    original = safetensors_bytes()
    source = tmp_path / "model.safetensors"
    source.write_bytes(original)
    uploaded = []
    snapshots = []

    def opener(req):
        if req.full_url.endswith("/api/repos/create"):
            # Source is replaced before preupload/hash-consuming commit and LFS transfer.
            source.unlink()
            source.symlink_to(tmp_path / "secret")
            (tmp_path / "secret").write_bytes(b"private")
            return Response({})
        if "/preupload/" in req.full_url:
            return Response({"files": [{"path": source.name, "uploadMode": mode}]})
        if req.full_url.endswith("/objects/batch"):
            oid = hashlib.sha256(original).hexdigest()
            return Response({"objects": [{"oid": oid, "actions": {"upload": {"href": "https://upload.example/file"}}}]})
        if req.get_method() == "PUT":
            snapshots.append(Path(req.data.name) if isinstance(req.data.name, str) else None)
            uploaded.append(req.data.read())
            assert req.get_header("Authorization") is None
            return Response()
        if "/commit/" in req.full_url:
            if mode == "regular":
                lines = [json.loads(line) for line in req.data.splitlines()]
                uploaded.append(base64.b64decode(lines[1]["value"]["content"]))
            return Response({})
        pytest.fail(req.full_url)

    HuggingFaceHubClient("hf_fixture_token", opener=opener).push("owner/model", [(source.name, source)])
    assert uploaded == [original]
    assert all(path is None or not path.exists() for path in snapshots)


@pytest.mark.parametrize("port,authorized", [(443, True), (444, False)])
def test_hf_redirect_auth_is_bound_to_full_origin(port, authorized):
    import urllib.request
    handler = _StripAuthRedirectHandler(allowed_auth_hosts=frozenset({"huggingface.co"}))
    req = urllib.request.Request("https://huggingface.co/a", headers={"Authorization": "Bearer fixture"})
    redirected = handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, f"https://huggingface.co:{port}/b")
    assert (redirected.get_header("Authorization") is not None) is authorized
    client = HuggingFaceHubClient("fixture")
    assert ("Authorization" in client._auth_headers(f"https://huggingface.co:{port}/b")) is authorized


@pytest.mark.parametrize("where", ["root", "ancestor", "descendant"])
def test_supply_chain_rejects_windows_reparse_points(tmp_path, monkeypatch, where):
    root = tmp_path / "model"
    root.mkdir()
    weights = root / "model.safetensors"
    weights.write_bytes(safetensors_bytes())
    flagged = {"root": root, "ancestor": tmp_path, "descendant": weights}[where]
    original_lstat = Path.lstat

    def lstat(path, *args, **kwargs):
        metadata = original_lstat(path, *args, **kwargs)
        return SimpleNamespace(st_mode=metadata.st_mode, st_file_attributes=0x400) if path == flagged else metadata

    monkeypatch.setattr(Path, "lstat", lstat)
    assert supply_chain.scan_model_artifact(root)["blocked"]
    if where != "descendant":
        with pytest.raises(StudioError):
            StudioService(tmp_path / "workspace")._collect_safe_dir_uploads(root)


def test_colab_runtime_uses_workspace_secret_vault(tmp_path):
    service = StudioService(tmp_path)
    service.secret_vault.backend = secrets.InMemorySecretBackend()
    payload = {"runtime_name": "rt", "connection_info": {"token": "fixture"}}
    service._save_active_runtime(payload)
    assert service._load_active_runtime() == payload
    assert not service.active_runtime_path.exists()
    service._save_active_runtime(None)
    assert service._load_active_runtime() is None


@pytest.mark.parametrize("kind", ["metadata", "members", "expanded", "duplicates"])
def test_zip_limits_and_normalized_duplicate_names(tmp_path, monkeypatch, kind):
    archive = tmp_path / "adapter.zip"
    monkeypatch.setattr(supply_chain, "MAX_ARCHIVE_METADATA_BYTES", 8)
    if kind == "members":
        monkeypatch.setattr(supply_chain, "MAX_ARCHIVE_MEMBERS", 1)
    if kind == "expanded":
        monkeypatch.setattr(supply_chain, "MAX_ARCHIVE_EXPANDED_BYTES", 4)
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("model.safetensors", b"data")
        zf.writestr("MODEL.safetensors" if kind == "duplicates" else "tokenizer_config.json", b'{"padding": "too large"}')
    assert supply_chain.scan_model_artifact(archive)["blocked"]


@pytest.mark.parametrize("vector", [[1, float("nan"), 2], [1, float("inf"), 2], [1, float("-inf"), 2]])
def test_dense_vector_nonfinite_values_do_not_shift_indices(vector):
    with pytest.raises(StudioError) as error:
        _extract_vector_values({"vector": vector})
    assert error.value.code == "DF618"


@pytest.mark.parametrize("meta", [None, {"vector_dim": 3}])
def test_dense_vector_dimension_must_match(meta):
    payload = {"vector": [1, 2], **({"vector_dim": 3} if meta is None else {})}
    with pytest.raises(StudioError) as error:
        _extract_vector_values(payload, meta)
    assert error.value.code == "DF618"


class ColabClient:
    def __init__(self):
        self.deleted = []
        self.streaming = []
        self.failure = None

    def create_runtime(self, *args, **kwargs):
        return {"name": "runtime", "connectionInfo": {"url": "https://fixture.colab.dev", "token": "fixture"}}

    def execute_code_on_jupyter(self, *args, **kwargs):
        return {"events": [{"stage": "training_completed", "adapter_zip_path": "/content/adapter.zip", "adapter_zip_bytes": 1024}]}

    def download_file_from_jupyter(self, *args):
        pytest.fail("large adapter must never use full-memory fallback")

    def download_file_to_path(self, info, remote, destination, **kwargs):
        self.streaming.append(kwargs)
        if self.failure:
            raise self.failure
        destination.write_bytes(b"adapter")
        return {"path": str(destination)}

    def delete_runtime(self, name):
        self.deleted.append(name)


def colab_backend(client, save):
    return ColabComputeBackend(get_config=ColabConfig, token_store=SimpleNamespace(), client_factory_getter=lambda: lambda token: client, save_runtime=save)


def colab_request(tmp_path):
    return ComputeLaunchRequest(script="pass", download_dir=tmp_path, extra={"token": "fixture", "max_direct_fallback_bytes": 8})


def test_large_adapter_uses_streaming_without_contents_fallback(tmp_path):
    client = ColabClient()
    result = colab_backend(client, lambda value: None).launch(colab_request(tmp_path))
    assert client.streaming[0]["allow_contents_fallback"] is False
    assert result["downloaded_artifacts"] and client.deleted == ["runtime"]


def test_adapter_retrieval_failure_preserves_recoverable_runtime(tmp_path):
    client, saved = ColabClient(), []
    client.failure = StudioError("DF099", "download interrupted")
    with pytest.raises(StudioError, match="download interrupted"):
        colab_backend(client, saved.append).launch(colab_request(tmp_path))
    assert not client.deleted
    assert saved[0]["runtime_name"] == "runtime"


def test_missing_streaming_api_never_falls_back_for_large_adapter(tmp_path):
    client, saved = ColabClient(), []
    client = SimpleNamespace(create_runtime=client.create_runtime, execute_code_on_jupyter=client.execute_code_on_jupyter,
        download_file_from_jupyter=client.download_file_from_jupyter, delete_runtime=client.delete_runtime)
    result = colab_backend(client, saved.append).launch(colab_request(tmp_path))
    assert result["runtime_preserved"] and saved


def test_failed_runtime_save_still_releases_colab_runtime(tmp_path):
    client = ColabClient()
    client.failure = OSError("download failed")

    def fail_save(value):
        raise OSError("vault unavailable")

    with pytest.raises(OSError, match="vault unavailable"):
        colab_backend(client, fail_save).launch(colab_request(tmp_path))
    assert client.deleted == ["runtime"]


def test_zip_extraction_counts_actual_streamed_bytes(tmp_path, monkeypatch):
    archive = tmp_path / "adapter.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("model.safetensors", safetensors_bytes())
    original_open = zipfile.ZipFile.open

    def oversized_member(zf, member, *args, **kwargs):
        if isinstance(member, zipfile.ZipInfo) and member.filename == "model.safetensors":
            return io.BytesIO(safetensors_bytes() + b"unexpected expansion")
        return original_open(zf, member, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", oversized_member)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(StudioError, match="actual expanded size"):
        StudioService(tmp_path / "workspace")._resolve_hf_push_artifact(artifact_kind="lora_adapter", source_path=str(archive), scratch_dir=scratch)


def test_windows_secret_fallback_secures_acl_before_writing(tmp_path, monkeypatch):
    backend = secrets.FileFallbackSecretBackend(tmp_path)
    calls = []
    proxy_os = SimpleNamespace(**{name: getattr(os, name) for name in dir(os)})
    proxy_os.name = "nt"
    monkeypatch.setattr(secrets, "os", proxy_os)

    def secure(path, *, directory=False):
        if not directory:
            assert path.read_bytes() == b"", "Secret data must only be written after ACL enforcement"
        calls.append(directory)

    monkeypatch.setattr(secrets, "_restrict_windows_secret_acl", secure)
    backend.set("dataforge", "active_colab_runtime", "fixture")
    assert calls == [True, False]
    assert backend.get("dataforge", "active_colab_runtime") == "fixture"


@pytest.mark.skipif(os.name != "nt", reason="native Windows handle / sharing semantics")
def test_windows_snapshot_copies_files_and_rejects_junction_ancestors(tmp_path):
    import subprocess

    source = tmp_path / "source"
    source.mkdir()
    (source / "model").write_bytes(b"safe")
    output = tmp_path / "snapshot"
    paths.snapshot_artifact(source, output)
    assert (output / "model").read_bytes() == b"safe"
    junction = tmp_path / "junction"
    subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(junction), str(source)], check=True, capture_output=True)
    try:
        with pytest.raises((OSError, ValueError)):
            paths.snapshot_artifact(junction / "model", tmp_path / "forbidden")
    finally:
        junction.rmdir()
    assert not (tmp_path / "forbidden").exists()


@pytest.mark.skipif(os.name != "nt", reason="native Windows directory sharing semantics")
def test_windows_local_artifact_root_stays_pinned_until_publication(tmp_path):
    work = tmp_path / "work"
    script = "from pathlib import Path\nPath('model').write_bytes(b'safe')\n"
    event = format_dataforge_event("training_completed", adapter_zip_path="model")

    def on_stage(stage):
        if stage == "downloading_adapter":
            with pytest.raises(PermissionError):
                work.rename(tmp_path / "replacement")

    result = local.run_local_script(script=f"{script}print({event!r})", uploads=[], work_dir=work,
        python_executable=sys.executable, download_dir=tmp_path / "output", on_stage=on_stage,
        sandbox_policy=sandbox.SandboxPolicy(tmp_path, mode="off"))
    assert Path(result["downloaded_artifacts"]["adapter_zip_path"]).read_bytes() == b"safe"
    work.rename(tmp_path / "replacement")


@pytest.mark.parametrize("names", [("MODEL.json", "model.json"), ("é.json", "e\u0301.json")])
def test_hf_duplicate_normalized_destinations_fail_before_network(names):
    def opener(req):
        pytest.fail("Ambiguous destinations must be rejected before publishing")

    client = HuggingFaceHubClient("fixture", opener=opener)
    with pytest.raises(StudioError, match="Duplicate normalized"):
        client.push("owner/model", [(name, b"{}") for name in names])


def test_plugin_archive_rejects_normalized_destination_collision(tmp_path):
    import tarfile
    from dataforge_workbench.plugins.installer import _extract_archive
    from dataforge_workbench.plugins.models import PluginError

    archive = tmp_path / "source.tar"
    with tarfile.open(archive, "w") as output:
        for name in ("Package.json", "package.json"):
            member = tarfile.TarInfo(name)
            member.size = 2
            output.addfile(member, io.BytesIO(b"{}"))
    with pytest.raises(PluginError):
        _extract_archive(archive, tmp_path / "extracted")
    assert not (tmp_path / "extracted").exists()


def test_colab_adapter_checksum_error_survives_runtime_preservation(tmp_path):
    client, saved = ColabClient(), []
    client.failure = StudioError("DF617", "SHA-256 mismatch")
    with pytest.raises(StudioError, match="SHA-256 mismatch") as error:
        colab_backend(client, saved.append).launch(colab_request(tmp_path))
    assert error.value.code == "DF617" and saved and not client.deleted
