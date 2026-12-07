"""Round 4 trust-boundary and compute lifecycle regressions."""
from __future__ import annotations

import io
import json
import os
import stat
import struct
import sys
import tarfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.plugins.installer import _extract_archive
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.security import sandbox
from dataforge_workbench.security.paths import contained_destination, external_relative_path
from dataforge_workbench.security.supply_chain import ModelSecurityPolicy, scan_model_artifact
from dataforge_workbench.studio import local, pairs, weights
from dataforge_workbench.studio.colab import ColabApiClient, ColabStreamingUnavailableError
from dataforge_workbench.studio.compute import ColabComputeBackend, ComputeLaunchRequest
from dataforge_workbench.studio.huggingface import _validate_rfilename
from dataforge_workbench.studio.models import ColabConfig, StudioError
from dataforge_workbench.studio.service import StudioService


UNSAFE_NAMES = ("C:/escape", "C:escape", "/escape", "\\escape", "\\\\server\\share\\escape",
                "dir/C:/escape", "dir/C:escape", "dir/file:ads", "dir/../escape", "\x00bad")


@pytest.mark.parametrize("name", UNSAFE_NAMES)
def test_external_names_are_rejected_on_every_platform(tmp_path, name):
    with pytest.raises(ValueError):
        external_relative_path(name)
    with pytest.raises(StudioError):
        _validate_rfilename(name)
    archive = tmp_path / "source.tar"
    with tarfile.open(archive, "w") as out:
        member = tarfile.TarInfo(name)
        member.size = 1
        out.addfile(member, io.BytesIO(b"x"))
    # TAR truncates NUL names; the portable validator above covers raw NUL input.
    if "\x00" not in name:
        with pytest.raises(PluginError):
            _extract_archive(archive, tmp_path / "out")
        assert not (tmp_path / "out").exists()
    if "\x00" not in name:
        archive = tmp_path / "source.zip"
        with zipfile.ZipFile(archive, "w") as out:
            out.writestr(name, b"x")
        report = scan_model_artifact(archive, policy=ModelSecurityPolicy(safetensors_only=False))
        assert any(item["code"] == "ZIP_PATH_TRAVERSAL" for item in report["findings"])


def test_destination_containment_checks_native_symlink_resolution(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "alias").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        contained_destination(root, "alias/escaped.txt")
    assert contained_destination(root, "safe/model.json") == root / "safe/model.json"


def test_adapter_zip_extraction_uses_native_containment(tmp_path, monkeypatch):
    import dataforge_workbench.studio.service as service_module
    service = StudioService(tmp_path)
    source = tmp_path / "model.zip"
    with zipfile.ZipFile(source, "w") as out:
        out.writestr("alias/model.json", "{}")
    scratch = tmp_path / "scratch"
    (scratch / "extracted_adapter").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (scratch / "extracted_adapter" / "alias").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(service_module, "assert_model_artifact_safe", lambda *a: {})
    with pytest.raises(StudioError, match="Unsafe path"):
        service._resolve_hf_push_artifact(artifact_kind="lora_adapter", source_path=str(source), scratch_dir=scratch)
    assert not list(outside.iterdir())


def test_notebook_cells_require_explicit_execution_mode(tmp_path):
    calls = []
    service = StudioService(tmp_path, local_runner=lambda **kw: calls.append(kw) or {"stdout": "safe"})
    with pytest.raises(StudioError, match="cannot execute"):
        service.colab_exec_cell(code="raise SystemExit()", execution_mode="notebook_fallback")
    assert not calls
    result = service.colab_exec_cell(code="print('safe')", execution_mode="local_mlx")
    assert result["ok"] and result["stdout"] == "safe"
    assert calls[0]["execution_mode"] == "local_mlx"
    assert calls[0]["workspace_dir"] == tmp_path
    assert calls[0]["uploads"] == ()


@pytest.mark.parametrize("kind", ["file_link", "dir_link", "broken_link", "fifo"])
@pytest.mark.parametrize("existing", [False, True])
def test_artifact_trees_reject_nested_links_and_special_files(tmp_path, kind, existing):
    source, dest = tmp_path / "artifact", tmp_path / "export"
    nested = source / "deep" / "nested"
    nested.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "token").write_text("private")
    entry = nested / "bad"
    if kind == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO fixture requires POSIX")
        os.mkfifo(entry)
    else:
        entry.symlink_to(outside if kind == "dir_link" else outside / ("missing" if kind == "broken_link" else "token"), target_is_directory=kind == "dir_link")
    if existing:
        dest.mkdir()
        (dest / "old").write_text("old")
    with pytest.raises(StudioError, match="Symlinks|regular"):
        local._move_or_copy_dir_atomic(source, dest)
    if existing:
        assert (dest / "old").read_text() == "old"
    else:
        assert not dest.exists()


def test_emitted_file_symlink_is_rejected_before_resolution(tmp_path):
    (tmp_path / "model").write_bytes(b"data")
    (tmp_path / "alias").symlink_to(tmp_path / "model")
    with pytest.raises(StudioError, match="Symlinked"):
        local._resolve_emitted_artifact(tmp_path.resolve(), "alias")
    with pytest.raises(StudioError):
        local._copy_file_atomic(tmp_path / "alias", tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("abi", [-1, 1, 2])
def test_landlock_older_abis_fail_before_installing_rules(tmp_path, abi):
    calls = []
    libc = SimpleNamespace(prctl=lambda *a: 0, syscall=lambda *a: calls.append(a) or abi)
    assert sandbox.apply_linux_landlock(sandbox.SandboxPolicy(tmp_path), libc=libc, _force_linux=True) is False
    assert len(calls) == 1


def test_runtime_tokens_are_secret_and_legacy_metadata_is_migrated(tmp_path):
    studio = tmp_path / "studio"
    studio.mkdir()
    legacy = studio / "active_colab_runtime.json"
    legacy.write_text(json.dumps({"runtime_name": "rt", "connection_info": {"token": "fixture-private"}}))
    service = StudioService(tmp_path)
    assert not legacy.exists()
    assert service.active_runtime_path.parent == tmp_path / ".secrets"
    assert service._load_active_runtime()["connection_info"]["token"] == "fixture-private"
    if os.name == "posix":
        assert stat.S_IMODE(service.active_runtime_path.stat().st_mode) == 0o600
    assert service.active_runtime_path.parent.resolve() in sandbox.SandboxPolicy(tmp_path).effective_denied_paths()
    assert "fixture-private" not in json.dumps(service._redacted_active_runtime())


def test_runtime_storage_refuses_symlinked_secret_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / ".secrets").symlink_to(outside, target_is_directory=True)
    service = StudioService(tmp_path)
    with pytest.raises(OSError):
        service._save_active_runtime({"connection_info": {"token": "fixture"}})
    assert not list(outside.iterdir())


def test_hf_cache_grants_exclude_credentials_and_cache_parents(tmp_path, monkeypatch):
    hf, xdg = tmp_path / "hf", tmp_path / "xdg"
    monkeypatch.setenv("HF_HOME", str(hf))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    roots = local._collect_local_cache_dirs()
    assert hf not in roots and xdg not in roots
    assert hf / "hub" in roots
    policy = sandbox.SandboxPolicy(tmp_path)
    assert hf / "token" in policy.effective_denied_paths()
    assert hf / "stored_tokens" in policy.effective_denied_paths()


class _ColabClient:
    def __init__(self, cancel=None, phase=None):
        self.deleted = []
        self.cancel, self.phase = cancel, phase
        self.executed = False
        self.interrupted = threading.Event()

    def create_runtime(self, *a, **kw):
        if self.phase == "allocation":
            self.cancel.set()
        return {"name": "runtime-fixture", "connectionInfo": {"url": "https://fixture.colab.dev", "token": "private-fixture"}}

    def upload_file_to_jupyter(self, *a):
        if self.phase == "upload":
            self.cancel.set()

    def execute_code_on_jupyter(self, *a, **kw):
        self.executed = True
        if self.phase == "execution":
            self.cancel.set()
            assert self.interrupted.wait(2), "Cancellation must interrupt the running kernel"
        return {"events": [{"stage": "model_exported", "artifact_path": "/content/model.gguf", "size_bytes": 4096}]}

    def interrupt_jupyter(self, *a):
        self.interrupted.set()

    def delete_runtime(self, name):
        self.deleted.append(name)


def _colab_backend(client, saved=None):
    return ColabComputeBackend(get_config=ColabConfig, token_store=SimpleNamespace(),
        client_factory_getter=lambda: lambda token: client, save_runtime=saved.append if saved is not None else None)


@pytest.mark.parametrize("reason", ["cap", "streaming"])
def test_colab_preserves_runtime_when_artifact_cannot_be_downloaded(tmp_path, reason):
    client, saved = _ColabClient(), []
    extra = {"token": "fixture", "max_direct_download_bytes": 10}
    if reason == "streaming":
        extra = {"token": "fixture"}
        def unavailable(*a, **kw):
            raise ColabStreamingUnavailableError("DF099", "unavailable")
        client.download_file_to_path = unavailable
    result = _colab_backend(client, saved).launch(ComputeLaunchRequest(script="pass", download_dir=tmp_path, extra=extra))
    assert result["runtime_preserved"] and not result["gpu_auto_shutdown"]
    assert result["remote_artifact_path"] == "/content/model.gguf"
    assert result["runtime_name"] == "runtime-fixture"
    assert not client.deleted
    assert saved[0]["connection_info"]["token"] == "private-fixture"
    assert "private-fixture" not in json.dumps(result)


@pytest.mark.parametrize("phase", ["before", "allocation", "upload", "execution", "download"])
def test_colab_cancellation_checks_each_phase_and_interrupts(tmp_path, phase):
    event = threading.Event()
    if phase == "before":
        event.set()
    client = _ColabClient(event, phase)
    def on_stage(stage):
        if phase == "download" and stage == "downloading_artifacts":
            event.set()
    with pytest.raises(local.StudioRunCancelled):
        _colab_backend(client).launch(ComputeLaunchRequest(script="pass", uploads=(("train.jsonl", b"{}"),),
            download_dir=tmp_path, extra={"token": "fixture"}, cancel_event=event, on_stage=on_stage))
    assert client.deleted == ([] if phase == "before" else ["runtime-fixture"])
    if phase in {"before", "allocation", "upload"}:
        assert not client.executed


@pytest.mark.parametrize("dataset_name", ["same", "日" * 64, "\U00010400" * 64])
def test_sft_bundles_with_same_name_do_not_overwrite(tmp_path, dataset_name):
    first = pairs.export_unsloth_sft_jsonl(tmp_path, dataset_name=dataset_name, records=[{"input": "one", "output": "first"}])
    before = Path(first.sft_jsonl_path).read_bytes()
    second = pairs.export_unsloth_sft_jsonl(tmp_path, dataset_name=dataset_name, records=[{"input": "two", "output": "second"}])
    assert first.sft_jsonl_path != second.sft_jsonl_path
    assert Path(first.sft_jsonl_path).read_bytes() == before
    assert first.sha256 in Path(first.sft_jsonl_path).name
    assert len(Path(first.sft_jsonl_path).name.encode("utf-8")) <= 255


def test_pair_add_and_delete_are_serialized_across_store_instances(tmp_path):
    def add(index):
        return pairs.StudioPairStore(tmp_path).add_pair(trait="test", prompt=f"q{index}", positive_response="yes", negative_response="no")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(add, range(32)))
    store = pairs.StudioPairStore(tmp_path)
    before = store.list_pairs()
    assert len(before) == 32
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda pair: pairs.StudioPairStore(tmp_path).delete_pair(pair.pair_id), before[:16]))
    assert all(results) and len(store.list_pairs()) == 16


def test_pair_dataset_import_writes_a_single_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(pairs, "read_dataset_export_rows", lambda *a, **kw: ("ds", [{"input": f"q{i}", "output": "a"} for i in range(20)]))
    writes = []
    original = pairs.StudioPairStore._save_all
    def save(self, selected):
        writes.append(len(selected))
        original(self, selected)
    monkeypatch.setattr(pairs.StudioPairStore, "_save_all", save)
    result = pairs.import_pairs_from_dataset(tmp_path, "manifest", trait="test", limit=20)
    assert result["imported_count"] == 20
    assert writes == [20]


def test_path_upload_is_chunked_without_read_bytes(tmp_path, monkeypatch):
    import dataforge_workbench.studio.colab as colab
    monkeypatch.setattr(colab, "_JUPYTER_UPLOAD_CHUNK_BYTES", 8)
    source = tmp_path / "train.jsonl"
    source.write_bytes(b"abcdefghijklmnopqrst")
    monkeypatch.setattr(Path, "read_bytes", lambda *a: pytest.fail("must stream Path uploads"))
    requests = []
    def transport(method, url, headers, body):
        requests.append(json.loads(body))
        return 200, {}, b"{}"
    ColabApiClient("fixture", transport=transport).upload_file_to_jupyter({"url": "https://fixture.colab.dev"}, "train.jsonl", source)
    assert [item["chunk"] for item in requests] == [1, 2, -1]
    import base64
    assert b"".join(base64.b64decode(item["content"]) for item in requests) == b"abcdefghijklmnopqrst"


def test_inspection_and_weight_rewrite_bound_tensor_reads(tmp_path):
    values = [float(i % 7) for i in range(300_000)]
    data = struct.pack(f"<{len(values)}f", *values)
    name = "model.layers.0.mlp.down_proj.weight"
    header = json.dumps({name: {"dtype": "F32", "shape": [1000, 300], "data_offsets": [0, len(data)]}}).encode()
    blob = struct.pack("<Q", len(header)) + header + data
    source = tmp_path / "weights.safetensors"
    source.write_bytes(blob)
    class BoundedReader(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 1024 * 1024, f"unbounded read: {size}"
            return super().read(size)
    report = weights._inspect_safetensors_stream(BoundedReader(blob), total_bytes=len(blob), source_path=str(source), inner_name=source.name, adapter_config=None)
    assert report["total_params"] == 300_000
    assert report["tensors"][0]["sampled"]
    output = io.BytesIO()
    assert weights._rewrite_safetensors_stream(BoundedReader(blob), output, total_bytes=len(blob), global_scale=2,
        layer_scales={}, zero_modules=frozenset(), edit_record={}) == (1, 0)
    rewritten = output.getvalue()
    offset = 8 + struct.unpack("<Q", rewritten[:8])[0]
    assert struct.unpack("<3f", rewritten[offset:offset + 12]) == (0, 2, 4)


def test_local_cells_use_common_sandbox_policy_and_sanitized_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "model-cache"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch-cache"))
    monkeypatch.setenv("MLX_CACHE_DIR", str(tmp_path / "mlx-cache"))
    monkeypatch.setenv("HF_TOKEN", "private-fixture")
    monkeypatch.setenv("OPENAI_API_KEY", "private-fixture")
    seen = []
    def prepare(command, policy, **kw):
        seen.append(policy)
        return sandbox.SandboxedLaunch(argv=command)
    monkeypatch.setattr(local, "prepare_sandboxed_command", prepare)
    service = StudioService(tmp_path)
    result = service.colab_exec_cell(code="import os, json\nprint(json.dumps({k: os.environ.get(k) for k in ('HF_TOKEN', 'OPENAI_API_KEY', 'HF_HOME')}))", execution_mode="local")
    assert result["ok"]
    env = json.loads(result["stdout"])
    assert env["HF_TOKEN"] is None and env["OPENAI_API_KEY"] is None
    assert Path(env["HF_HOME"]).is_relative_to(service.scratchpad_dir)
    assert seen[0].workspace_dir == tmp_path
    assert tmp_path / ".secrets" in seen[0].effective_denied_paths()


@pytest.mark.skipif(os.name != "posix", reason="directory descriptor race fixture requires POSIX")
def test_artifact_directory_swap_cannot_redirect_recursive_copy(tmp_path, monkeypatch):
    source = tmp_path / "source"
    nested = source / "nested"
    nested.mkdir(parents=True)
    (nested / "model").write_bytes(b"safe")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_bytes(b"private")
    original = local.os.open
    swapped = []
    def open_path(path, flags, *args, **kw):
        if path == "nested" and kw.get("dir_fd") is not None and not swapped:
            nested.rename(source / "previous")
            nested.symlink_to(outside, target_is_directory=True)
            swapped.append(True)
        return original(path, flags, *args, **kw)
    monkeypatch.setattr(local.os, "open", open_path)
    # Monkeypatching os.open changes membership in os.supports_dir_fd as well.
    monkeypatch.setattr(local.os, "supports_dir_fd", {*os.supports_dir_fd, open_path})
    with pytest.raises((OSError, StudioError)):
        local._copy_artifact_tree(source, tmp_path / "output")
    assert not (tmp_path / "output" / "nested" / "secret").exists()


def test_streaming_zero_edits_erase_nonfinite_values_and_negative_zero():
    data = struct.pack("<4f", float("nan"), float("inf"), -0.0, -3.0)
    header = json.dumps({"model.layers.0.mlp.down_proj.weight": {
        "dtype": "F32", "shape": [4], "data_offsets": [0, len(data)],
    }}).encode()
    blob = struct.pack("<Q", len(header)) + header + data
    output = io.BytesIO()
    assert weights._rewrite_safetensors_stream(io.BytesIO(blob), output, total_bytes=len(blob), global_scale=0,
        layer_scales={}, zero_modules=frozenset(), edit_record={}) == (1, 1)
    rewritten = output.getvalue()
    offset = 8 + struct.unpack("<Q", rewritten[:8])[0]
    assert rewritten[offset:] == bytes(16)
