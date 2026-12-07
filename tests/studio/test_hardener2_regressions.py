"""Hostile inputs must fail before opening private files or unbounded resources."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import urllib.error
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
import traceback

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.documents import detection
from dataforge_workbench.documents.errors import DocumentStageError
from dataforge_workbench.domain.artifact import ArtifactRef
from dataforge_workbench.media import ffmpeg
from dataforge_workbench.media.errors import MediaFailure
from dataforge_workbench.plugins import installer, manifest, url_transport
from dataforge_workbench.plugins.registry import _canonical_https_repository
from dataforge_workbench.plugins.models import PluginError
from dataforge_workbench.security import paths
from dataforge_workbench.security import supply_chain
from dataforge_workbench.studio import huggingface
from dataforge_workbench.studio.finetune_templates import _render_extract_adapter_helper
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.ssh import SshHostConfig, build_scp_base_args


@pytest.mark.parametrize("location", ["object", "objects-directory", "ancestor", "fifo"])
def test_artifact_reads_reject_links_and_special_files(tmp_path, location):
    store = LocalArtifactStore(tmp_path / "store")
    ref = ArtifactRef("fixture", "unused")
    target = store._path_for_id(ref.artifact_id)
    secret = tmp_path / "outside"
    secret.mkdir()
    (secret / target.name).write_bytes(b"private")
    if location == "object":
        target.symlink_to(secret / target.name)
    elif location == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("POSIX FIFO fixture")
        os.mkfifo(target)
    else:
        parent = store.objects_dir if location == "objects-directory" else store.root
        parent.rename(tmp_path / "original")
        if location == "ancestor":
            (secret / "objects").mkdir()
            (secret / "objects" / target.name).write_bytes(b"private")
        parent.symlink_to(secret, target_is_directory=True)
    assert not store.exists(ref)
    for operation in (store.open, store.hash, store.stat):
        with pytest.raises((OSError, ValueError)):
            operation(ref)


def test_temp_read_and_existing_publication_reject_symlink(tmp_path):
    store = LocalArtifactStore(tmp_path / "store")
    victim = tmp_path / "secret"
    victim.write_bytes(b"private")
    temp = store.put_temp()
    temp.write(b"safe")
    temp.close()
    temp.path.unlink()
    temp.path.symlink_to(victim)
    with pytest.raises((OSError, ValueError)):
        temp.open_for_read()
    with pytest.raises((OSError, ValueError)):
        store.publish_atomic(temp, artifact_id="fixture")
    assert victim.read_bytes() == b"private"
    assert not list(store.objects_dir.iterdir())


@pytest.mark.skipif(os.name != "posix", reason="POSIX descriptor race")
def test_store_read_pins_ancestor_during_swap(tmp_path, monkeypatch):
    store = LocalArtifactStore(tmp_path / "store")
    temp = store.put_temp()
    temp.write(b"safe")
    temp.close()
    ref = store.publish_atomic(temp, artifact_id="fixture")
    target = store._path_for_id(ref.artifact_id)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / target.name).write_bytes(b"private")
    original = os.open
    swapped = []

    def open_path(name, flags, *args, **kwargs):
        if name == target.name and kwargs.get("dir_fd") is not None and not swapped:
            store.objects_dir.rename(store.root / "previous")
            store.objects_dir.symlink_to(outside, target_is_directory=True)
            swapped.append(True)
        return original(name, flags, *args, **kwargs)

    monkeypatch.setattr(paths.os, "open", open_path)
    with store.open(ref) as stream:
        assert stream.read() == b"safe"


@pytest.mark.parametrize("address", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "::1", "::ffff:127.0.0.1"])
def test_hub_transport_blocks_internal_dns_before_connect(monkeypatch, address):
    monkeypatch.setattr(url_transport, "_resolve_bounded", lambda *a: (address,))
    monkeypatch.setattr(url_transport.PublicHttpClient, "_connect", lambda *a: pytest.fail("private address connected"))
    handler = url_transport.PublicHTTPSHandler()
    monkeypatch.setattr(handler, "do_open", lambda factory, req: factory(req.host, timeout=1))
    with pytest.raises(PluginError):
        handler.https_open(urllib.request.Request("https://host.example/file"))


def test_hub_transport_pins_validated_ip_and_keeps_tls_hostname(monkeypatch):
    monkeypatch.setattr(url_transport, "_resolve_bounded", lambda *a: ("8.8.8.8",))
    calls = []
    sentinel = object()

    def connect(self, host, port, scheme, address, deadline):
        calls.append((host, port, scheme, address))
        return sentinel

    monkeypatch.setattr(url_transport.PublicHttpClient, "_connect", connect)
    handler = url_transport.PublicHTTPSHandler()
    monkeypatch.setattr(handler, "do_open", lambda factory, req: factory(req.host, timeout=1))
    assert handler.https_open(urllib.request.Request("https://cdn.example:8443/file")) is sentinel
    assert calls == [("cdn.example", 8443, "https", "8.8.8.8")]


def test_hub_default_opener_has_pinned_transport_and_no_proxy(monkeypatch):
    handlers = []
    monkeypatch.setattr(huggingface.urllib.request, "build_opener", lambda *args: handlers.extend(args) or object())
    huggingface.HuggingFaceHubClient()
    assert any(isinstance(h, url_transport.PublicHTTPSHandler) for h in handlers)
    assert next(h for h in handlers if isinstance(h, urllib.request.ProxyHandler)).proxies == {}


@pytest.mark.parametrize("private", [False, True])
def test_git_network_operations_pin_public_dns_and_disable_redirects(monkeypatch, private):
    monkeypatch.setattr(installer, "_require_git_dns_pinning", lambda git: None)
    monkeypatch.setattr(url_transport, "_resolve_bounded", lambda *a: ("127.0.0.1" if private else "8.8.8.8",))
    calls = []

    def popen(command, **kwargs):
        calls.append(command)
        kwargs["stdout"].write(b"safe")
        return SimpleNamespace(returncode=0, poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(installer.subprocess, "Popen", popen)
    if private:
        with pytest.raises(PluginError):
            installer._git_capture("git", ["ls-remote", "https://example.com/repo", "HEAD"], limit=4096)
        assert not calls
    else:
        assert installer._git_capture("git", ["ls-remote", "https://example.com/repo", "HEAD"], limit=4096) == b"safe"
        assert "http.curloptResolve=example.com:443:8.8.8.8" in calls[0]
        assert "http.followRedirects=false" in calls[0]
        assert "http.proxy=" in calls[0]
        assert "http.sslVerify=true" in calls[0]


def test_git_without_dns_pinning_support_fails_closed(monkeypatch):
    installer._require_git_dns_pinning.cache_clear()
    monkeypatch.setattr(installer.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout=b"http.proxy\n"))
    with pytest.raises(PluginError):
        installer._require_git_dns_pinning("unsupported-git-fixture")


def test_git_repository_authorities_are_canonical_ascii_for_dns_pin_matching():
    assert not _canonical_https_repository("https://ｅxample.com/repo")
    assert not _canonical_https_repository("https://éxample.com/repo")
    assert _canonical_https_repository("https://xn--xample-9ua.com/repo")


def test_scp_requires_sftp_instead_of_remote_shell(tmp_path):
    args = build_scp_base_args(SshHostConfig(hostname="gpu.example.com"), key_path=tmp_path / "key")
    assert "-s" in args and "-O" not in args


@pytest.mark.parametrize("name", ["COM¹.txt", "LPT²", "dir/com³.json", "file*", "file?", "a<b", 'a"b', "a|b"])
def test_external_paths_reject_windows_device_aliases_and_wildcards(name):
    with pytest.raises(ValueError):
        paths.external_relative_path(name)


@pytest.mark.parametrize("kind", ["http", "network"])
def test_hub_errors_do_not_echo_tokens_or_signed_urls(kind):
    secret = "arbitrary-private-value"

    def opener(request):
        if kind == "http":
            raise urllib.error.HTTPError(request.full_url, 403, secret, {}, io.BytesIO(secret.encode()))
        raise urllib.error.URLError(f"https://cdn.example/file?Signature={secret}")

    client = huggingface.HuggingFaceHubClient(secret, opener=opener)
    try:
        client.whoami()
    except StudioError:
        assert secret not in traceback.format_exc()
    else:
        pytest.fail("Network error should fail closed")


class _Response(io.BytesIO):
    def read(self, size=-1):
        assert size >= 0, "Network reads must have a byte limit"
        return super().read(size)


def test_hub_json_response_limit(monkeypatch):
    monkeypatch.setattr(huggingface, "HF_MAX_JSON_BYTES", 8)
    client = huggingface.HuggingFaceHubClient("fixture", opener=lambda req: _Response(b" " * 9))
    with pytest.raises(StudioError, match="byte limit"):
        client.whoami()


def test_hub_download_limit_removes_partial_file(tmp_path):
    client = huggingface.HuggingFaceHubClient(opener=lambda req: _Response(b"x" * 9))
    destination = tmp_path / "model.safetensors"
    with pytest.raises(StudioError, match="byte limit"):
        client._download_one_file(repo_id="owner/model", revision="a" * 40, kind="model",
            rfilename=destination.name, dest_path=destination, max_bytes=8)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("budget", ["files", "bytes"])
def test_hub_pull_enforces_repository_budget(tmp_path, monkeypatch, budget):
    monkeypatch.setattr(huggingface, "HF_MAX_REPOSITORY_FILES", 1 if budget == "files" else 10)
    monkeypatch.setattr(huggingface, "HF_MAX_REPOSITORY_BYTES", 5)
    client = huggingface.HuggingFaceHubClient(opener=lambda req: _Response(b"1234"))
    monkeypatch.setattr(client, "list_tree", lambda *a, **kw: [{"path": "a.jsonl"}, {"path": "b.jsonl"}])
    with pytest.raises(StudioError, match="limit"):
        client.pull("owner/dataset", "a" * 40, tmp_path, kind="dataset")
    assert not (tmp_path / "datasets").exists()
    assert not list((tmp_path / ".staging").glob("*"))


def test_hub_partial_file_collision_preserves_existing_data(tmp_path):
    client = huggingface.HuggingFaceHubClient(opener=lambda req: _Response(b"download"))
    destination = tmp_path / "model.safetensors"
    partial = tmp_path / ".model.safetensors.part"
    partial.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        client._download_one_file(repo_id="owner/model", revision="a" * 40, kind="model",
            rfilename=destination.name, dest_path=destination)
    assert partial.read_bytes() == b"existing"
    assert not destination.exists()


@pytest.mark.parametrize("attack", ["member-size", "total-size", "duplicate", "symlink", "drive", "device"])
def test_openxml_rejects_bombs_and_ambiguous_paths(tmp_path, monkeypatch, attack):
    archive = tmp_path / "document.docx"
    if attack == "member-size":
        monkeypatch.setattr(detection, "_MAX_ZIP_MEMBER_BYTES", 8)
    if attack == "total-size":
        monkeypatch.setattr(detection, "_MAX_ZIP_EXPANDED_BYTES", 12)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", b"xml")
        zf.writestr("word/document.xml", b"x" * 10)
        if attack in {"duplicate", "drive", "device"}:
            zf.writestr({"duplicate": "WORD/document.xml", "drive": "C:escape", "device": "aux.txt"}[attack], b"x")
        if attack == "symlink":
            info = zipfile.ZipInfo("link")
            info.external_attr = 0o120777 << 16
            zf.writestr(info, "outside")
    with pytest.raises(DocumentStageError):
        detection.detect_document_type(archive)


def _extract_helper():
    namespace = {"Path": Path, "zipfile": zipfile, "shutil": shutil}
    exec(compile(_render_extract_adapter_helper(), "<generated-adapter-helper>", "exec"), namespace)
    return namespace["extract_adapter_safe"]


@pytest.mark.parametrize("entry", ["adapter_model.bin", "C:escape", "aux.txt", "../outside", "nested/../outside"])
def test_generated_adapter_extractor_rejects_unsafe_members_before_writing(tmp_path, entry):
    archive = tmp_path / "adapter.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("adapter_config.json", "{}")
        zf.writestr("adapter_model.safetensors", b"weights")
        zf.writestr(entry, b"untrusted")
    destination = tmp_path / "extracted"
    with pytest.raises(RuntimeError):
        _extract_helper()(str(archive), destination)
    assert not destination.exists()


@pytest.mark.parametrize("weights", [False, True])
def test_generated_adapter_extractor_requires_local_safe_checkpoint(tmp_path, weights):
    archive = tmp_path / "adapter.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("nested/adapter_config.json", "{}")
        if weights:
            zf.writestr("nested/adapter_model.safetensors", b"weights")
    destination = tmp_path / "extracted"
    if weights:
        assert _extract_helper()(str(archive), destination) == destination / "nested"
    else:
        with pytest.raises(RuntimeError, match="local safetensors"):
            _extract_helper()(str(archive), destination)
        assert not destination.exists()


@pytest.mark.parametrize("kind", ["duplicate", "symlink", "expanded-size"])
def test_generated_adapter_preflight_preserves_destination_on_invalid_archive(tmp_path, monkeypatch, kind):
    archive = tmp_path / "adapter.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("adapter_config.json", "{}")
        zf.writestr("adapter_model.safetensors", b"weights")
        if kind == "duplicate":
            zf.writestr("ADAPTER_CONFIG.json", "{}")
        elif kind == "symlink":
            info = zipfile.ZipInfo("link")
            info.external_attr = 0o120777 << 16
            zf.writestr(info, "outside")
    if kind == "expanded-size":
        original = zipfile.ZipFile.infolist

        def infolist(zf):
            members = original(zf)
            members[-1].file_size = 128 * 1024 ** 3 + 1
            return members

        monkeypatch.setattr(zipfile.ZipFile, "infolist", infolist)
    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "preserve").write_text("safe")
    with pytest.raises(RuntimeError):
        _extract_helper()(str(archive), destination)
    assert (destination / "preserve").read_text() == "safe"


def test_plugin_manifest_read_is_bounded(tmp_path, monkeypatch):
    path = tmp_path / "manifest.toml"
    path.write_bytes(b"#" + b"x" * (1024 * 1024))
    reads = []

    class Reader(io.BytesIO):
        def read(self, size=-1):
            reads.append(size)
            assert 0 < size <= 1024 * 1024 + 1
            return super().read(size)

    monkeypatch.setattr(manifest, "open_artifact_file", lambda path: Reader(path.read_bytes()), raising=False)
    with pytest.raises(PluginError):
        manifest.load_manifest(path)
    assert reads == [1024 * 1024 + 1]


def test_plugin_directory_entries_count_against_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(installer, "_MAX_REPOSITORY_FILES", 1)
    archive = tmp_path / "source.tar"
    with tarfile.open(archive, "w") as tf:
        for name in ("a", "b"):
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            tf.addfile(info)
    with pytest.raises(PluginError):
        installer._extract_archive(archive, tmp_path / "extracted")
    assert not (tmp_path / "extracted").exists()


@pytest.mark.skipif(os.name != "posix", reason="executable fixture needs POSIX shebang")
def test_git_output_overflow_is_stopped_before_unbounded_capture(tmp_path, monkeypatch):
    program = tmp_path / "git-fixture"
    program.write_text(f"#!{sys.executable}\nimport sys, time\nsys.stdout.buffer.write(b'x' * 1000000)\nsys.stdout.flush()\ntime.sleep(10)\n")
    program.chmod(0o700)
    monkeypatch.setattr(installer, "_GIT_TIMEOUT", 1)
    with pytest.raises(PluginError):
        installer._git_capture(str(program), ["ls-remote"], limit=4096)


def test_git_fetch_repository_budget_is_enforced_even_after_fast_exit(tmp_path, monkeypatch):
    repository = tmp_path / "repo.git"
    repository.mkdir()
    monkeypatch.setattr(installer, "_MAX_REPOSITORY_BYTES", 4)

    def popen(command, **kwargs):
        (repository / "oversized.pack").write_bytes(b"12345")
        kwargs["stdout"].write(b"ok")
        return SimpleNamespace(returncode=0, poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(installer.subprocess, "Popen", popen)
    with pytest.raises(PluginError):
        installer._git_capture("git", ["-C", str(repository), "fetch"], limit=4096)


def test_media_rejects_reference_playlist_and_accepts_wav(tmp_path):
    probe = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
    encoder = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not Path(probe).is_file() or not Path(encoder).is_file():
        pytest.skip("FFmpeg not installed")
    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 1600)
    config = ffmpeg.FFmpegConfig(encoder, probe)
    assert ffmpeg.probe_audio(audio, config)[1] == 0
    playlist = tmp_path / "disguised.wav"
    playlist.write_text("ffconcat version 1.0\nfile 'audio.wav'\n", encoding="utf-8")
    for operation in (lambda: ffmpeg.probe_audio(playlist, config),
                      lambda: ffmpeg.normalize_audio(playlist, tmp_path / "blocked.wav", 0, config)):
        with pytest.raises(MediaFailure):
            operation()
    ffmpeg.normalize_audio(audio, tmp_path / "safe.wav", 0, config)
    ffmpeg.validate_wav(tmp_path / "safe.wav")


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("kind", ["oversized", "invalid-json", "invalid-utf8", "deep-json"])
def test_supply_chain_never_silently_skips_uninspectable_templates(tmp_path, monkeypatch, archive, kind):
    monkeypatch.setattr(supply_chain, "MAX_ARCHIVE_METADATA_BYTES", 512)
    name = "chat_template.jinja" if kind in {"oversized", "invalid-utf8"} else "tokenizer_config.json"
    raw = {"oversized": b" " * (256 * 1024 + 1) + b"{{ ''.__class__ }}",
           "invalid-json": b'{"chat_template":', "invalid-utf8": b"\xff",
           "deep-json": b"[" * 2000 + b"0" + b"]" * 2000}[kind]
    target = tmp_path / ("model.zip" if archive else "model")
    if archive:
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("adapter_model.safetensors", b"weights")
            zf.writestr(name, raw)
    else:
        target.mkdir()
        (target / name).write_bytes(raw)
    report = supply_chain.scan_model_artifact(target)
    assert report["blocked"], report


def test_chat_template_scanner_handles_repeated_filter_prefixes_within_deadline():
    script = "from dataforge_workbench.security.supply_chain import scan_chat_template_ssti; assert scan_chat_template_ssti('|map(' * 20000) == []"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=3)
    assert result.returncode == 0, result.stderr


def test_chat_template_scanner_keeps_detection_after_long_or_nested_arguments():
    for prefix in ("'filler'," * 2000, "nested(" * 2000):
        findings = supply_chain.scan_chat_template_ssti("|map(" + prefix + "'attr')")
        assert any("jinja_filter_attr" in finding.message for finding in findings)


def test_site_local_ipv6_is_rejected_and_git_budget_ignores_vanished_pack_files(tmp_path, monkeypatch):
    from dataforge_workbench.plugins import url as url_mod, url_transport

    with pytest.raises(PluginError) as url_err:
        url_mod.canonicalize_url("http://[fec0::1]/private.txt")
    assert getattr(url_err.value, "reason", str(url_err.value)) in {"url_unsupported", "DF911"}
    client = url_transport.PublicHttpClient(resolver=lambda host, port: ["fec0::1"])
    with pytest.raises(PluginError):
        client._addresses("example.com", 443, deadline=10**12)

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "keep.pack").write_bytes(b"abc")
    real_lstat = Path.lstat

    def flaky_lstat(self: Path):
        if self.name == "vanished.pack":
            raise FileNotFoundError("renamed away")
        return real_lstat(self)

    monkeypatch.setattr(installer.os, "walk", lambda *a, **kw: [(str(repo), [], ["vanished.pack", "keep.pack"])])
    monkeypatch.setattr(Path, "lstat", flaky_lstat)
    installer._check_git_repository_budget(repo)


def test_windows_git_abort_invokes_taskkill_and_kills_process_without_nameerror(monkeypatch):
    calls = []
    killed = []
    waited = []
    proc = SimpleNamespace(
        pid=4242,
        poll=lambda: None,
        kill=lambda: killed.append(True),
        wait=lambda: waited.append(True) or 0,
    )

    monkeypatch.setattr(installer, "os", SimpleNamespace(name="nt", environ=os.environ, devnull=os.devnull, fstat=os.fstat))
    monkeypatch.setattr(installer.subprocess, "Popen", lambda *a, **kw: proc)
    monkeypatch.setattr(installer.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(installer, "_GIT_TIMEOUT", 0.0)

    with pytest.raises(PluginError):
        installer._git_capture("git", ["status"], limit=4096)

    assert calls == [["taskkill.exe", "/F", "/T", "/PID", "4242"]]
    assert killed == [True]
    assert waited == [True]
