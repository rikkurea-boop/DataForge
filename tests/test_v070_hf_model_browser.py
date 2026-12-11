from __future__ import annotations

import hashlib
import io
import json
import struct
import sys
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from dataforge_workbench.cli.main import main
from dataforge_workbench.desktop import __main__ as desktop_main
from dataforge_workbench.security.secrets import InMemorySecretBackend
from dataforge_workbench.studio.hf_catalog import (
    CURATED_STARTER_FILTERS,
    build_model_file_catalog,
    cancel_download,
    estimate_model_hardware_fit,
    list_downloads,
    parse_gguf_quant,
    record_download_state,
)
from dataforge_workbench.studio.huggingface import (
    HuggingFaceHubClient,
    classify_hf_repo_file,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.service import StudioService

SHA = "0123456789abcdef" * 2 + "01234567"
DOWNLOAD_ID = "a" * 64
GIB = 1024**3
GGUF = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)


class HttpResponse(io.BytesIO):
    def __init__(self, body, status=None, headers=None):
        super().__init__(body if isinstance(body, bytes) else json.dumps(body).encode())
        if status is not None:
            self.status = status
        self.headers = headers or {}


@pytest.mark.parametrize(
    ("filename", "quant", "tier"),
    [
        ("nested/model-q4_k_m-00001-of-00002.gguf", "Q4_K_M", "balanced"),
        ("name-Q5_K_S.gguf", "Q5_K_S", "balanced"),
        ("model_IQ2_XXS.gguf", "IQ2_XXS", "ultra_compact"),
        ("model.Q3_K_L.GGUF", "Q3_K_L", "ultra_compact"),
        ("model-Q8_0.gguf", "Q8_0", "high_quality"),
        ("BF16.gguf", "BF16", "lossless"),
        ("model-IQ4_NL.gguf", "IQ4_NL", "balanced"),
        ("model-Q4_K_MADE.gguf", "UNKNOWN", "unknown"),
        ("model-Q4_K_M.safetensors", "UNKNOWN", "unknown"),
    ],
)
def test_quant_parser(filename, quant, tier):
    result = parse_gguf_quant(filename)
    assert result["quant"] == quant
    assert result["quality_tier"] == tier
    assert result["recommended"] is (quant == "Q4_K_M")
    assert (result["bits_per_weight"] is None) is (quant == "UNKNOWN")


@pytest.mark.parametrize(
    ("vram", "ram", "unified", "tier"),
    [
        (8, 8, False, "FULL_GPU_FIT"),
        (2, 8, False, "PARTIAL_OFFLOAD"),
        (None, 8, False, "CPU_ONLY"),
        (None, 4, False, "TOO_LARGE"),
        (None, None, False, "UNKNOWN"),
        (None, 8, True, "FULL_GPU_FIT"),
        (16, 4, True, "TOO_LARGE"),
    ],
)
def test_hardware_fit(vram, ram, unified, tier):
    result = estimate_model_hardware_fit(
        5 * GIB, vram_bytes=None if vram is None else vram * GIB,
        ram_bytes=None if ram is None else ram * GIB, unified_memory=unified,
    )
    assert result["fit_tier"] == tier
    assert result["estimated_memory_bytes"] == int(5 * GIB * 1.15) + 4096 * 65_536


def test_catalog_classifies_files_and_uses_total_shard_size():
    tree = [
        {"type": "directory", "path": "nested"},
        {"path": "nested/model-Q4_K_M-00001-of-00002.gguf", "size": 1, "lfs": {"oid": "f" * 64, "size": GIB}},
        {"path": "nested/model-Q4_K_M-00002-of-00002.gguf", "size": 2 * GIB},
        {"path": "model-Q5_K_M.gguf", "size": 4 * GIB},
        {"path": "adapter_model.safetensors", "size": 1024},
        {"path": "adapter_config.json", "size": 128},
        {"path": "model.safetensors.index.json", "size": 128},
        {"path": "model.pt", "size": 6},
        {"path": "code.py", "size": 6},
        {"path": "../unsafe.gguf", "size": 6},
    ]
    catalog = build_model_file_catalog("org/model", SHA, tree, vram_bytes=5 * GIB)
    first, second, fallback = catalog["gguf_variants"]
    assert first["size_bytes"] == GIB
    assert first["lfs_oid"] == "f" * 64
    assert first["hardware_fit"] == second["hardware_fit"]
    assert first["hardware_fit"] == estimate_model_hardware_fit(3 * GIB, vram_bytes=5 * GIB)
    assert [v["recommended"] for v in (first, second, fallback)] == [True, True, False]
    assert catalog["safetensors_bundle"]["is_lora_adapter"] is True
    assert catalog["safetensors_bundle"]["total_bytes"] == 1024
    assert [file["path"] for file in catalog["config_files"]] == ["adapter_config.json", "model.safetensors.index.json"]
    assert [file["reason"] for file in catalog["blocked_files"]] == [
        "unsafe_weight_format", "remote_code_blocked", "unsafe_path",
    ]
    dataset = build_model_file_catalog("org/data", SHA, [{"path": "train.parquet", "size": 32}], kind="dataset")
    assert dataset["dataset_files"][0]["path"] == "train.parquet"
    assert set(CURATED_STARTER_FILTERS) == {"all", "gguf", "safetensors", "vlm", "whisper_asr", "vietnamese"}


@pytest.mark.parametrize(("tags", "expected"), [(["IQ4_XS", "Q5_K_M"], "Q5_K_M"), (["Q8_0", "IQ4_XS"], "IQ4_XS")])
def test_catalog_recommends_best_available_fallback(tags, expected):
    tree = [{"path": f"weights-{tag}.gguf", "size": GIB} for tag in tags]
    variants = build_model_file_catalog("org/model", SHA, tree)["gguf_variants"]
    assert [variant["quant"] for variant in variants if variant["recommended"]] == [expected]


@pytest.mark.parametrize("name", ["weights.bin", "weights.pt", "weights.pth", "weights.ckpt", "weights.pkl", "code.py"])
def test_classification_keeps_unsafe_files_blocked(name):
    assert classify_hf_repo_file("weights.GGUF") == (True, "gguf")
    assert classify_hf_repo_file(name)[0] is False


def test_search_adds_gguf_and_model_hints():
    def opener(request):
        assert "filter" not in parse_qs(urlsplit(request.full_url).query)
        return HttpResponse([
            {
                "id": "repo/Qwen2.5-0.5B-GGUF", "sha": SHA, "pipeline_tag": "image-text-to-text",
                "tags": ["language:vi", "gguf"],
                "siblings": [
                    {"rfilename": "model-Q5_K_M.gguf", "size": 60},
                    {"rfilename": "model-Q4_K_M.gguf", "size": 40},
                    {"rfilename": "../unsafe-Q4_0.gguf", "size": 30},
                ],
            },
            {"id": "openai/whisper-small", "pipeline_tag": "automatic-speech-recognition"},
            {"id": "repo/name", "tags": ["7B"]},
        ])

    model, whisper, text = HuggingFaceHubClient(opener=opener).search("Qwen", safetensors_only=False)["results"]
    assert model["has_gguf"] is True
    assert model["total_gguf_bytes"] == 100
    assert model["gguf_files"] == [
        {"path": "model-Q4_K_M.gguf", "size": 40, "quant": "Q4_K_M", "recommended": True},
        {"path": "model-Q5_K_M.gguf", "size": 60, "quant": "Q5_K_M", "recommended": False},
    ]
    assert model["model_family_hint"] == "vlm"
    assert model["parameter_count_hint"] == "0.5B"
    assert whisper["model_family_hint"] == "whisper_asr"
    assert text["model_family_hint"] == "text_llm"
    assert text["parameter_count_hint"] == "7B"


@pytest.mark.parametrize("cross_origin", [False, True])
def test_pinned_tree_pagination(cross_origin):
    def opener(request):
        if "cursor=" in request.full_url:
            assert request.full_url.startswith("https://huggingface.co/")
            return HttpResponse([{"path": "part-two.gguf"}])
        next_url = request.full_url + "&cursor=next"
        if cross_origin:
            next_url = next_url.replace("huggingface.co", "example.org")
        return HttpResponse([{"path": "part-one.gguf"}], headers={"Link": f'<{next_url}>; rel="next"'})

    client = HuggingFaceHubClient(opener=opener)
    if cross_origin:
        with pytest.raises(StudioError, match="pagination URL"):
            client.list_tree("org/model", SHA)
    else:
        assert [file["path"] for file in client.list_tree("org/model", SHA)] == ["part-one.gguf", "part-two.gguf"]


@pytest.mark.parametrize("status", [200, 206])
def test_range_download_hashes_entire_file_and_restarts_if_range_ignored(tmp_path, status):
    destination = tmp_path / "weights.gguf"
    partial = tmp_path / ".weights.gguf.part"
    start = 8
    partial.write_bytes(GGUF[:start] if status == 206 else b"stale!!!")
    progress = []

    def opener(request):
        assert request.get_header("Range") == f"bytes={start}-"
        if status == 200:
            return HttpResponse(GGUF, headers={"Content-Length": str(len(GGUF))})
        return HttpResponse(
            GGUF[start:], status=206, headers={"Content-Range": f"bytes {start}-{len(GGUF)-1}/{len(GGUF)}"},
        )

    digest = hashlib.sha256(GGUF).hexdigest()
    result = HuggingFaceHubClient(opener=opener)._download_one_file(
        repo_id="org/model", revision=SHA, kind="model", rfilename=destination.name,
        dest_path=destination, expected_lfs_oid=digest, resume=True,
        on_progress=lambda *args: progress.append(args),
    )
    assert result["sha256"] == digest
    assert destination.read_bytes() == GGUF
    assert progress[0] == (start if status == 206 else 0, len(GGUF))
    assert progress[-1] == (len(GGUF), len(GGUF))
    assert not partial.exists()


def test_invalid_range_restarts_without_retaining_a_stale_partial(tmp_path):
    dest = tmp_path / "model.gguf"
    (tmp_path / ".model.gguf.part").write_bytes(b"x" * len(GGUF))
    requests = []

    def opener(request):
        requests.append(request.get_header("Range"))
        if requests[-1] is not None:
            raise HTTPError(request.full_url, 416, "Requested range not satisfiable", {}, None)
        return HttpResponse(GGUF)

    HuggingFaceHubClient(opener=opener)._download_one_file(
        repo_id="org/model", revision=SHA, kind="model", rfilename=dest.name, dest_path=dest,
        expected_lfs_oid=hashlib.sha256(GGUF).hexdigest(), resume=True,
    )
    assert requests == [f"bytes={len(GGUF)}-", None]
    assert dest.read_bytes() == GGUF


@pytest.mark.parametrize("cancel", [False, True])
def test_range_download_never_publishes_a_bad_prefix_or_cancelled_file(tmp_path, cancel):
    dest = tmp_path / "model.gguf"
    partial = tmp_path / ".model.gguf.part"
    partial.write_bytes(b"bad!")
    progress = []
    client = HuggingFaceHubClient(opener=lambda _: HttpResponse(GGUF[4:], status=206))
    with pytest.raises(StudioError, match="cancelled" if cancel else "SHA-256 mismatch"):
        client._download_one_file(
            repo_id="org/model", revision=SHA, kind="model", rfilename=dest.name, dest_path=dest,
            expected_lfs_oid=hashlib.sha256(GGUF).hexdigest(), resume=True,
            on_progress=lambda *args: progress.append(args),
            cancel_check=lambda: cancel and bool(progress),
        )
    assert not dest.exists()
    assert not partial.exists()


def test_gguf_pull_preserves_multiple_quants_and_rejects_bad_magic(tmp_path):
    paths = ["m-Q4_K_M.gguf", "m-Q5_K_M.gguf", "m-bad.gguf"]

    def opener(request):
        if "/tree/" in request.full_url:
            return HttpResponse([{"path": path, "size": 24} for path in paths])
        return HttpResponse(b"BAD!" + GGUF[4:] if request.full_url.endswith(paths[-1]) else GGUF)

    client = HuggingFaceHubClient(opener=opener)
    pulled = [client.pull("org/model", SHA, tmp_path, selected_files=[path]) for path in paths[:2]]
    assert pulled[0]["local_dir"] != pulled[1]["local_dir"]
    assert all((Path(item["local_dir"]) / path).read_bytes() == GGUF for item, path in zip(pulled, paths, strict=False))
    with pytest.raises(StudioError, match="GGUF magic"):
        client.pull("org/model", SHA, tmp_path, selected_files=[paths[2]])
    assert not list((tmp_path / ".staging").iterdir())
    assert [entry["status"] for entry in list_downloads(tmp_path)].count("completed") == 2
    assert list_downloads(tmp_path)[0]["status"] == "failed"


def test_pull_expands_a_shard_selection_and_obeys_external_cancel(tmp_path):
    paths = [f"m-Q4_K_M-{index:05}-of-00002.gguf" for index in (1, 2)]
    tree = [{"path": path, "size": len(GGUF)} for path in paths]
    cancel = False

    def opener(request):
        if "/tree/" in request.full_url:
            return HttpResponse(tree)
        if cancel:
            cancel_download(tmp_path, list_downloads(tmp_path)[0]["download_id"], cleanup_partial=True)
        return HttpResponse(GGUF)

    client = HuggingFaceHubClient(opener=opener)
    result = client.pull("org/model", SHA, tmp_path, selected_files=[paths[0]])
    assert [file["path"] for file in result["files"]] == paths
    cancel = True
    with pytest.raises(StudioError, match="cancelled"):
        client.pull("org/model", SHA, tmp_path, selected_files=[paths[1]])
    assert list_downloads(tmp_path)[0]["status"] == "cancelled"
    assert (Path(result["local_dir"]) / paths[0]).is_file()
    assert not list((tmp_path / ".staging").iterdir())


def test_download_ledger_is_redacted_bounded_and_cleanup_stays_inside_staging(tmp_path):
    secret = "hf_super_secret_token_987654321"
    record_download_state(tmp_path, DOWNLOAD_ID, status="downloading", file=f"{secret}.gguf", token=secret)
    payload = (tmp_path / "downloads.json").read_text()
    assert secret not in payload
    assert "token" not in list_downloads(tmp_path)[0]
    assert not list(tmp_path.glob(".downloads-*"))

    staging = tmp_path / ".staging" / DOWNLOAD_ID
    staging.mkdir(parents=True)
    (staging / ".file.part").touch()
    (staging / "verified.gguf").touch()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ".keep.part").touch()
    (staging / "outside").symlink_to(outside, target_is_directory=True)
    result = cancel_download(tmp_path, DOWNLOAD_ID, cleanup_partial=True)
    assert result["status"] == "cancelled"
    assert not (staging / ".file.part").exists()
    assert (staging / "verified.gguf").exists()
    assert (outside / ".keep.part").exists()
    assert record_download_state(tmp_path, DOWNLOAD_ID, status="downloading")["status"] == "cancelled"
    for i in range(105):
        record_download_state(tmp_path, f"{i:064x}", status="completed")
    assert len(list_downloads(tmp_path)) == 100


def test_hf_cli_tree_downloads_and_cancel(tmp_path: Path, monkeypatch, capsys):
    service = StudioService(
        tmp_path,
        hf_client_factory=lambda _: HuggingFaceHubClient(
            opener=lambda _: HttpResponse([{"path": "model-Q4_K_M.gguf", "size": GIB}]),
        ),
    )
    service.secret_vault.backend = InMemorySecretBackend()
    monkeypatch.setattr("dataforge_workbench.cli.cmd_hf.StudioService", lambda _: service)
    flags = ["--workspace", str(tmp_path), "--json"]
    assert main(["hf", "tree", "org/model", "--revision", SHA, "--ram-mb", "4096", "--unified", *flags]) == 0
    catalog = json.loads(capsys.readouterr().out)
    assert catalog["gguf_variants"][0]["hardware_fit"]["fit_tier"] == "FULL_GPU_FIT"
    model_dir = service.hf_dir / "models" / "saved"
    model_dir.mkdir(parents=True)
    (model_dir / "weights.gguf").write_bytes(GGUF)
    (model_dir / "manifest.json").write_text(json.dumps({
        "repo_id": "org/model", "revision": SHA, "local_dir": str(model_dir),
        "files": [{"path": "weights.gguf"}], "total_bytes": len(GGUF),
    }))
    record_download_state(service.hf_dir, DOWNLOAD_ID, status="downloading", repo_id="org/model")
    assert main(["hf", "downloads", *flags]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["downloads"][0]["download_id"] == DOWNLOAD_ID
    assert listed["pulled_models"][0]["artifact_path"] == str(model_dir / "weights.gguf")
    assert main(["hf", "cancel", DOWNLOAD_ID, "--cleanup-partial", *flags]) == 0
    assert json.loads(capsys.readouterr().out)["download"]["status"] == "cancelled"
    assert main(["hf", "tree", "org/model", "--revision", "main", *flags]) == 1
    assert json.loads(capsys.readouterr().out)["code"] == "DF618"


@pytest.mark.parametrize(
    ("readme_path", "readme_status", "expected"),
    [
        ("README.md", 200, "# Title\nBody"),
        ("ReadMe.MD", 200, "# Title\nBody"),
        (None, None, ""),
        ("README.md", 404, ""),
    ],
    ids=["present", "mixed-case", "absent", "fetch-failed"],
)
def test_hf_cli_tree_includes_readme_markdown(tmp_path, monkeypatch, capsys, readme_path, readme_status, expected):
    tree_path = f"/api/models/org/model/tree/{SHA}"
    resolve_path = f"/org/model/resolve/{SHA}/README.md"
    entries = [{"path": "model-Q4_K_M.gguf", "size": GIB}]
    if readme_path is not None:
        entries.append({"path": readme_path, "size": 12})
    requests = []

    def opener(request):
        path = urlsplit(request.full_url).path
        requests.append(path)
        if path == tree_path:
            return HttpResponse(entries)
        assert path == resolve_path
        if readme_status == 404:
            raise HTTPError(request.full_url, 404, "Not Found", {}, None)
        return HttpResponse(b"# Title\nBody")

    service = StudioService(tmp_path, hf_client_factory=lambda _: HuggingFaceHubClient(opener=opener))
    service.secret_vault.backend = InMemorySecretBackend()
    monkeypatch.setattr("dataforge_workbench.cli.cmd_hf.StudioService", lambda _: service)

    assert main(["hf", "tree", "org/model", "--revision", SHA, "--workspace", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["readme_markdown"] == expected
    assert requests == ([tree_path] if readme_path is None else [tree_path, resolve_path])


def test_desktop_sidecar_cli_dispatch_forwards_arguments_and_exit_code(monkeypatch):
    cli_args = ["hf", "tree", "org/model", "--revision", SHA, "--json"]
    cli_main = Mock(return_value=7)
    serve = Mock()
    monkeypatch.setattr(sys, "argv", ["dataforge-sidecar", "--cli", *cli_args])
    monkeypatch.setattr("dataforge_workbench.cli.main", cli_main)
    monkeypatch.setattr(desktop_main, "serve", serve)

    assert desktop_main.main() == 7
    cli_main.assert_called_once_with(cli_args)
    serve.assert_not_called()


def test_search_trending_popular_and_safe_avatar_data_urls():
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    seen_urls: list[str] = []

    def opener(request):
        seen_urls.append(request.full_url)
        parsed = urlsplit(request.full_url)
        query = parse_qs(parsed.query)
        if parsed.path == "/api/models":
            assert "search" not in query
            if query.get("sort") == ["trendingScore"]:
                assert query["limit"] == ["40"]
                return HttpResponse([
                    {"id": "Qwen/Qwen3-8B", "sha": SHA, "tags": ["safetensors"]},
                    {"id": "badorg/evil-host", "sha": SHA, "tags": []},
                    {"id": "svgorg/svg-avatar", "sha": SHA, "tags": []},
                ])
            assert query.get("sort") == ["downloads"]
            assert query["limit"] == ["30"]
            return HttpResponse([{"id": "meta-llama/Llama-3.2-3B-Instruct", "sha": SHA}])
        if parsed.path == "/api/organizations/Qwen/avatar":
            return HttpResponse({"avatarUrl": "https://cdn-avatars.huggingface.co/v1/qwen.png"})
        if parsed.path == "/api/organizations/badorg/avatar":
            return HttpResponse({"avatarUrl": "https://evil.example.com/logo.png"})
        if parsed.path == "/api/organizations/svgorg/avatar":
            return HttpResponse({"avatarUrl": "https://cdn-avatars.huggingface.co/v1/bad.svg"})
        if parsed.path == "/v1/qwen.png":
            assert "Authorization" not in request.headers
            return HttpResponse(png_bytes)
        if parsed.path == "/v1/bad.svg":
            return HttpResponse(b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>")
        raise HTTPError(request.full_url, 404, "Not Found", {}, None)

    client = HuggingFaceHubClient(token="hf_secret_token_should_not_leak", opener=opener)
    trending = client.search("__trending__", limit=40, safetensors_only=False, include_avatars=True)
    assert trending["count"] == 3
    qwen_item, evil_item, svg_item = trending["results"]
    assert qwen_item["avatar_data_url"].startswith("data:image/png;base64,")
    assert evil_item["avatar_data_url"] == ""
    assert svg_item["avatar_data_url"] == ""
    assert not any("evil.example.com" in u for u in seen_urls)

    popular = client.search("__popular__", limit=30, safetensors_only=False, include_avatars=False)
    assert popular["results"][0]["repo_id"] == "meta-llama/Llama-3.2-3B-Instruct"
    assert popular["results"][0]["avatar_data_url"] == ""
