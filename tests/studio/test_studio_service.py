"""Tests for StudioService orchestration across notebook_fallback and mocked Colab API."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from urllib.error import HTTPError, URLError
from urllib.request import Request
from urllib.response import addinfourl

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.protocol import parse_request
from dataforge_workbench.studio.colab import ColabApiClient
from dataforge_workbench.studio.huggingface import HuggingFaceHubClient
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.service import StudioService


@pytest.mark.parametrize("token", [None, ""])
def test_hf_search_without_token(token: str | None) -> None:
    opener = Mock(return_value=BytesIO(b'[{"id":"org/public-model"}]'))

    result = HuggingFaceHubClient(token, opener=opener).search("public-model")

    assert [entry["repo_id"] for entry in result["results"]] == ["org/public-model"]
    opener.assert_called_once()
    assert not opener.call_args.args[0].has_header("Authorization")


@pytest.mark.parametrize("kind", ["model", "dataset"])
def test_hf_search_retries_anonymously_when_token_is_rejected(kind: str) -> None:
    opener = Mock(side_effect=[
        HTTPError("", 401, "Unauthorized", {}, None),
        BytesIO(b'[{"id":"org/public-repo"}]'),
    ])

    result = HuggingFaceHubClient("invalid-token", opener=opener).search("public-repo", kind=kind)

    assert [entry["repo_id"] for entry in result["results"]] == ["org/public-repo"]
    authenticated, anonymous = [call.args[0] for call in opener.call_args_list]
    assert authenticated.full_url == anonymous.full_url
    assert authenticated.get_header("Authorization") == "Bearer invalid-token"
    assert not anonymous.has_header("Authorization")


def test_hf_list_tree_keeps_pagination_anonymous_after_token_rejection() -> None:
    requests: list[Request] = []

    def opener(request: Request) -> addinfourl:
        requests.append(request)
        if request.has_header("Authorization"):
            raise HTTPError(request.full_url, 401, "Unauthorized", {}, None)
        if request.full_url.endswith("&cursor=next"):
            return addinfourl(BytesIO(b'[{"path":"config.json"}]'), {}, request.full_url, 200)
        next_url = f"{request.full_url}&cursor=next"
        headers = {"Link": f'<{next_url}>; rel="next"'}
        return addinfourl(BytesIO(b'[{"path":"model.safetensors"}]'), headers, request.full_url, 200)

    entries = HuggingFaceHubClient("invalid-token", opener=opener).list_tree("org/public-model", "a" * 40)

    assert [entry["path"] for entry in entries] == ["model.safetensors", "config.json"]
    authenticated, anonymous, next_page = requests
    assert authenticated.full_url == anonymous.full_url
    assert next_page.full_url == f"{anonymous.full_url}&cursor=next"
    assert authenticated.get_header("Authorization") == "Bearer invalid-token"
    assert not anonymous.has_header("Authorization")
    assert not next_page.has_header("Authorization")


@pytest.mark.parametrize("anonymous_status", [401, 403])
def test_hf_list_tree_propagates_anonymous_access_denial(anonymous_status: int) -> None:
    opener = Mock(side_effect=[
        HTTPError("", 401, "Unauthorized", {}, None),
        HTTPError("", anonymous_status, "Access denied", {}, None),
    ])
    client = HuggingFaceHubClient("invalid-token", opener=opener)

    with pytest.raises(StudioError, match=f"HTTP {anonymous_status}") as exc_info:
        client.list_tree("org/restricted-model", "a" * 40)

    assert exc_info.value.code == "DF618"
    authenticated, anonymous = [call.args[0] for call in opener.call_args_list]
    assert authenticated.get_header("Authorization") == "Bearer invalid-token"
    assert not anonymous.has_header("Authorization")


def test_hf_fetch_readme_strips_yaml_frontmatter() -> None:
    opener = Mock(return_value=BytesIO(b"---\nlicense: apache-2.0\n---\n# Title\nBody"))
    client = HuggingFaceHubClient(opener=opener)

    assert client.fetch_readme("org/model", "a" * 40) == "# Title\nBody"


def test_hf_fetch_readme_redacts_tokens_and_preserves_markdown() -> None:
    token = "hf_" + "example_token_for_readme"
    opener = Mock(return_value=BytesIO(f"# Title\nExample: `{token}`\n**Body**".encode()))
    client = HuggingFaceHubClient(opener=opener)

    assert client.fetch_readme("org/model", "a" * 40) == "# Title\nExample: `[REDACTED_TOKEN]`\n**Body**"


@pytest.mark.parametrize("status", [401, 403])
def test_hf_fetch_readme_retries_anonymously_when_token_is_rejected(status: int) -> None:
    revision = "a" * 40
    url = f"https://huggingface.co/org/model/resolve/{revision}/README.md"
    opener = Mock(side_effect=[HTTPError(url, status, "Access denied", {}, None), BytesIO(b"# Title")])
    client = HuggingFaceHubClient("invalid-token", opener=opener)

    assert client.fetch_readme("org/model", revision) == "# Title"
    authenticated, anonymous = [call.args[0] for call in opener.call_args_list]
    assert authenticated.full_url == anonymous.full_url == url
    assert authenticated.get_header("Authorization") == "Bearer invalid-token"
    assert not anonymous.has_header("Authorization")


@pytest.mark.parametrize(
    "error",
    [HTTPError("", 404, "Not Found", {}, None), URLError("Connection unavailable")],
    ids=["not-found", "network-error"],
)
def test_hf_fetch_readme_returns_empty_when_unavailable(error: URLError) -> None:
    opener = Mock(side_effect=error)
    client = HuggingFaceHubClient("configured-token", opener=opener)

    assert client.fetch_readme("org/model", "a" * 40) == ""
    opener.assert_called_once()


def test_hf_fetch_readme_reads_at_most_max_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    preview = "# Tiêu đề"
    max_bytes = len(preview.encode())
    response = BytesIO(f"{preview}\nBody after the byte limit".encode())
    read = Mock(wraps=response.read)
    monkeypatch.setattr(response, "read", read)
    client = HuggingFaceHubClient(opener=Mock(return_value=response))

    assert client.fetch_readme("org/model", "a" * 40, max_bytes=max_bytes) == preview
    read.assert_called_once_with(max_bytes)


def _fake_colab_client_factory(token: str) -> ColabApiClient:
    def transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, dict[str, str], bytes]:
        if url.endswith("/runtimespecs"):
            return (
                200,
                {},
                json.dumps(
                    {"runtimeSpecs": [{"acceleratorType": "NVIDIA_L4", "eligible": True}]}
                ).encode(),
            )
        if "/runtimes?requestId=" in url and method == "POST":
            return (
                200,
                {},
                json.dumps(
                    {
                        "done": True,
                        "response": {
                            "name": "projects/p/locations/us/runtimes/rt-99",
                            "connectionInfo": {
                                "url": "https://rt-99.prod.colab.dev",
                                "token": "jup-99",
                            },
                        },
                    }
                ).encode(),
            )
        if "/api/contents/" in url and method == "PUT":
            return 201, {}, json.dumps({"ok": True}).encode()
        if url.endswith("/api/sessions") and method == "POST":
            return 201, {}, json.dumps({"id": "s-99", "kernel": {"id": "k-99"}}).encode()
        if url.endswith("/api/kernels/k-99/execute") and method == "POST":
            assert body is not None
            payload = json.loads(body.decode("utf-8"))
            code = payload["code"]
            if "steering_extracted" in code:
                stdout = (
                    "DATAFORGE_EVENT:"
                    + json.dumps(
                        {
                            "stage": "steering_extracted",
                            "layer_index": 18,
                            "vector_dim": 4,
                            "vector": [0.0, 1.0, 0.0, 0.0],
                            "top_neurons": [
                                {"neuron_index": 1, "weight": 0.98, "polarity": "positive"}
                            ],
                        }
                    )
                    + "\n"
                )
            elif "comparison_completed" in code:
                stdout = (
                    "DATAFORGE_EVENT:"
                    + json.dumps(
                        {
                            "stage": "comparison_completed",
                            "base_output": "Long rambling base answer.",
                            "steered_output": "Concise verified answer.",
                            "trait_score_base": -0.2,
                            "trait_score_steered": 1.45,
                        }
                    )
                    + "\n"
                )
            else:
                stdout = (
                    "DATAFORGE_EVENT:"
                    + json.dumps({"stage": "training_completed", "train_loss": 0.31})
                    + "\n"
                )
            return 200, {}, json.dumps({"status": "ok", "stdout": stdout}).encode()
        if "/runtimes/rt-99" in url and method == "DELETE":
            return 200, {}, b"{}"
        raise AssertionError(f"Unexpected transport call: {method} {url}")

    return ColabApiClient(token, transport=transport)


def test_studio_service_notebook_fallback_flow(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    init_workspace(ws)
    svc = StudioService(ws)

    status = svc.colab_configure(
        client_id="demo-client.apps.googleusercontent.com",
        default_spec="gpu_t4",
        execution_mode="notebook_fallback",
    )
    assert status["execution_mode"] == "notebook_fallback"
    assert status["connected"] is False
    assert svc.colab_list_specs()["source"] == "cached_catalog"

    svc.pairs_add(
        trait="concise",
        prompt="Explain SHA-256.",
        positive_response="SHA-256 outputs a fixed 256-bit cryptographic digest.",
        negative_response="Let us start from ancient ciphers and wander off topic.",
    )
    ft = svc.finetune_launch(
        base_model="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        records=[{"input": "Explain SHA-256.", "output": "Fixed 256-bit digest."}],
    )
    assert ft["run"]["status"] == "ready_for_colab_notebook"
    assert Path(ft["run"]["artifacts"]["notebook_path"]).is_file()

    extracted = svc.steering_extract(
        base_model="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        trait="concise",
        layer_fraction=0.6,
    )
    vector_id = extracted["vector"]["vector_id"]
    assert Path(extracted["vector"]["notebook_path"]).is_file()

    compared = svc.steering_compare(
        vector_id=vector_id,
        prompt="Explain SHA-256.",
        alpha=1.2,
        bake_mode="orthogonalize",
    )
    assert compared["comparison"]["mode"] == "dry_run_preview"
    assert Path(compared["comparison"]["notebook_path"]).is_file()
    assert svc.overview()["counts"]["runs"] == 3


def test_studio_service_live_colab_api_mock_flow(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    init_workspace(ws)
    svc = StudioService(ws, colab_client_factory=_fake_colab_client_factory)

    svc.token_store.save_token(access_token="mock-live-token")
    svc.colab_configure(
        client_id="demo-client",
        default_spec="gpu_l4",
        execution_mode="colab_api",
    )
    specs = svc.colab_list_specs()
    assert specs["source"] == "live_api"

    svc.pairs_add(
        trait="concise",
        prompt="Explain SHA-256.",
        positive_response="Fixed 256-bit cryptographic digest.",
        negative_response="Rambling narrative.",
    )
    extracted = svc.steering_extract(
        base_model="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        trait="concise",
    )
    vector_id = extracted["vector"]["vector_id"]
    assert extracted["run"]["status"] == "completed"
    assert extracted["vector"]["target_layers"] == [18]
    assert extracted["vector"]["top_neurons"][0]["neuron_index"] == 1

    ft = svc.finetune_launch(
        base_model="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        records=[{"input": "Hi", "output": "Hello."}],
        vaccine_vector_id=vector_id,
    )
    assert ft["run"]["status"] == "completed"
    assert ft["run"]["events"][0]["train_loss"] == 0.31

    compared = svc.steering_compare(
        vector_id=vector_id,
        prompt="Explain SHA-256.",
        alpha=1.5,
        bake_mode="none",
    )
    assert compared["comparison"]["mode"] == "live_colab"
    assert compared["comparison"]["steered_output"] == "Concise verified answer."
    assert compared["comparison"]["trait_score_delta"] == 1.65


def test_studio_cli_subcommands(tmp_path: Path, capsys) -> None:
    from dataforge_workbench.cli.main import main as cli_main
    from dataforge_workbench.cli.single_node import init_workspace

    ws = tmp_path / "cli-ws"
    ws.mkdir()
    init_workspace(ws)

    exit_code = cli_main(
        [
            "studio",
            "pairs-add",
            "--workspace",
            str(ws),
            "--trait",
            "concise",
            "--prompt",
            "Define LoRA",
            "--positive",
            "Low-rank adaptation freezes base weights.",
            "--negative",
            "Long story about neural networks.",
            "--json",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["created"] is True

    exit_ov = cli_main(["studio", "overview", "--workspace", str(ws), "--json"])
    assert exit_ov == 0
    ov = json.loads(capsys.readouterr().out)
    assert ov["data"]["counts"]["pairs"] == 1


def test_studio_service_colab_login_updates_mode_without_leaking_tokens(tmp_path: Path) -> None:
    import io
    import threading
    from urllib.parse import parse_qs, urlparse

    ws = tmp_path / "login-ws"
    ws.mkdir()
    init_workspace(ws)
    client_file = tmp_path / "client_secret_demo.json"
    client_file.write_text(
        json.dumps({"installed": {"client_id": "cid-demo", "client_secret": "sec-demo"}}),
        encoding="utf-8",
    )

    def fake_token_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, dict[str, str], bytes]:
        return (
            200,
            {},
            json.dumps(
                {
                    "access_token": "ya29.service-secret",
                    "refresh_token": "1//service-refresh",
                    "expires_in": 3600,
                }
            ).encode(),
        )

    holder: dict[str, object] = {}

    class _FakeServer:
        server_address = ("127.0.0.1", 54322)

        def __init__(self, handler_cls) -> None:
            self._handler_cls = handler_cls
            self._stop = threading.Event()

        def serve_forever(self, poll_interval: float = 0.1) -> None:
            self._stop.wait(timeout=5)

        def trigger(self, auth_url: str) -> None:
            state = parse_qs(urlparse(auth_url).query)["state"][0]
            handler = self._handler_cls.__new__(self._handler_cls)
            handler.path = f"/callback?code=ok&state={state}"
            handler.wfile = io.BytesIO()
            handler.send_response = lambda _c: None
            handler.send_header = lambda _k, _v: None
            handler.end_headers = lambda: None
            handler.do_GET()

        def shutdown(self) -> None:
            self._stop.set()

        def server_close(self) -> None:
            return None

    def make_server(_addr, handler_cls):
        srv = _FakeServer(handler_cls)
        holder["srv"] = srv
        return srv

    svc = StudioService(ws)
    status = svc.colab_login(
        client_id_file=client_file,
        open_browser=False,
        timeout_s=5,
        transport=fake_token_transport,
        server_factory=make_server,
        on_authorize_url=lambda auth_url: holder["srv"].trigger(auth_url),  # type: ignore[attr-defined]
    )
    assert status["connected"] is True
    assert status["execution_mode"] == "colab_api"
    assert status["client_id"] == "cid-demo"
    assert "service-secret" not in json.dumps(status)


def test_studio_service_colab_login_uses_environment_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "login-env-ws"
    ws.mkdir()
    init_workspace(ws)
    monkeypatch.setenv("DATAFORGE_SECRET_BACKEND", "file")
    monkeypatch.setenv("DATAFORGE_GOOGLE_OAUTH_CLIENT_ID", "cid-env")
    monkeypatch.setenv("DATAFORGE_GOOGLE_OAUTH_CLIENT_SECRET", "sec-env")
    loopback_login = Mock()
    monkeypatch.setattr("dataforge_workbench.studio.service.run_loopback_oauth_login", loopback_login)

    StudioService(ws).colab_login(client_id="")

    loopback_login.assert_called_once()
    assert loopback_login.call_args.kwargs["client_id"] == "cid-env"
    assert loopback_login.call_args.kwargs["client_secret"] == "sec-env"


def test_notebook_fallback_does_not_refresh_expired_token_offline(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "offline-ws"
    ws.mkdir()
    init_workspace(ws)
    svc = StudioService(ws)
    svc.token_store.save_token(
        access_token="ya29.expired-token",
        refresh_token="1//refresh-token",
        expires_in_seconds=60,
        client_id="cid-offline",
    )
    # Force expired timestamp
    raw = json.loads(svc.token_store.path.read_text(encoding="utf-8"))
    raw["expires_at"] = "2020-01-01T00:00:00Z"
    svc.token_store.path.write_text(json.dumps(raw), encoding="utf-8")

    monkeypatch.setattr(
        "dataforge_workbench.studio.colab.refresh_oauth_token",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("must not hit network in notebook_fallback")),
    )
    ft = svc.finetune_launch(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        records=[{"input": "A", "output": "B"}],
        execution_mode="notebook_fallback",
    )
    assert ft["run"]["status"] == "ready_for_colab_notebook"
    assert Path(ft["run"]["artifacts"]["notebook_path"]).is_file()


def test_colab_api_downloads_adapter_before_cleanup_and_async_mode(tmp_path: Path) -> None:
    import base64
    import io
    import time
    import zipfile

    ws = tmp_path / "dl-ws"
    ws.mkdir()
    init_workspace(ws)
    deleted: list[str] = []

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("adapter_config.json", '{"r": 16}')
    zip_b64 = base64.b64encode(zip_buf.getvalue()).decode("ascii")
    summary_b64 = base64.b64encode(b'{"train_loss": 0.42}').decode("ascii")

    def download_client_factory(token: str) -> ColabApiClient:
        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
            if "/runtimes?requestId=" in url and method == "POST":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "response": {
                                "name": "projects/p/locations/us/runtimes/rt-dl",
                                "connectionInfo": {"url": "https://rt-dl.prod.colab.dev", "token": "j-dl"},
                            },
                        }
                    ).encode(),
                )
            if "/api/contents/" in url and method == "PUT":
                return 201, {}, b"{}"
            if url.endswith("/api/sessions") and method == "POST":
                return 201, {}, json.dumps({"id": "s-dl", "kernel": {"id": "k-dl"}}).encode()
            if url.endswith("/api/kernels/k-dl/execute") and method == "POST":
                stdout = "DATAFORGE_EVENT:" + json.dumps(
                    {
                        "stage": "training_completed",
                        "train_loss": 0.42,
                        "adapter_zip_path": "dataforge_outputs/ft/ft_adapter.zip",
                        "summary_path": "dataforge_outputs/ft/training_summary.json",
                    }
                ) + "\n"
                return 200, {}, json.dumps({"status": "ok", "stdout": stdout}).encode()
            if "/api/contents/content/dataforge_outputs/ft/ft_adapter.zip" in url and method == "GET":
                assert "projects/p/locations/us/runtimes/rt-dl" not in deleted
                return 200, {}, json.dumps({"format": "base64", "content": zip_b64}).encode()
            if "/api/contents/content/dataforge_outputs/ft/training_summary.json" in url and method == "GET":
                return 200, {}, json.dumps({"format": "base64", "content": summary_b64}).encode()
            if "/runtimes/rt-dl" in url and method == "DELETE":
                deleted.append("projects/p/locations/us/runtimes/rt-dl")
                return 200, {}, b"{}"
            raise AssertionError(f"Unexpected transport call: {method} {url}")

        return ColabApiClient(token, transport=transport)

    svc = StudioService(ws, colab_client_factory=download_client_factory)
    svc.token_store.save_token(access_token="mock-live-dl")
    svc.colab_configure(client_id="cid", default_spec="gpu_t4", execution_mode="colab_api")

    launched = svc.finetune_launch(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        records=[{"input": "Hi", "output": "Xin chào"}],
        async_mode=True,
    )
    run_id = launched["run"]["run_id"]
    final_run = launched["run"]
    for _ in range(40):
        runs = svc.runs_list()["runs"]
        matched = next(item for item in runs if item["run_id"] == run_id)
        if matched["status"] in {"completed", "failed"}:
            final_run = matched
            break
        time.sleep(0.05)

    assert final_run["status"] == "completed"
    assert final_run["config_summary"]["train_loss"] == 0.42
    adapter_zip = Path(final_run["artifacts"]["adapter_zip_path"])
    assert adapter_zip.is_file()
    assert Path(final_run["artifacts"]["training_summary_path"]).is_file()
    assert len(deleted) == 1


def test_gpu_fallback_opt_in_and_adapter_compare_flow(tmp_path: Path) -> None:
    import zipfile

    import pytest

    from dataforge_workbench.studio.models import StudioError

    ws = tmp_path / "fb-ws"
    ws.mkdir()
    init_workspace(ws)

    def quota_client_factory(token: str) -> ColabApiClient:
        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
            if url.endswith("/runtimespecs"):
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "runtimeSpecs": [
                                {"key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}, "eligible": True},
                                {"key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}, "eligible": False},
                                {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}, "eligible": True},
                            ]
                        }
                    ).encode(),
                )
            if "/runtimes?requestId=" in url and method == "POST":
                assert body is not None
                spec = json.loads(body.decode("utf-8"))["runtimeSpec"]
                if spec["accelerator"] == "T4":
                    return (
                        200,
                        {},
                        json.dumps(
                            {
                                "done": True,
                                "error": {
                                    "code": 9,
                                    "message": "CreateAssignment: generic::resource_exhausted",
                                    "details": [{"reason": "NO_RUNTIMES"}],
                                },
                            }
                        ).encode(),
                    )
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "response": {
                                "name": "projects/p/locations/us/runtimes/rt-l4-ok",
                                "connectionInfo": {"url": "https://rt-l4-ok.prod.colab.dev", "token": "j-l4"},
                            },
                        }
                    ).encode(),
                )
            if "/api/contents/" in url and method == "PUT":
                return 201, {}, b"{}"
            if url.endswith("/api/sessions") and method == "POST":
                return 201, {}, json.dumps({"id": "s-l4", "kernel": {"id": "k-l4"}}).encode()
            if url.endswith("/api/kernels/k-l4/execute") and method == "POST":
                assert body is not None
                code = json.loads(body.decode("utf-8"))["code"]
                if "adapter_comparison_completed" in code:
                    ev = {
                        "stage": "adapter_comparison_completed",
                        "base_output": "Base literal translation",
                        "finetuned_output": "Natural Vietnamese translation",
                    }
                else:
                    ev = {"stage": "training_completed", "train_loss": 0.55}
                return 200, {}, json.dumps({"status": "ok", "stdout": f"DATAFORGE_EVENT:{json.dumps(ev)}\n"}).encode()
            if "/runtimes/rt-l4-ok" in url and method == "DELETE":
                return 200, {}, b"{}"
            raise AssertionError(f"Unexpected transport call: {method} {url}")

        return ColabApiClient(token, transport=transport)

    svc = StudioService(ws, colab_client_factory=quota_client_factory)
    svc.token_store.save_token(access_token="mock-fb-tok")

    # Default allow_gpu_fallback=False gives actionable hint without switching GPU.
    st_off = svc.colab_configure(client_id="cid", default_spec="gpu_t4", execution_mode="colab_api")
    assert st_off["allow_gpu_fallback"] is False
    with pytest.raises(StudioError, match="Enable Auto GPU fallback"):
        svc.finetune_launch(
            base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
            records=[{"input": "A", "output": "B"}],
        )

    # Missing run fails cleanly with DF102.
    with pytest.raises(StudioError) as missing_err:
        svc.adapter_compare(run_id="ft-does-not-exist", prompt="Hello")
    assert missing_err.value.code == "DF102"

    # Opt-in allow_gpu_fallback=True falls back to eligible gpu_l4 and records metadata.
    st_on = svc.colab_configure(
        client_id="cid",
        default_spec="gpu_t4",
        execution_mode="colab_api",
        allow_gpu_fallback=True,
    )
    assert st_on["allow_gpu_fallback"] is True

    ft = svc.finetune_launch(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        records=[{"input": "A", "output": "B"}],
    )
    run = ft["run"]
    assert run["status"] == "completed"
    assert run["runtime_spec"] == "gpu_l4"
    assert run["config_summary"]["requested_runtime_spec"] == "gpu_t4"
    assert run["config_summary"]["gpu_fallback_used"] is True

    # Attach a real local adapter zip to exercise both notebook_fallback and live adapter_compare.
    zip_path = ws / "studio" / "adapters" / run["run_id"] / f"{run['run_id']}_adapter.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("adapter_config.json", '{"r": 16}')
    run["artifacts"]["adapter_zip_path"] = str(zip_path)
    (ws / "studio" / "runs" / f"{run['run_id']}.json").write_text(json.dumps(run), encoding="utf-8")

    dry = svc.adapter_compare(
        run_id=run["run_id"],
        prompt="おはよう",
        execution_mode="notebook_fallback",
    )
    assert dry["comparison"]["mode"] == "dry_run_preview"
    assert Path(dry["comparison"]["notebook_path"]).is_file()

    live = svc.adapter_compare(
        run_id=run["run_id"],
        prompt="おはよう",
        execution_mode="colab_api",
    )
    assert live["comparison"]["mode"] == "live_colab"
    assert live["comparison"]["base_output"] == "Base literal translation"
    assert live["comparison"]["finetuned_output"] == "Natural Vietnamese translation"
    assert live["run"]["kind"] == "adapter_eval"
    assert live["run"]["runtime_spec"] == "gpu_l4"


def test_adapter_compare_persists_sanitized_failed_run_record(tmp_path: Path) -> None:
    import zipfile

    import pytest

    from dataforge_workbench.studio.models import StudioError

    ws = tmp_path / "fail-eval-ws"
    ws.mkdir()
    init_workspace(ws)

    def failing_factory(token: str) -> ColabApiClient:
        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
            if "/runtimes?requestId=" in url and method == "POST":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "response": {
                                "name": "projects/p/locations/us/runtimes/rt-fail",
                                "connectionInfo": {"url": "https://rt-fail.prod.colab.dev", "token": "j-fail"},
                            },
                        }
                    ).encode(),
                )
            if "/api/contents/" in url and method == "PUT":
                return 413, {}, b"Payload Too Large"
            if "/runtimes/rt-fail" in url and method == "DELETE":
                return 200, {}, b"{}"
            raise AssertionError(f"Unexpected transport call: {method} {url}")

        return ColabApiClient(token, transport=transport)

    svc = StudioService(ws, colab_client_factory=failing_factory)
    svc.token_store.save_token(access_token="ya29.secret-should-not-leak")
    svc.colab_configure(client_id="cid", default_spec="gpu_t4", execution_mode="colab_api")

    ft = svc.finetune_launch(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        records=[{"input": "A", "output": "B"}],
        execution_mode="notebook_fallback",
    )
    ft_run = ft["run"]
    zip_path = ws / "studio" / "adapters" / ft_run["run_id"] / f"{ft_run['run_id']}_adapter.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("adapter_config.json", '{"r": 16}')
    ft_run["status"] = "completed"
    ft_run["artifacts"]["adapter_zip_path"] = str(zip_path)
    (ws / "studio" / "runs" / f"{ft_run['run_id']}.json").write_text(json.dumps(ft_run), encoding="utf-8")

    with pytest.raises(StudioError, match="Colab HTTP 413"):
        svc.adapter_compare(
            run_id=ft_run["run_id"],
            prompt="Translate:\nHello",
            execution_mode="colab_api",
        )

    eval_runs = [r for r in svc.runs_list()["runs"] if r["kind"] == "adapter_eval"]
    assert len(eval_runs) == 1
    assert eval_runs[0]["status"] == "failed"
    assert "Colab HTTP 413" in str(eval_runs[0]["error"])
    assert "ya29.secret-should-not-leak" not in json.dumps(eval_runs[0])


def test_colab_gpu_auto_shutdown_and_expired_token_cleanup(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "auto-shutdown-ws"
    ws.mkdir()
    init_workspace(ws)
    delete_tokens: list[str] = []

    def token_rotating_factory(token: str) -> ColabApiClient:
        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
            if "/runtimes?requestId=" in url and method == "POST":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "response": {
                                "name": "projects/p/locations/us/runtimes/rt-ephemeral",
                                "connectionInfo": {
                                    "url": "https://rt-ephemeral.prod.colab.dev",
                                    "token": "j-ephemeral",
                                },
                            },
                        }
                    ).encode(),
                )
            if "/api/contents/" in url and method == "PUT":
                return 201, {}, b"{}"
            if url.endswith("/api/sessions") and method == "POST":
                return 201, {}, json.dumps({"id": "s-eph", "kernel": {"id": "k-eph"}}).encode()
            if url.endswith("/api/kernels/k-eph/execute") and method == "POST":
                stdout = "DATAFORGE_EVENT:" + json.dumps({"stage": "training_completed", "train_loss": 0.42}) + "\n"
                return 200, {}, json.dumps({"status": "ok", "stdout": stdout}).encode()
            if "/runtimes/rt-ephemeral" in url and method == "DELETE":
                auth_header = headers.get("Authorization", "")
                delete_tokens.append(auth_header)
                if auth_header == "Bearer expired-token":
                    return 401, {}, b"Unauthorized"
                return 200, {}, b"{}"
            raise AssertionError(f"Unexpected transport call: {method} {url}")

        return ColabApiClient(token, transport=transport)

    svc = StudioService(ws, colab_client_factory=token_rotating_factory)
    # Seed legacy config with keep_alive=True and verify colab_configure forces keep_alive=False.
    svc.studio_dir.mkdir(parents=True, exist_ok=True)
    (svc.config_path).write_text(
        json.dumps(
            {
                "client_id": "cid",
                "default_spec": "gpu_t4",
                "execution_mode": "colab_api",
                "keep_alive": True,
            }
        ),
        encoding="utf-8",
    )
    status = svc.colab_configure(client_id="cid", default_spec="gpu_t4", execution_mode="colab_api")
    assert status["keep_alive"] is False

    svc.token_store.save_token(access_token="expired-token", refresh_token="refresh-ok", client_id="cid")
    calls = {"count": 0}

    def fake_ensure_fresh(*, client_id: str = "", within_seconds: int = 120) -> str:
        calls["count"] += 1
        return "expired-token" if calls["count"] == 1 else "fresh-refreshed-token"

    monkeypatch.setattr(svc.token_store, "ensure_fresh_access_token", fake_ensure_fresh)
    ft = svc.finetune_launch(
        base_model="facebook/nllb-200-distilled-600M",
        records=[{"input": "こんにちは", "output": "Xin chào"}],
    )
    assert ft["run"]["status"] == "completed"
    assert ft["run"]["config_summary"]["gpu_auto_shutdown"] is True
    assert delete_tokens == ["Bearer expired-token", "Bearer fresh-refreshed-token"]


def test_steering_extract_downloads_dense_vector_and_compare_blocks_sparse_without_gpu(tmp_path: Path) -> None:
    import base64

    ws = tmp_path / "vec-dl-ws"
    ws.mkdir()
    init_workspace(ws)
    created_runtimes = 0
    dense_vec = [round(0.5 if i == 3 else (0.1 if i % 2 == 0 else -0.05), 6) for i in range(64)]
    remote_payload = {
        "trait": "concise_style",
        "base_model": "Qwen/Qwen3-0.6B",
        "target_layers": [17],
        "layer_fraction": 0.6,
        "pair_count": 1,
        "vector_dim": 64,
        "top_neurons": [{"neuron_index": 3, "weight": 0.5, "polarity": "positive"}],
        "vector": dense_vec,
    }
    vec_b64 = base64.b64encode(json.dumps(remote_payload).encode("utf-8")).decode("ascii")

    def vec_client_factory(token: str) -> ColabApiClient:
        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
            nonlocal created_runtimes
            if "/runtimes?requestId=" in url and method == "POST":
                created_runtimes += 1
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "response": {
                                "name": "projects/p/locations/us/runtimes/rt-vec",
                                "connectionInfo": {"url": "https://rt-vec.prod.colab.dev", "token": "j-v"},
                            },
                        }
                    ).encode(),
                )
            if "/api/contents/" in url and method == "PUT":
                return 201, {}, b"{}"
            if url.endswith("/api/sessions") and method == "POST":
                return 201, {}, json.dumps({"id": "s-v", "kernel": {"id": "k-v"}}).encode()
            if url.endswith("/api/kernels/k-v/execute") and method == "POST":
                stdout = "DATAFORGE_EVENT:" + json.dumps(
                    {
                        "stage": "steering_extracted",
                        "layer_index": 17,
                        "vector_dim": 64,
                        "top_neurons": [{"neuron_index": 3, "weight": 0.5, "polarity": "positive"}],
                        "vector_json_path": "dataforge_steering/concise_style/steering_vector.json",
                    }
                ) + "\n"
                return 200, {}, json.dumps({"status": "ok", "stdout": stdout}).encode()
            if "/api/contents/content/dataforge_steering/concise_style/steering_vector.json" in url and method == "GET":
                return 200, {}, json.dumps({"format": "base64", "content": vec_b64}).encode()
            if "/runtimes/rt-vec" in url and method == "DELETE":
                return 200, {}, b"{}"
            raise AssertionError(f"Unexpected transport call: {method} {url}")

        return ColabApiClient(token, transport=transport)

    svc = StudioService(ws, colab_client_factory=vec_client_factory)
    svc.pairs_add(
        trait="concise_style",
        prompt="Summarize.",
        positive_response="Short answer.",
        negative_response="Very long answer.",
    )
    # First create a pending sparse vector in notebook_fallback mode
    svc.colab_configure(client_id="cid", default_spec="gpu_t4", execution_mode="notebook_fallback")
    sparse_ext = svc.steering_extract(base_model="Qwen/Qwen3-0.6B", trait="concise_style")

    # Switching to colab_api must fail fast before allocating GPU when comparing a sparse vector
    svc.token_store.save_token(access_token="mock-live-token")
    svc.colab_configure(client_id="cid", default_spec="gpu_t4", execution_mode="colab_api")
    with pytest.raises(StudioError) as exc_info:
        svc.steering_compare(vector_id=sparse_ext["vector"]["vector_id"], prompt="Test prompt")
    assert exc_info.value.code == "DF618"
    assert created_runtimes == 0

    # Live extraction downloads steering_vector.json and populates dense vector
    live_ext = svc.steering_extract(base_model="Qwen/Qwen3-0.6B", trait="concise_style")
    assert created_runtimes == 1
    inspected = svc.vector_inspect(vector_id=live_ext["vector"]["vector_id"])
    assert inspected["has_dense_vector"] is True
    assert inspected["vector_dim"] == 64
    assert inspected["top_neurons"][0]["neuron_index"] == 3


def test_steering_fallback_diagnostics_and_failed_run_persistence(tmp_path: Path) -> None:
    import base64

    ws = tmp_path / "vec-fallback-ws"
    ws.mkdir()
    init_workspace(ws)
    dense_vec = [round(1.0 if i == 0 else 0.0, 6) for i in range(16)]
    remote_payload = {
        "trait": "concise_style",
        "base_model": "Qwen/Qwen3-0.6B",
        "target_layers": [12],
        "layer_fraction": 0.6,
        "pair_count": 1,
        "vector_dim": 16,
        "raw_diff_norm": 7.5,
        "mean_hidden_norm": 42.25,
        "top_neurons": [{"neuron_index": 0, "weight": 1.0, "polarity": "positive"}],
        "vector": dense_vec,
    }
    vec_b64 = base64.b64encode(json.dumps(remote_payload).encode("utf-8")).decode("ascii")
    fail_compare = {"value": False}

    def fallback_factory(token: str) -> ColabApiClient:
        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
            if url.endswith("/runtimespecs") and method == "GET":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "runtimeSpecs": [
                                {"key": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}, "eligible": True},
                                {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}, "eligible": True},
                            ]
                        }
                    ).encode(),
                )
            if "/runtimes?requestId=" in url and method == "POST":
                spec = json.loads((body or b"{}").decode("utf-8")).get("runtimeSpec") or {}
                if spec.get("accelerator") == "T4":
                    return (
                        200,
                        {},
                        json.dumps(
                            {
                                "done": True,
                                "error": {
                                    "code": 9,
                                    "message": "CreateAssignment: generic::resource_exhausted",
                                    "details": [{"reason": "NO_RUNTIMES"}],
                                },
                            }
                        ).encode(),
                    )
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "response": {
                                "name": "projects/p/locations/us/runtimes/rt-l4",
                                "connectionInfo": {"url": "https://rt-l4.prod.colab.dev", "token": "j-l4"},
                            },
                        }
                    ).encode(),
                )
            if "/api/contents/" in url and method == "PUT":
                return (413, {}, b"Compare upload failed") if fail_compare["value"] else (201, {}, b"{}")
            if url.endswith("/api/sessions") and method == "POST":
                return 201, {}, json.dumps({"id": "s-l4", "kernel": {"id": "k-l4"}}).encode()
            if url.endswith("/api/kernels/k-l4/execute") and method == "POST":
                body_txt = (body or b"").decode("utf-8")
                if "comparison_completed" in body_txt:
                    ev = {
                        "stage": "comparison_completed",
                        "base_output": "verbose base",
                        "steered_output": "- short vi",
                        "trait_score_base": 0.5,
                        "trait_score_steered": 4.2,
                    }
                else:
                    ev = {
                        "stage": "steering_extracted",
                        "layer_index": 12,
                        "vector_dim": 16,
                        "raw_diff_norm": 7.5,
                        "mean_hidden_norm": 42.25,
                        "top_neurons": [{"neuron_index": 0, "weight": 1.0, "polarity": "positive"}],
                        "vector_json_path": "dataforge_steering/concise_style/steering_vector.json",
                    }
                stdout = "DATAFORGE_EVENT:" + json.dumps(ev) + "\n"
                return 200, {}, json.dumps({"status": "ok", "stdout": stdout}).encode()
            if "/api/contents/content/dataforge_steering/concise_style/steering_vector.json" in url and method == "GET":
                return 200, {}, json.dumps({"format": "base64", "content": vec_b64}).encode()
            if "/runtimes/rt-l4" in url and method == "DELETE":
                return 200, {}, b"{}"
            raise AssertionError(f"Unexpected transport call: {method} {url}")

        return ColabApiClient(token, transport=transport)

    svc = StudioService(ws, colab_client_factory=fallback_factory)
    svc.pairs_add(
        trait="concise_style",
        prompt="Tóm tắt.",
        positive_response="- Ngắn gọn.",
        negative_response="Long English paragraph.",
    )
    svc.token_store.save_token(access_token="ya29.secret-test-fallback")
    svc.colab_configure(
        client_id="cid",
        default_spec="gpu_t4",
        execution_mode="colab_api",
        allow_gpu_fallback=True,
    )

    ext = svc.steering_extract(base_model="Qwen/Qwen3-0.6B", trait="concise_style")
    assert ext["run"]["runtime_spec"] == "gpu_l4"
    assert ext["run"]["config_summary"]["gpu_fallback_used"] is True
    assert ext["run"]["config_summary"]["gpu_auto_shutdown"] is True
    assert ext["run"]["config_summary"]["raw_diff_norm"] == 7.5
    assert ext["run"]["config_summary"]["mean_hidden_norm"] == 42.25
    saved_vec = json.loads(Path(ext["vector"]["vector_path"]).read_text(encoding="utf-8"))
    assert saved_vec["raw_diff_norm"] == 7.5
    assert saved_vec["mean_hidden_norm"] == 42.25

    cmp_ok = svc.steering_compare(vector_id=ext["vector"]["vector_id"], prompt="Test")
    assert cmp_ok["run"]["runtime_spec"] == "gpu_l4"
    assert cmp_ok["run"]["config_summary"]["gpu_fallback_used"] is True
    assert cmp_ok["run"]["config_summary"]["gpu_auto_shutdown"] is True

    cmp_high_alpha = svc.steering_compare(
        vector_id=ext["vector"]["vector_id"],
        prompt="Test wide alpha",
        alpha=10.0,
        execution_mode="notebook_fallback",
    )
    assert cmp_high_alpha["comparison"]["alpha"] == 10.0

    for bad_alpha in (25.0, float("nan"), True):
        with pytest.raises(StudioError, match="between -20.0 and 20.0"):
            svc.steering_compare(
                vector_id=ext["vector"]["vector_id"],
                prompt="Bad alpha",
                alpha=bad_alpha,  # type: ignore[arg-type]
                execution_mode="notebook_fallback",
            )

    fail_compare["value"] = True
    with pytest.raises(StudioError, match="Colab HTTP 413"):
        svc.steering_compare(vector_id=ext["vector"]["vector_id"], prompt="Fail test")
    failed_runs = [r for r in svc.runs_list()["runs"] if r["kind"] == "steering_eval" and r["status"] == "failed"]
    assert len(failed_runs) == 1
    assert "Colab HTTP 413" in str(failed_runs[0]["error"])
    assert "ya29.secret-test-fallback" not in json.dumps(failed_runs[0])


def test_stage2_model_export_batch_eval_telemetry_and_protocol(tmp_path: Path) -> None:
    import time
    import zipfile

    ws = tmp_path / "ws_stage2"
    init_workspace(ws)
    adapter_zip = tmp_path / "lora_qwen.zip"
    with zipfile.ZipFile(adapter_zip, "w") as zf:
        zf.writestr("adapter_config.json", json.dumps({"r": 16, "lora_alpha": 16}))

    vector_json = ws / "studio" / "vectors" / "weights" / "vec-s2.json"
    vector_json.parent.mkdir(parents=True, exist_ok=True)
    vector_json.write_text(
        json.dumps(
            {
                "vector_id": "vec-s2",
                "trait": "concise_vi",
                "base_model": "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
                "target_layers": [16],
                "vector_dim": 4,
                "vector": [0.5, -0.5, 0.5, -0.5],
            }
        ),
        encoding="utf-8",
    )

    remote_export_cfg = {
        "mode": "normal",
        "contents_gguf_hits": 0,
    }
    small_gguf = b"GGUF_BYTES"
    small_gguf_sha = hashlib.sha256(small_gguf).hexdigest()
    large_gguf = (b"\xab\xcd\xef\x01" * 2_400_000) + b"END"
    large_gguf_sha = hashlib.sha256(large_gguf).hexdigest()

    def factory(token: str) -> ColabApiClient:
        def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
            if "/runtimes?requestId=" in url and method == "POST":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "done": True,
                            "response": {
                                "name": "projects/p/locations/us/runtimes/rt-s2",
                                "connectionInfo": {"url": "https://rt-s2.prod.colab.dev", "token": "jup"},
                            },
                        }
                    ).encode(),
                )
            if method == "PUT" and "/api/contents/" in url:
                return 201, {}, b"{}"
            if method == "POST" and "/api/sessions" in url:
                return 201, {}, json.dumps({"id": "s2", "kernel": {"id": "k2"}}).encode()
            if method == "GET" and "/files/" in url:
                name = url.split("?")[0].rsplit("/", 1)[-1]
                mode_now = remote_export_cfg["mode"]
                if mode_now == "no_files_endpoint" and name.endswith(".gguf"):
                    return 404, {}, b"files endpoint unavailable"
                payload = (
                    b"FROM ./qwen-vi-q4_k_m.gguf\n"
                    if name.endswith(".Modelfile")
                    else (large_gguf if mode_now in {"large_export", "corrupt_chunk"} else small_gguf)
                )
                range_hdr = headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    start_s, end_s = range_hdr.removeprefix("bytes=").split("-", 1)
                    start = int(start_s)
                    end = min(len(payload) - 1, int(end_s))
                    chunk_bytes = bytearray(payload[start : end + 1])
                    if mode_now == "corrupt_chunk" and name.endswith(".gguf") and start > 0:
                        chunk_bytes[0] ^= 0xFF
                    return (
                        206,
                        {"Content-Range": f"bytes {start}-{end}/{len(payload)}"},
                        bytes(chunk_bytes),
                    )
                return 200, {"Content-Length": str(len(payload))}, payload
            if method == "GET" and "/api/contents/" in url:
                name = url.split("?")[0].rsplit("/", 1)[-1]
                if name.endswith(".gguf"):
                    remote_export_cfg["contents_gguf_hits"] += 1
                payload = b"FROM ./qwen-vi-q4_k_m.gguf\n" if name.endswith(".Modelfile") else small_gguf
                return (
                    200,
                    {},
                    json.dumps({"format": "base64", "content": __import__("base64").b64encode(payload).decode()}).encode(),
                )
            if method == "DELETE" and "/runtimes/" in url:
                return 200, {}, b"{}"
            return 404, {}, b"{}"

        def ws_exec(_base_url: str, _kid: str, _sid: str, _hdrs: dict[str, str], code: str):
            if "adapter_comparison.json" in code:
                batch = [
                    {"index": 0, "prompt": "P1", "base_output": "b1", "finetuned_output": "f1", "changed": True},
                    {"index": 1, "prompt": "P2", "base_output": "b2", "finetuned_output": "b2", "changed": False},
                ]
                return {
                    "status": "ok",
                    "events": [
                        {
                            "stage": "adapter_comparison_completed",
                            "prompt": "P1",
                            "base_output": "b1",
                            "finetuned_output": "f1",
                            "batch_results": batch,
                        }
                    ],
                }
            if "steering_comparison.json" in code:
                batch = [
                    {
                        "index": 0,
                        "prompt": "Q1",
                        "base_output": "sb1",
                        "steered_output": "ss1",
                        "trait_score_base": 1.0,
                        "trait_score_steered": 4.0,
                        "trait_score_delta": 3.0,
                        "changed": True,
                    },
                    {
                        "index": 1,
                        "prompt": "Q2",
                        "base_output": "sb2",
                        "steered_output": "ss2",
                        "trait_score_base": 2.0,
                        "trait_score_steered": 6.0,
                        "trait_score_delta": 4.0,
                        "changed": True,
                    },
                ]
                return {
                    "status": "ok",
                    "events": [
                        {
                            "stage": "comparison_completed",
                            "prompt": "Q1",
                            "base_output": "sb1",
                            "steered_output": "ss1",
                            "trait_score_base": 1.0,
                            "trait_score_steered": 4.0,
                            "batch_results": batch,
                        }
                    ],
                }
            if "model_exported" in code:
                mode_now = remote_export_cfg["mode"]
                if mode_now in {"large_export", "corrupt_chunk", "no_files_endpoint"}:
                    sz = 600 * 1024 * 1024
                    sha = large_gguf_sha
                elif mode_now == "oversized_export":
                    sz = 5 * 1024 * 1024 * 1024
                    sha = large_gguf_sha
                else:
                    sz = 1024
                    sha = small_gguf_sha
                return {
                    "status": "ok",
                    "events": [
                        {
                            "stage": "weights_baked",
                            "bake_mode": "bias_shift",
                            "layer_index": 16,
                        },
                        {
                            "stage": "model_exported",
                            "export_format": "gguf_q4_k_m",
                            "artifact_path": "dataforge_exports/qwen-vi-q4_k_m.gguf",
                            "modelfile_path": "dataforge_exports/qwen-vi.Modelfile",
                            "size_bytes": sz,
                            "sha256": sha,
                            "local_run_hint": "ollama create qwen-vi -f qwen-vi.Modelfile && ollama run qwen-vi",
                        },
                    ],
                }
            return {
                "status": "ok",
                "events": [
                    {"stage": "train_step", "step": 1, "epoch": 0.5, "loss": 1.42},
                    {
                        "stage": "training_completed",
                        "train_loss": 0.91,
                        "train_rows": 2,
                        "adapter_zip_path": "dataforge_outputs/o/o_adapter.zip",
                        "summary_path": "dataforge_outputs/o/training_summary.json",
                    },
                ],
            }

        return ColabApiClient(token, transport=transport, ws_executor=ws_exec)

    svc = StudioService(ws, colab_client_factory=factory)
    from dataforge_workbench.studio.models import SteeringVectorArtifact, StudioRunRecord

    ft_run = StudioRunRecord(
        run_id="ft-stage2",
        kind="finetune",
        status="completed",
        execution_mode="colab_api",
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        runtime_spec="gpu_t4",
        created_at="2026-11-30T00:00:00Z",
        updated_at="2026-11-30T00:01:00Z",
        config_summary={"train_loss": 0.85},
        artifacts={"adapter_zip_path": str(adapter_zip)},
    )
    svc._save_run(ft_run)
    svc._save_vector(
        SteeringVectorArtifact(
            vector_id="vec-s2",
            trait="concise_vi",
            base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
            target_layers=(16,),
            layer_fraction=0.6,
            pair_count=4,
            vector_dim=4,
            top_neurons=({"neuron_index": 0, "weight": 0.5, "polarity": "positive"},),
            vector_path=str(vector_json),
            source="colab_api_live",
        )
    )

    # 1. Dry-run notebook_fallback model export
    nb_exp = svc.model_export(
        run_id="ft-stage2",
        vector_id="vec-s2",
        export_format="gguf_q4_k_m",
        bake_mode="bias_shift",
        alpha=10.0,
        output_name="qwen-vi",
        execution_mode="notebook_fallback",
    )
    assert nb_exp["run"]["kind"] == "model_export"
    assert nb_exp["run"]["status"] == "ready_for_colab_notebook"
    assert Path(nb_exp["notebook_path"]).is_file()
    assert "ollama create qwen-vi" in nb_exp["local_run_hint"]

    # 2. Live Colab API model export (normal + >512 MiB chunked streaming + SHA-256 + >4 GiB guidance)
    from dataforge_workbench.studio.finetune import render_model_export_script

    export_script_src = render_model_export_script(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        export_format="gguf_q4_k_m",
        adapter_zip_name="lora_qwen.zip",
        output_name="qwen-vi",
    )
    assert "def _sha256_file" in export_script_src
    assert "sha256=_sha256_file(" in export_script_src

    svc.colab_configure(client_id="cid-live", default_spec="gpu_t4", execution_mode="colab_api")
    svc.token_store.save_token(access_token="ya29.stage2", refresh_token="1//ref-s2", client_id="cid-live")

    live_exp = svc.model_export(
        run_id="ft-stage2",
        vector_id="vec-s2",
        export_format="gguf_q4_k_m",
        bake_mode="bias_shift",
        alpha=10.0,
        output_name="qwen-vi",
    )
    assert live_exp["run"]["status"] == "completed"
    assert live_exp["run"]["config_summary"]["gpu_auto_shutdown"] is True
    assert live_exp["sha256_verified"] is True
    assert live_exp["artifact_sha256"] == small_gguf_sha
    assert live_exp["download_transfer_mode"] == "chunked_stream"
    assert Path(live_exp["exported_model_path"]).is_file()
    assert Path(live_exp["modelfile_path"]).is_file()

    # >512 MiB (600 MiB metadata) now succeeds via chunked Range streaming + SHA-256 match
    remote_export_cfg["mode"] = "large_export"
    big_exp = svc.model_export(
        run_id="ft-stage2",
        export_format="gguf_f16",
        output_name="qwen-big",
    )
    assert big_exp["run"]["status"] == "completed"
    assert big_exp["download_skipped_reason"] is None
    assert big_exp["sha256_verified"] is True
    assert big_exp["artifact_sha256"] == large_gguf_sha
    assert big_exp["download_transfer_mode"] == "chunked_stream"
    assert Path(big_exp["exported_model_path"]).read_bytes() == large_gguf
    assert any(ev.get("stage") == "download_progress" for ev in big_exp["run"]["events"])

    # Corrupted chunk in >512 MiB stream raises DF617 and cleans temporary files
    remote_export_cfg["mode"] = "corrupt_chunk"
    with pytest.raises(StudioError, match="SHA-256 mismatch") as corrupt_exc:
        svc.model_export(
            run_id="ft-stage2",
            export_format="gguf_f16",
            output_name="qwen-corrupt",
        )
    assert corrupt_exc.value.code == "DF617"
    corrupt_runs = [
        r for r in svc.runs_list()["runs"] if r["kind"] == "model_export" and r["status"] == "failed"
    ]
    assert corrupt_runs
    assert not any((svc.exports_dir / corrupt_runs[0]["run_id"]).glob("*.gguf"))
    assert not any((svc.exports_dir / corrupt_runs[0]["run_id"]).glob(".*.tmp"))

    # >4 GiB stream cap falls back cleanly with Google Drive / HF Hub guidance
    remote_export_cfg["mode"] = "oversized_export"
    huge_exp = svc.model_export(
        run_id="ft-stage2",
        export_format="gguf_f16",
        output_name="qwen-huge",
    )
    assert huge_exp["download_skipped_reason"] == "artifact_exceeds_stream_download_cap"
    assert huge_exp["exported_model_path"] is None
    assert huge_exp["remote_artifact_path"] == "dataforge_exports/qwen-vi-q4_k_m.gguf"
    assert huge_exp["large_artifact_guidance"]["recommended_channels"] == ["google_drive", "huggingface_hub"]
    assert "drive.mount" in huge_exp["large_artifact_guidance"]["google_drive_snippet"]

    # If /files/ streaming endpoint is unavailable for >512 MiB, skip rather than OOMing via /api/contents/
    remote_export_cfg["mode"] = "no_files_endpoint"
    remote_export_cfg["contents_gguf_hits"] = 0
    no_stream_exp = svc.model_export(
        run_id="ft-stage2",
        export_format="gguf_f16",
        output_name="qwen-nostream",
    )
    assert no_stream_exp["download_skipped_reason"] == "streaming_endpoint_unavailable_for_large_artifact"
    assert no_stream_exp["exported_model_path"] is None
    assert no_stream_exp["remote_artifact_path"] == "dataforge_exports/qwen-vi-q4_k_m.gguf"
    assert no_stream_exp["large_artifact_guidance"]["recommended_channels"] == ["google_drive", "huggingface_hub"]
    assert remote_export_cfg["contents_gguf_hits"] == 0

    # 3. Batch evaluation on both adapter_compare and steering_compare + >16 cap
    adp_batch = svc.adapter_compare(run_id="ft-stage2", prompt="P1", prompts=["P1", "P2"])
    assert len(adp_batch["comparison"]["batch_results"]) == 2
    assert adp_batch["comparison"]["batch_summary"]["changed_count"] == 1
    assert adp_batch["comparison"]["batch_summary"]["changed_vs_base_pct"] == 50.0

    steer_batch = svc.steering_compare(vector_id="vec-s2", prompt="Q1", prompts=["Q1", "Q2"], alpha=20.0)
    assert len(steer_batch["comparison"]["batch_results"]) == 2
    assert steer_batch["comparison"]["batch_summary"]["mean_trait_score_delta"] == 3.5

    with pytest.raises(StudioError, match="at most 16"):
        svc.steering_compare(vector_id="vec-s2", prompt="Q1", prompts=[f"P{i}" for i in range(17)])

    # 4. Async finetune telemetry capture via live on_event callback
    sft_file = tmp_path / "mini_sft.jsonl"
    sft_file.write_text('{"instruction":"A","output":"B"}\n', encoding="utf-8")
    imported = svc.import_sft_file(source_path=sft_file)
    launched = svc.finetune_launch(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        manifest_artifact_id=imported["manifest_artifact_id"],
        async_mode=True,
    )
    ft_async_id = launched["run"]["run_id"]
    for _ in range(40):
        rec = svc._load_run(ft_async_id)
        if rec.status in {"completed", "failed"}:
            break
        time.sleep(0.05)
    final_async = svc._load_run(ft_async_id)
    assert final_async.status == "completed"
    assert any(ev.get("stage") == "train_step" for ev in final_async.events)

    # 5. Desktop protocol + DesktopAdapter dispatch for studio.model.export & batch prompts
    import uuid

    req_export = parse_request(
        json.dumps(
            {
                "protocol": "dataforge.desktop.v1",
                "id": str(uuid.uuid4()),
                "type": "request",
                "method": "studio.model.export",
                "payload": {
                    "workspace": str(ws),
                    "run_id": "ft-stage2",
                    "vector_id": "vec-s2",
                    "export_format": "gguf_q4_k_m",
                    "bake_mode": "bias_shift",
                    "alpha": "10.0",
                    "output_name": "via-rpc",
                    "runtime_spec": "gpu_t4",
                    "execution_mode": "notebook_fallback",
                },
            }
        ).encode("utf-8")
    )
    adapter = DesktopAdapter(start_workers=False)
    try:
        rpc_out = adapter.dispatch(req_export)
        assert rpc_out["export_format"] == "gguf_q4_k_m"
        assert "via-rpc" in rpc_out["local_run_hint"]

        req_batch_steer = parse_request(
            json.dumps(
                {
                    "protocol": "dataforge.desktop.v1",
                    "id": str(uuid.uuid4()),
                    "type": "request",
                    "method": "studio.steering.compare",
                    "payload": {
                        "workspace": str(ws),
                        "vector_id": "vec-s2",
                        "prompt": "Q1",
                        "prompts": json.dumps(["Q1", "Q2"]),
                        "alpha": "20.0",
                        "bake_mode": "none",
                        "execution_mode": "notebook_fallback",
                    },
                }
            ).encode("utf-8")
        )
        steer_rpc = adapter.dispatch(req_batch_steer)
        assert len(steer_rpc["comparison"]["batch_results"]) == 2
    finally:
        adapter.close()


def test_studio_service_local_compute_and_streaming_surgery_dispatch(tmp_path: Path) -> None:
    import struct
    import uuid
    import zipfile

    from dataforge_workbench.desktop.errors import ProtocolFault
    from dataforge_workbench.studio.weights import _float_to_bf16_u16

    ws = tmp_path / "ws_local"
    init_workspace(ws)

    def fake_local_runner(
        *,
        script: str,
        work_dir: Path,
        uploads,
        python_executable: str = "",
        job_tag: str = "local_job",
        device_preference: str = "auto",
        download_dir: Path | None = None,
        on_stage=None,
        on_event=None,
    ) -> dict[str, object]:
        assert work_dir.name == job_tag
        assert device_preference == "mps"
        if on_stage is not None:
            on_stage("running_training")
        events: list[dict[str, object]] = []
        downloaded: dict[str, str] = {}
        if download_dir is not None:
            download_dir.mkdir(parents=True, exist_ok=True)
        if "steering_extracted" in script:
            ev = {
                "stage": "steering_extracted",
                "layer_index": 8,
                "vector_dim": 4,
                "vector": [1.0, 0.0, 0.0, 0.0],
                "top_neurons": [{"neuron_index": 0, "weight": 0.91, "polarity": "positive"}],
            }
            events.append(ev)
        elif "adapter_comparison_completed" in script:
            ev = {
                "stage": "adapter_comparison_completed",
                "base_output": "Local base",
                "finetuned_output": "Local finetuned",
                "batch_results": [],
            }
            events.append(ev)
        elif "comparison_completed" in script and "base_output" in script:
            ev = {
                "stage": "comparison_completed",
                "base_output": "Local unsteered",
                "steered_output": "Local steered",
                "trait_score_base": 0.1,
                "trait_score_steered": 1.4,
                "top_neurons": [{"neuron_index": 0, "weight": 0.91, "polarity": "positive"}],
                "batch_results": [],
            }
            events.append(ev)
        elif "model_exported" in script:
            assert download_dir is not None
            exp_file = download_dir / "local-hf.hf.zip"
            exp_file.write_bytes(b"HF_ZIP")
            downloaded["exported_model_path"] = str(exp_file)
            ev = {"stage": "model_exported", "artifact_path": str(exp_file)}
            events.append(ev)
        else:
            step_ev = {"stage": "train_step", "step": 1, "epoch": 1.0, "loss": 0.42}
            events.append(step_ev)
            if on_event is not None:
                on_event(step_ev)
            assert download_dir is not None
            adp_zip = download_dir / "ft_adapter.zip"
            with zipfile.ZipFile(adp_zip, "w") as zf:
                zf.writestr("adapter_config.json", '{"r": 8}')
            downloaded["adapter_zip_path"] = str(adp_zip)
            ev = {"stage": "training_completed", "train_loss": 0.42, "adapter_zip_path": str(adp_zip)}
            events.append(ev)
            if on_event is not None:
                on_event(ev)

        return {
            "stdout": "",
            "events": events,
            "downloaded_artifacts": downloaded,
            "resolved_runtime_spec": f"local_{device_preference}",
            "local_compute": True,
            "gpu_auto_shutdown": False,
        }

    svc = StudioService(ws, local_runner=fake_local_runner)
    cfg = svc.colab_configure(
        client_id="",
        default_spec="gpu_t4",
        execution_mode="local",
        local_python="/usr/bin/python3",
        local_device="mps",
    )
    assert cfg["execution_mode"] == "local"
    assert cfg["local_device"] == "mps"

    probe = svc.local_probe()
    assert probe["streaming_surgery_ready"] is True
    assert probe["execution_mode"] == "local"

    sft = tmp_path / "local_sft.jsonl"
    sft.write_text('{"instruction":"Hello","output":"Xin chao"}\n', encoding="utf-8")
    imported = svc.import_sft_file(source_path=sft)
    ft = svc.finetune_launch(
        base_model="Qwen/Qwen2.5-3B-Instruct",
        manifest_artifact_id=imported["manifest_artifact_id"],
        execution_mode="local",
        lisa_layers=2,
        async_mode=False,
    )
    assert ft["requires_oauth_for_live_api"] is False
    assert ft["run"]["status"] == "completed"
    assert ft["run"]["execution_mode"] == "local"
    assert ft["run"]["runtime_spec"] == "local_mps"
    ft_run_id = ft["run"]["run_id"]

    svc.pairs_add(
        trait="concise",
        prompt="Explain?",
        positive_response="Short.",
        negative_response="Very long answer.",
    )
    ext = svc.steering_extract(
        base_model="Qwen/Qwen2.5-3B-Instruct",
        trait="concise",
        execution_mode="local",
    )
    vec_id = ext["vector"]["vector_id"]
    assert ext["run"]["status"] == "completed"

    cmp_res = svc.steering_compare(vector_id=vec_id, prompt="Explain?", execution_mode="local")
    assert cmp_res["comparison"]["mode"] == "live_local"
    assert cmp_res["comparison"]["steered_output"] == "Local steered"

    adp_cmp = svc.adapter_compare(run_id=ft_run_id, prompt="Hello", execution_mode="local")
    assert adp_cmp["comparison"]["mode"] == "live_local"
    assert adp_cmp["comparison"]["finetuned_output"] == "Local finetuned"

    exp_res = svc.model_export(
        run_id=ft_run_id,
        vector_id=vec_id,
        export_format="hf_merged",
        bake_mode="orthogonalize",
        output_name="local-hf",
        execution_mode="local",
    )
    assert exp_res["run"]["status"] == "completed"

    # Build a mini checkpoint and invoke studio.local.probe + studio.weights.stream_bake via DesktopAdapter
    ckpt = tmp_path / "mini_hf"
    ckpt.mkdir()
    raw = b"".join(struct.pack("<H", _float_to_bf16_u16(v)) for v in [2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    hdr = json.dumps(
        {
            "model.layers.0.self_attn.o_proj.weight": {
                "dtype": "BF16",
                "shape": [4, 2],
                "data_offsets": [0, len(raw)],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    pad = (8 - (len(hdr) % 8)) % 8
    (ckpt / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr) + pad) + hdr + (b" " * pad) + raw)

    adapter = DesktopAdapter(start_workers=False)
    try:
        req_probe = parse_request(
            json.dumps(
                {
                    "protocol": "dataforge.desktop.v1",
                    "id": str(uuid.uuid4()),
                    "type": "request",
                    "method": "studio.local.probe",
                    "payload": {"workspace": str(ws), "python_executable": ""},
                }
            ).encode("utf-8")
        )
        probe_rpc = adapter.dispatch(req_probe)
        assert probe_rpc["streaming_surgery_ready"] is True

        req_bake = parse_request(
            json.dumps(
                {
                    "protocol": "dataforge.desktop.v1",
                    "id": str(uuid.uuid4()),
                    "type": "request",
                    "method": "studio.weights.stream_bake",
                    "payload": {
                        "workspace": str(ws),
                        "source_path": str(ckpt),
                        "mode": "orthogonalize",
                        "vector_id": vec_id,
                        "output_name": "rpc-ortho",
                        "layer_indices": "[0]",
                        "target_submodules": '["o_proj"]',
                    },
                }
            ).encode("utf-8")
        )
        bake_rpc = adapter.dispatch(req_bake)
        assert bake_rpc["run"]["kind"] == "weight_surgery"
        assert bake_rpc["surgery"]["modified_tensors"] == 1

        with pytest.raises(ProtocolFault) as exc_bad:
            parse_request(
                json.dumps(
                    {
                        "protocol": "dataforge.desktop.v1",
                        "id": str(uuid.uuid4()),
                        "type": "request",
                        "method": "studio.weights.stream_bake",
                        "payload": {
                            "workspace": str(ws),
                            "source_path": str(ckpt),
                            "mode": "orthogonalize",
                            "layer_indices": "[true]",
                        },
                    }
                ).encode("utf-8")
            )
        assert exc_bad.value.code == "DF618"
    finally:
        adapter.close()


@pytest.mark.usefixtures("local_worker_on_windows")
def test_colab_scratchpad_warm_reuse_idle_disconnect_and_notebook_export(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    from dataforge_workbench.studio.colab import ColabTokenStore
    from dataforge_workbench.studio.models import ColabConfig

    with pytest.raises(StudioError) as exc_bool:
        ColabConfig(idle_timeout_minutes=True)  # type: ignore[arg-type]
    assert exc_bool.value.code == "DF618"
    with pytest.raises(StudioError) as exc_hi:
        ColabConfig(idle_timeout_minutes=241)
    assert exc_hi.value.code == "DF618"

    ws = tmp_path / "ws"
    ws.mkdir()
    init_workspace(ws)
    ColabTokenStore(ws).save_token(
        access_token="ya29.warm-secret-token",
        refresh_token="1//refresh-warm",
    )

    calls: list[tuple[str, str]] = []

    def transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, dict[str, str], bytes]:
        calls.append((method, url))
        if "/runtimes?requestId=" in url and method == "POST":
            return (
                200,
                {},
                json.dumps(
                    {
                        "done": True,
                        "response": {
                            "name": "projects/p/locations/us/runtimes/rt-warm-1",
                            "connectionInfo": {
                                "url": "https://rt-warm-1.prod.colab.dev",
                                "token": "jup-secret-999",
                            },
                        },
                    }
                ).encode(),
            )
        if "/api/contents/" in url and method == "PUT":
            return 201, {}, json.dumps({"ok": True}).encode()
        if url.endswith("/api/sessions") and method == "POST":
            return 201, {}, json.dumps({"id": "s-1", "kernel": {"id": "k-1"}}).encode()
        if url.endswith("/api/kernels/k-1/execute") and method == "POST":
            payload = json.loads((body or b"{}").decode("utf-8"))
            stdout = (
                "cell-ok\nDATAFORGE_EVENT:"
                + json.dumps({"stage": "cell_ping", "lines": len(payload.get("code", ""))})
                + "\n"
            )
            return 200, {}, json.dumps({"status": "ok", "stdout": stdout}).encode()
        if "/runtimes/rt-warm-1" in url and method == "DELETE":
            return 200, {}, b"{}"
        raise AssertionError(f"Unexpected call: {method} {url}")

    svc = StudioService(ws, colab_client_factory=lambda token: ColabApiClient(token, transport=transport))
    cfg_st = svc.colab_configure(
        client_id="warm-client.apps.googleusercontent.com",
        default_spec="gpu_t4",
        execution_mode="colab_api",
        idle_timeout_minutes=45,
    )
    assert cfg_st["keep_alive"] is False
    assert cfg_st["idle_timeout_minutes"] == 45
    assert cfg_st["active_runtime"]["active"] is False
    assert len(cfg_st["oauth_checklist"]) == 3
    assert cfg_st["oauth_checklist"][0]["ok"] is True
    assert cfg_st["oauth_checklist"][1]["ok"] is True

    # First cell creates warm runtime
    r1 = svc.colab_exec_cell(code="print('hello 1')")
    assert r1["ok"] is True
    assert r1["reused_runtime"] is False
    assert r1["active_runtime"]["active"] is True
    assert r1["active_runtime"]["runtime_name"] == "rt-warm-1"
    assert "jup-secret-999" not in json.dumps(r1)
    assert sum(1 for m, u in calls if "/runtimes?requestId=" in u) == 1

    # Second cell reuses warm runtime without re-allocating
    r2 = svc.colab_exec_cell(code="print('hello 2')")
    assert r2["ok"] is True
    assert r2["reused_runtime"] is True
    assert len(r2["events"]) == 1
    assert sum(1 for m, u in calls if "/runtimes?requestId=" in u) == 1

    # Simulate idle expiry -> next call auto-disconnects stale runtime and allocates fresh
    raw_cached = svc._load_active_runtime()
    assert raw_cached is not None
    raw_cached["last_used_at"] = (datetime.now(UTC) - timedelta(minutes=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    svc._save_active_runtime(raw_cached)
    assert svc.colab_status()["active_runtime"]["expired"] is True

    r3 = svc.colab_exec_cell(code="print('hello 3')")
    assert r3["reused_runtime"] is False
    assert any(m == "DELETE" and "/runtimes/rt-warm-1" in u for m, u in calls)
    assert sum(1 for m, u in calls if "/runtimes?requestId=" in u) == 2

    # Explicit disconnect clears warm runtime
    disc = svc.colab_disconnect()
    assert disc["disconnected"] is True
    assert disc["runtime_name"] == "rt-warm-1"
    assert disc["colab_status"]["active_runtime"]["active"] is False

    # Local cell execution works cleanly in local mode without touching Colab
    local_res = svc.colab_exec_cell(code="print('local-hi')", execution_mode="local")
    assert local_res["ok"] is True
    assert "local-hi" in local_res["stdout"]
    assert local_res["active_runtime"]["active"] is False

    # Export .ipynb nbformat 4.5 with optional scratchpad cell
    nb = svc.export_colab_notebook(
        base_model="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        epochs="2",
        lora_r="16",
        learning_rate="0.0002",
        scratchpad_code="print('custom cell')",
    )
    assert nb["filename"].endswith("_colab.ipynb")
    assert nb["cell_count"] == 4
    parsed_nb = json.loads(nb["notebook_json"])
    assert parsed_nb["nbformat"] == 4
    assert parsed_nb["nbformat_minor"] == 5
    assert "custom cell" in "".join(parsed_nb["cells"][-1]["source"])


def test_colab_exec_cell_forwards_timeout_and_surfaces_stderr_and_errors(tmp_path: Path) -> None:
    ws = tmp_path / "ws_scratchpad_errors"
    ws.mkdir()
    init_workspace(ws)
    seen_timeouts: list[float] = []

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None):
        if "/runtimes?requestId=" in url and method == "POST":
            return (
                200,
                {},
                json.dumps(
                    {
                        "done": True,
                        "response": {
                            "name": "projects/p/locations/us/runtimes/rt-err-1",
                            "connectionInfo": {"url": "https://rt-err.example.invalid", "token": "tok"},
                        },
                    }
                ).encode(),
            )
        if "/api/contents/" in url and method == "PUT":
            return 201, {}, b"{}"
        if url.endswith("/api/sessions") and method == "POST":
            return 201, {}, json.dumps({"id": "sess-1", "kernel": {"id": "kern-1"}}).encode()
        if "/api/kernels/" in url and method == "POST":
            return (
                200,
                {},
                json.dumps(
                    {
                        "status": "error",
                        "stdout": "partial output\n",
                        "stderr": "traceback tail\n",
                        "error": "ValueError: boom",
                    }
                ).encode(),
            )
        return 200, {}, b"{}"

    svc = StudioService(ws)
    svc.token_store.save_token(access_token="ya29.ok", client_id="cid")
    svc.colab_configure(client_id="cid", default_spec="gpu_t4", execution_mode="colab_api")

    orig_client = ColabApiClient("ya29.ok", transport=transport)
    orig_exec = orig_client.execute_code_on_jupyter

    def spy_exec(connection_info, code, *, kernel_name="python3", job_tag="studio_job", timeout_s=1800.0, on_event=None):
        seen_timeouts.append(timeout_s)
        return orig_exec(connection_info, code, kernel_name=kernel_name, job_tag=job_tag, timeout_s=timeout_s, on_event=on_event)

    orig_client.execute_code_on_jupyter = spy_exec  # type: ignore[method-assign]
    svc._colab_client_factory = lambda _tok: orig_client  # type: ignore[method-assign]

    res = svc.colab_exec_cell(code="raise ValueError('boom')", timeout_s=45)
    assert seen_timeouts == [45.0]
    assert res["ok"] is False
    assert "partial output" in res["stdout"]
    assert "traceback tail" in res["stderr"]
    assert "ValueError: boom" in res["stderr"]


def test_export_colab_notebook_rejects_invalid_hyperparams(tmp_path: Path) -> None:
    ws = tmp_path / "ws_nb_bad"
    ws.mkdir()
    init_workspace(ws)
    svc = StudioService(ws)

    for kwargs in (
        {"epochs": "abc"},
        {"epochs": "0"},
        {"learning_rate": "-0.1"},
        {"lisa_layers": "-1"},
    ):
        with pytest.raises(StudioError) as exc_info:
            svc.export_colab_notebook(base_model="Qwen/Qwen2.5-0.5B-Instruct", **kwargs)
        assert exc_info.value.code == "DF618"


def test_model_export_rejects_local_gguf_on_non_cuda_profile_fast(tmp_path: Path) -> None:
    import zipfile

    from dataforge_workbench.studio.models import StudioRunRecord

    ws = tmp_path / "ws_local_gguf_reject"
    ws.mkdir()
    init_workspace(ws)
    svc = StudioService(ws)
    adapter_zip = tmp_path / "adp.zip"
    with zipfile.ZipFile(adapter_zip, "w") as zf:
        zf.writestr("adapter_config.json", '{"r": 8}')
    svc._save_run(
        StudioRunRecord(
            run_id="ft-local-reject",
            kind="finetune",
            status="completed",
            execution_mode="local",
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            runtime_spec="local_mps",
            created_at="2026-12-02T00:00:00Z",
            updated_at="2026-12-02T00:00:00Z",
            config_summary={},
            artifacts={"adapter_zip_path": str(adapter_zip)},
        )
    )
    svc.colab_configure(
        client_id="",
        default_spec="gpu_t4",
        execution_mode="local",
        local_device="mps",
    )
    with pytest.raises(StudioError) as exc_info:
        svc.model_export(
            run_id="ft-local-reject",
            export_format="gguf_q4_k_m",
            execution_mode="local",
        )
    assert exc_info.value.code == "DF618"
    assert "cuda" in exc_info.value.message.lower()


def test_colab_configure_preserves_existing_fields_when_omitted(tmp_path: Path) -> None:
    """Partial colab_configure calls keep prior client_id, spec, and mode unless explicitly passed."""
    ws = tmp_path / "ws_partial_cfg"
    ws.mkdir()
    init_workspace(ws)
    svc = StudioService(ws)

    first = svc.colab_configure(
        client_id="cid-preserve.apps.googleusercontent.com",
        default_spec="gpu_t4",
        execution_mode="colab_api",
    )
    assert first["client_id"] == "cid-preserve.apps.googleusercontent.com"

    partial = svc.colab_configure(default_spec="gpu_a100")
    assert partial["client_id"] == "cid-preserve.apps.googleusercontent.com"
    assert partial["default_spec"] == "gpu_a100"
    assert partial["execution_mode"] == "colab_api"

    cleared = svc.colab_configure(client_id="")
    assert cleared["client_id"] == ""
    assert cleared["default_spec"] == "gpu_a100"
    assert cleared["execution_mode"] == "colab_api"


def test_local_mlx_configure_finetune_compare_export_and_cancel(tmp_path: Path) -> None:
    import sys
    import threading
    import time
    import zipfile

    ws = tmp_path / "ws_local_mlx"
    ws.mkdir()
    init_workspace(ws)

    calls: list[dict[str, Any]] = []
    out_dir = tmp_path / "fake_mlx_out"
    out_dir.mkdir()

    def _fake_local_runner(**kwargs: Any) -> dict[str, Any]:
        calls.append(dict(kwargs))
        dl_dir = kwargs.get("download_dir")
        script_txt = str(kwargs.get("script") or "")
        if "model_exported" in script_txt:
            assert dl_dir is not None
            dl_dir.mkdir(parents=True, exist_ok=True)
            exp_dir = dl_dir / "qwen_mlx_4bit"
            exp_dir.mkdir(parents=True, exist_ok=True)
            (exp_dir / "model.safetensors").write_bytes(b"MLX")
            return {
                "stdout": "exported",
                "resolved_runtime_spec": "local_mlx",
                "local_compute": True,
                "events": [
                    {
                        "stage": "model_exported",
                        "export_format": "mlx_4bit",
                        "artifact_path": str(exp_dir),
                        "size_bytes": 3,
                        "is_directory": True,
                        "local_run_hint": 'mlx_lm.generate --model ./qwen-mlx --prompt "Hello"',
                    }
                ],
                "downloaded_artifacts": {"exported_model_path": str(exp_dir)},
            }
        if "adapter_comparison_completed" in script_txt:
            return {
                "stdout": "compared",
                "resolved_runtime_spec": "local_mlx",
                "local_compute": True,
                "events": [
                    {
                        "stage": "adapter_comparison_completed",
                        "prompt": "Hi",
                        "base_output": "base",
                        "finetuned_output": "ft-mlx",
                        "prompt_count": 1,
                        "changed_count": 1,
                        "batch_results": [{"index": 0, "prompt": "Hi", "base_output": "base", "finetuned_output": "ft-mlx", "changed": True}],
                    }
                ],
                "downloaded_artifacts": {},
            }
        assert dl_dir is not None
        dl_dir.mkdir(parents=True, exist_ok=True)
        adp_zip = dl_dir / "ft_adapter.zip"
        with zipfile.ZipFile(adp_zip, "w") as zf:
            zf.writestr("adapter_config.json", '{"r": 8}')
        return {
            "stdout": "trained",
            "resolved_runtime_spec": "local_mlx",
            "local_compute": True,
            "events": [
                {"stage": "train_step", "step": 1, "loss": 0.35},
                {"stage": "training_completed", "train_loss": 0.35},
            ],
            "downloaded_artifacts": {"adapter_zip_path": str(adp_zip)},
        }

    svc = StudioService(ws, local_runner=_fake_local_runner)
    cfg = svc.colab_configure(execution_mode="local_mlx", local_python=sys.executable)
    assert cfg["execution_mode"] == "local_mlx"
    assert cfg["oauth_checklist"][2]["ok"] is True
    assert cfg["oauth_checklist"][2]["detail"] == "Apple Silicon MLX"

    ft = svc.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        records=[{"input": "Q?", "output": "A."}],
        epochs=1,
        lora_r=8,
        execution_mode="local_mlx",
    )
    assert ft["run"]["execution_mode"] == "local_mlx"
    assert ft["run"]["runtime_spec"] == "local_mlx"
    assert ft["run"]["config_summary"]["local_compute"] is True
    assert calls[0]["execution_mode"] == "local_mlx"
    assert calls[0]["device_preference"] == "mps"

    cmp_res = svc.adapter_compare(run_id=ft["run"]["run_id"], prompt="Hi", execution_mode="local_mlx")
    assert cmp_res["comparison"]["mode"] == "live_local"
    assert cmp_res["comparison"]["finetuned_output"] == "ft-mlx"

    exp_res = svc.model_export(
        run_id=ft["run"]["run_id"],
        export_format="mlx_4bit",
        output_name="qwen-mlx",
        execution_mode="local_mlx",
    )
    assert exp_res["export_format"] == "mlx_4bit"
    assert "qwen_mlx_4bit" in exp_res["local_run_hint"]

    with pytest.raises(StudioError, match="GGUF"):
        svc.model_export(
            run_id=ft["run"]["run_id"],
            export_format="gguf_q4_k_m",
            execution_mode="local_mlx",
        )

    # Verify async cancel dispatches cleanly through LocalMlxComputeBackend.cancel
    started = threading.Event()
    cancelled_inside = threading.Event()

    def _cancellable_runner(**kwargs: Any) -> dict[str, Any]:
        started.set()
        cancel_ev = kwargs["cancel_event"]
        assert cancel_ev.wait(timeout=3.0)
        cancelled_inside.set()
        from dataforge_workbench.studio.local import StudioRunCancelled

        raise StudioRunCancelled("Cancelled by test")

    svc_cancel = StudioService(ws, local_runner=_cancellable_runner)
    launched = svc_cancel.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        records=[{"input": "Q?", "output": "A."}],
        epochs=1,
        lora_r=8,
        execution_mode="local_mlx",
        async_mode=True,
    )
    assert started.wait(timeout=3.0)
    cancel_res = svc_cancel.cancel_run(run_id=launched["run"]["run_id"])
    assert cancel_res["run"]["status"] == "cancelled"
    assert cancelled_inside.wait(timeout=3.0)
    time.sleep(0.05)









@pytest.mark.parametrize("vector_id", ["../outside", "nested/vector", r"nested\vector", "/tmp/vector", ".", ".."])
def test_load_vector_rejects_non_filename_ids(tmp_path, vector_id):
    service = StudioService(tmp_path)
    with pytest.raises(StudioError) as error:
        service._load_vector(vector_id)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("target_location", ["inside", "outside"])
def test_load_vector_rejects_symlinks(tmp_path, target_location):
    service = StudioService(tmp_path)
    service.vectors_dir.mkdir(parents=True, exist_ok=True)
    target = (service.vectors_dir if target_location == "inside" else tmp_path) / "target.json"
    target.write_text("{}", encoding="utf-8")
    (service.vectors_dir / "linked.json").symlink_to(target)
    with pytest.raises(StudioError) as error:
        service._load_vector("linked")
    assert error.value.code == "DF618"


def test_load_vector_accepts_regular_saved_vector(tmp_path):
    from dataforge_workbench.studio.models import SteeringVectorArtifact

    service = StudioService(tmp_path)
    vector = SteeringVectorArtifact.from_dict({"vector_id": "safe-vector", "trait": "concise", "base_model": "test/model"})
    service._save_vector(vector)
    assert service._load_vector("safe-vector") == vector


def test_load_vector_rejects_symlinked_vector_directory(tmp_path):
    service = StudioService(tmp_path / "workspace")
    service.studio_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside-vectors"
    outside.mkdir()
    (outside / "v.json").write_text("{}", encoding="utf-8")
    service.vectors_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(StudioError) as error:
        service._load_vector("v")
    assert error.value.code == "DF618"


@pytest.mark.parametrize("async_mode", [False, True])
def test_finetune_persists_bounded_progress_and_preserves_completion(tmp_path, async_mode):
    from dataforge_workbench.studio.telemetry import MAX_LIVE_TELEMETRY_EVENTS

    result_event = {"stage": "training_completed", "train_loss": 0.25, "adapter_zip_path": "adapter.zip"}
    history = [result_event] + [{"stage": "train_step", "step": i, "loss": 1.5} for i in range(1000)]

    def runner(**kwargs):
        callback = kwargs.get("on_event")
        if callback:
            for event in history[:120]:
                callback(event)
        return {"events": history, "local_compute": True}

    service = StudioService(tmp_path, local_runner=runner)
    result = service.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct", records=[{"input": "Q", "output": "A"}],
        execution_mode="local", async_mode=async_mode,
    )
    assert service.wait_for_background_jobs(timeout_s=5)
    run = service._load_run(result["run"]["run_id"])
    assert run.status == "completed"
    assert len(run.events) == MAX_LIVE_TELEMETRY_EVENTS + 1
    assert run.events[0] == result_event
    assert run.events[-1]["step"] == 999
    assert run.config_summary["train_loss"] == 0.25


def test_cancel_run_bounds_legacy_progress_without_losing_result_events(tmp_path):
    from dataforge_workbench.studio.models import StudioRunRecord, utc_now_iso
    from dataforge_workbench.studio.telemetry import MAX_LIVE_TELEMETRY_EVENTS

    service = StudioService(tmp_path)
    result = {"stage": "model_exported", "artifact_path": "model.gguf"}
    now = utc_now_iso()
    service._save_run(StudioRunRecord(
        run_id="cancel-history", kind="finetune", status="running_training", execution_mode="local",
        base_model="test/model", runtime_spec="local", created_at=now, updated_at=now,
        config_summary={}, artifacts={}, events=tuple([result] + [{"stage": "train_step", "step": i} for i in range(1000)]),
    ))
    run = service.cancel_run(run_id="cancel-history")["run"]
    assert run["status"] == "cancelled"
    assert len(run["events"]) == MAX_LIVE_TELEMETRY_EVENTS + 1
    assert run["events"][0] == result
    assert run["events"][-1]["stage"] == "cancelled"


def test_runs_list_strips_step_history_to_fit_sidecar_frame_without_mutating_runs(tmp_path):
    from dataforge_workbench.studio.models import StudioRunRecord, utc_now_iso

    service = StudioService(tmp_path)
    now = utc_now_iso()
    result = {"stage": "training_completed", "train_loss": 0.25}
    history = tuple([result] + [{"stage": "train_step", "step": i, "metrics": "x" * 1000} for i in range(50)])
    for i in range(60):
        service._save_run(StudioRunRecord(
            run_id=f"run-{i}", kind="finetune", status="completed", execution_mode="local",
            base_model="test/model", runtime_spec="local", created_at=now, updated_at=now,
            config_summary={}, artifacts={}, events=history,
        ))
    response = service.runs_list()
    assert len(response["runs"]) == 60
    assert len(json.dumps(response).encode()) < 1024 * 1024
    assert all(run["events"] == [result] and run["event_count"] == 51 for run in response["runs"])
    assert service._load_run("run-0").events == history
