from __future__ import annotations

import ast
import io
import json
import struct
import sys
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Self

import pytest

from dataforge_workbench.security.secrets import SECRET_HF_TOKEN, InMemorySecretBackend
from dataforge_workbench.studio import (
    HuggingFaceHubClient,
    StudioError,
    StudioRunRecord,
    StudioService,
    generate_hf_model_card,
    mask_hf_token,
    validate_hf_repo_id,
)
from dataforge_workbench.studio.huggingface import _StripAuthRedirectHandler
from dataforge_workbench.studio.models import SteeringVectorArtifact, utc_now_iso

_PINNED_SHA = "0123456789abcdef0123456789abcdef01234567"
_SECRET_TOKEN = "hf_testSuperSecretToken9876543210"


def _minimal_safetensors_bytes() -> bytes:
    header = json.dumps(
        {
            "weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        }
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + (b"\x00" * 8)


def _minimal_gguf_bytes() -> bytes:
    # GGUF v3 header with 0 tensors and 0 kv pairs
    return b"GGUF" + struct.pack("<IQQ", 3, 0, 0)


class _FakeHttpResponse:
    def __init__(self, body: bytes | str, status: int = 200) -> None:
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self._stream = io.BytesIO(raw)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._stream.read(n)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


class _MockHfOpener:
    def __init__(self, routes: Callable[[urllib.request.Request, bytes | None], _FakeHttpResponse]) -> None:
        self.requests: list[tuple[str, str, dict[str, str], bytes | None]] = []
        self._routes = routes

    def __call__(self, req: urllib.request.Request) -> _FakeHttpResponse:
        raw_data: bytes | None = None
        if req.data is not None:
            if hasattr(req.data, "read"):
                raw_data = req.data.read()
            elif isinstance(req.data, (bytes, bytearray)):
                raw_data = bytes(req.data)
        headers = {k.lower(): v for k, v in req.header_items()}
        self.requests.append((req.get_method(), req.full_url, headers, raw_data))
        return self._routes(req, raw_data)


def _new_service(tmp_path: Path, opener: _MockHfOpener | None = None) -> StudioService:
    backend = InMemorySecretBackend()
    svc = StudioService(
        tmp_path,
        hf_client_factory=lambda tok: HuggingFaceHubClient(tok, opener=opener),
    )
    svc.secret_vault.backend = backend
    return svc


def test_huggingface_module_is_pure_python_stdlib() -> None:
    src_path = Path(__file__).resolve().parents[2] / "src" / "dataforge_workbench" / "studio" / "huggingface.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])

    allowed = sys.stdlib_module_names | {"dataforge_workbench", "__future__"}
    assert roots <= allowed, f"Non-stdlib imports found: {sorted(roots - allowed)}"


def test_hf_auth_vault_lifecycle_and_zero_plaintext(tmp_path: Path) -> None:
    def routes(req: urllib.request.Request, _body: bytes | None) -> _FakeHttpResponse:
        if req.full_url.endswith("/api/whoami-v2"):
            return _FakeHttpResponse(
                json.dumps(
                    {
                        "name": "alice_hf",
                        "fullname": "Alice Researcher",
                        "auth": {"type": "access_token"},
                        "orgs": [{"name": "dataforge-org"}],
                    }
                )
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    opener = _MockHfOpener(routes)
    svc = _new_service(tmp_path, opener)

    st_initial = svc.hf_status()
    assert st_initial["authenticated"] is False
    assert st_initial["token_masked"] == ""

    st_set = svc.hf_auth(action="set", token=_SECRET_TOKEN)
    assert st_set["authenticated"] is True
    assert st_set["token_masked"] == mask_hf_token(_SECRET_TOKEN)
    assert _SECRET_TOKEN not in json.dumps(st_set)
    assert not (tmp_path / ".secrets").exists()
    assert not (tmp_path / "studio" / "hf" / "token").exists()

    st_verify = svc.hf_auth(action="verify")
    assert st_verify["verified"] is True
    assert st_verify["username"] == "alice_hf"
    assert _SECRET_TOKEN not in json.dumps(st_verify)
    assert opener.requests[-1][2].get("authorization") == f"Bearer {_SECRET_TOKEN}"

    st_clear = svc.hf_auth(action="clear")
    assert st_clear["authenticated"] is False
    assert svc.secret_vault.get_secret(SECRET_HF_TOKEN) is None


def test_hf_search_models_and_datasets(tmp_path: Path) -> None:
    def routes(req: urllib.request.Request, _body: bytes | None) -> _FakeHttpResponse:
        if "/api/models?" in req.full_url:
            assert "filter=safetensors" in req.full_url
            return _FakeHttpResponse(
                json.dumps(
                    [
                        {
                            "id": "Qwen/Qwen2.5-0.5B-Instruct",
                            "sha": _PINNED_SHA,
                            "downloads": 12000,
                            "likes": 340,
                            "tags": ["safetensors", "license:apache-2.0"],
                            "pipeline_tag": "text-generation",
                            "siblings": [
                                {"rfilename": "model.safetensors", "size": 980_000_000},
                                {"rfilename": "config.json", "size": 650},
                            ],
                        },
                        {
                            "id": "legacy/pickle-only",
                            "sha": _PINNED_SHA,
                            "downloads": 50,
                            "likes": 1,
                            "tags": [],
                            "siblings": [{"rfilename": "pytorch_model.bin", "size": 500_000}],
                        },
                    ]
                )
            )
        if "/api/datasets?" in req.full_url:
            assert "filter=safetensors" not in req.full_url
            return _FakeHttpResponse(
                json.dumps(
                    [
                        {
                            "id": "demo/sft-vi",
                            "sha": _PINNED_SHA,
                            "downloads": 420,
                            "likes": 18,
                            "tags": ["license:mit"],
                        }
                    ]
                )
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    svc = _new_service(tmp_path, _MockHfOpener(routes))
    models = svc.hf_search(query="Qwen2.5", kind="model", limit=5, safetensors_only=True)
    assert models["count"] == 2
    assert models["results"][0]["has_safetensors"] is True
    assert models["results"][0]["sha"] == _PINNED_SHA
    assert models["results"][0]["total_safetensors_bytes"] == 980_000_000
    assert models["results"][1]["has_safetensors"] is False
    assert models["results"][1]["unsafe_weight_files"] == ["pytorch_model.bin"]

    datasets = svc.hf_search(query="sft-vi", kind="dataset", limit=5)
    assert datasets["count"] == 1
    assert datasets["results"][0]["license"] == "mit"


@pytest.mark.parametrize("bad_rev", ["", "main", "v1.0", "deadbeef", "G" * 40, "0123" * 9])
def test_hf_pull_rejects_non_pinned_commit_sha(tmp_path: Path, bad_rev: str) -> None:
    svc = _new_service(tmp_path)
    with pytest.raises(StudioError) as exc:
        svc.hf_pull(repo_id="Qwen/Qwen2.5-0.5B-Instruct", revision=bad_rev, kind="model")
    assert exc.value.code == "DF618"


def test_hf_pull_blocks_pickle_only_and_cleans_poisoned_staging(tmp_path: Path) -> None:
    st_bytes = _minimal_safetensors_bytes()

    def routes_pickle_only(req: urllib.request.Request, _body: bytes | None) -> _FakeHttpResponse:
        if "/tree/" in req.full_url:
            return _FakeHttpResponse(
                json.dumps(
                    [
                        {"type": "file", "path": "pytorch_model.bin", "size": 100},
                        {"type": "file", "path": "custom_modeling.py", "size": 50},
                        {"type": "file", "path": "config.json", "size": 20},
                    ]
                )
            )
        raise AssertionError(req.full_url)

    svc_pickle = _new_service(tmp_path, _MockHfOpener(routes_pickle_only))
    with pytest.raises(StudioError) as exc:
        svc_pickle.hf_pull(repo_id="legacy/bin-model", revision=_PINNED_SHA, kind="model")
    assert exc.value.code == "DF618"
    assert "no .safetensors weights" in exc.value.message

    # Poisoned chat_template.jinja must fail assert_model_artifact_safe and delete staging dir!
    def routes_poisoned_ssti(req: urllib.request.Request, _body: bytes | None) -> _FakeHttpResponse:
        if "/tree/" in req.full_url:
            return _FakeHttpResponse(
                json.dumps(
                    [
                        {"type": "file", "path": "model.safetensors", "size": len(st_bytes)},
                        {"type": "file", "path": "chat_template.jinja", "size": 64},
                        {"type": "file", "path": "modeling_evil.py", "size": 64},
                    ]
                )
            )
        if req.full_url.endswith("/model.safetensors"):
            return _FakeHttpResponse(st_bytes)
        if req.full_url.endswith("/chat_template.jinja"):
            return _FakeHttpResponse("{{ ''.__class__.__mro__[1].__subclasses__() }}")
        raise AssertionError(f"Should not fetch {req.full_url}")

    svc_poison = _new_service(tmp_path / "poison", _MockHfOpener(routes_poisoned_ssti))
    with pytest.raises(StudioError) as exc2:
        svc_poison.hf_pull(repo_id="attacker/ssti-model", revision=_PINNED_SHA, kind="model")
    assert exc2.value.code == "DF618"
    assert not list((tmp_path / "poison" / "studio" / "hf" / ".staging").glob("*"))
    assert not (tmp_path / "poison" / "studio" / "hf" / "models").exists()


def test_hf_pull_valid_safetensors_and_dataset_and_lfs_mismatch(tmp_path: Path) -> None:
    st_bytes = _minimal_safetensors_bytes()
    cfg_bytes = b'{"model_type":"qwen2"}\n'

    def routes_ok(req: urllib.request.Request, _body: bytes | None) -> _FakeHttpResponse:
        if "/api/models/" in req.full_url and "/tree/" in req.full_url:
            return _FakeHttpResponse(
                json.dumps(
                    [
                        {"type": "file", "path": "model.safetensors", "size": len(st_bytes)},
                        {"type": "file", "path": "config.json", "size": len(cfg_bytes)},
                        {"type": "file", "path": "trust_me.py", "size": 12},
                    ]
                )
            )
        if req.full_url.endswith("/model.safetensors"):
            return _FakeHttpResponse(st_bytes)
        if req.full_url.endswith("/config.json"):
            return _FakeHttpResponse(cfg_bytes)
        if "/api/datasets/" in req.full_url and "/tree/" in req.full_url:
            return _FakeHttpResponse(
                json.dumps(
                    [
                        {"type": "file", "path": "train.jsonl", "size": 16},
                        {"type": "file", "path": "loading_script.py", "size": 10},
                    ]
                )
            )
        if req.full_url.endswith("/train.jsonl"):
            return _FakeHttpResponse(b'{"text":"hi"}\n')
        raise AssertionError(f"Unexpected request: {req.full_url}")

    svc = _new_service(tmp_path, _MockHfOpener(routes_ok))
    pulled_model = svc.hf_pull(repo_id="Qwen/Qwen2.5-0.5B-Instruct", revision=_PINNED_SHA, kind="model")
    model_dir = Path(pulled_model["local_dir"])
    assert (model_dir / "model.safetensors").is_file()
    assert (model_dir / "config.json").is_file()
    assert not (model_dir / "trust_me.py").exists()
    assert pulled_model["skipped_files"] == [{"path": "trust_me.py", "reason": "remote_code_blocked"}]
    assert pulled_model["security_report"]["passed"] is True

    pulled_ds = svc.hf_pull(repo_id="demo/sft-vi", revision=_PINNED_SHA, kind="dataset")
    ds_dir = Path(pulled_ds["local_dir"])
    assert (ds_dir / "train.jsonl").is_file()
    assert not (ds_dir / "loading_script.py").exists()

    # LFS SHA-256 mismatch check
    def routes_bad_lfs(req: urllib.request.Request, _body: bytes | None) -> _FakeHttpResponse:
        if "/tree/" in req.full_url:
            return _FakeHttpResponse(
                json.dumps(
                    [
                        {
                            "type": "file",
                            "path": "model.safetensors",
                            "size": len(st_bytes),
                            "lfs": {"oid": "f" * 64, "size": len(st_bytes)},
                        }
                    ]
                )
            )
        if req.full_url.endswith("/model.safetensors"):
            return _FakeHttpResponse(st_bytes)
        raise AssertionError(req.full_url)

    svc_lfs = _new_service(tmp_path / "lfs_bad", _MockHfOpener(routes_bad_lfs))
    with pytest.raises(StudioError) as exc_lfs:
        svc_lfs.hf_pull(repo_id="org/bad-lfs", revision=_PINNED_SHA, kind="model")
    assert exc_lfs.value.code == "DF618"
    assert "LFS SHA-256 mismatch" in exc_lfs.value.message


def test_strip_auth_redirect_handler_drops_bearer_across_hosts() -> None:
    handler = _StripAuthRedirectHandler(
        allowed_auth_hosts=frozenset({"huggingface.co"}),
        enforce_https=True,
    )
    req = urllib.request.Request(
        "https://huggingface.co/Qwen/Model/resolve/main/model.safetensors",
        headers={"Authorization": f"Bearer {_SECRET_TOKEN}"},
    )
    redirected_cdn = handler.redirect_request(
        req,
        io.BytesIO(),
        302,
        "Found",
        {},
        "https://cdn-lfs.us-east-1.amazonaws.com/bucket/blob",
    )
    assert redirected_cdn is not None
    assert "Authorization" not in redirected_cdn.headers
    assert "Authorization" not in redirected_cdn.unredirected_hdrs

    with pytest.raises(StudioError) as exc:
        handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, "http://insecure.example.com/file")
    assert exc.value.code == "DF618"


@pytest.mark.parametrize("visibility", [False, None, "true", 1])
def test_private_push_rejects_public_or_unverified_repository_conflict(visibility) -> None:
    def routes(req, _body):
        if req.full_url.endswith("/api/repos/create"):
            raise urllib.error.HTTPError(req.full_url, 409, "Conflict", {}, io.BytesIO(b"already exists"))
        if req.full_url.endswith("/api/models/alice/existing"):
            return _FakeHttpResponse(json.dumps({"private": visibility}))
        pytest.fail("No file samples or content may be uploaded before visibility verification")

    opener = _MockHfOpener(routes)
    client = HuggingFaceHubClient(_SECRET_TOKEN, opener=opener)
    with pytest.raises(StudioError) as exc:
        client.push("alice/existing", [("private.txt", b"sensitive fixture")], private=True)
    assert exc.value.code == "DF618"
    assert [method for method, *_ in opener.requests] == ["POST", "GET"]


@pytest.mark.parametrize("requested_private,actual_private", [(True, True), (False, False), (False, True)])
def test_push_verifies_existing_repository_and_reports_actual_visibility(requested_private, actual_private):
    def routes(req, _body):
        if req.full_url.endswith("/api/repos/create"):
            raise urllib.error.HTTPError(req.full_url, 409, "Conflict", {}, io.BytesIO(b"already exists"))
        if req.full_url.endswith("/api/models/alice/existing"):
            return _FakeHttpResponse(json.dumps({"private": actual_private}))
        if "/preupload/" in req.full_url:
            return _FakeHttpResponse('{"files": []}')
        if "/commit/" in req.full_url:
            return _FakeHttpResponse('{"commitOid": "fixture"}')
        raise AssertionError(req.full_url)

    opener = _MockHfOpener(routes)
    client = HuggingFaceHubClient(_SECRET_TOKEN, opener=opener)
    result = client.push("alice/existing", [("file.txt", b"fixture")], private=requested_private)
    assert result["private"] is actual_private
    assert [method for method, *_ in opener.requests] == ["POST", "GET", "POST", "POST"]


def test_hf_push_all_four_artifact_kinds_and_redacted_model_card(tmp_path: Path) -> None:
    calls: list[tuple[str, str, dict[str, str], bytes | None]] = []

    def routes(req: urllib.request.Request, raw_body: bytes | None) -> _FakeHttpResponse:
        hdrs = {k.lower(): v for k, v in req.header_items()}
        calls.append((req.get_method(), req.full_url, hdrs, raw_body))
        if req.full_url.endswith("/api/repos/create"):
            return _FakeHttpResponse(json.dumps({"url": "https://huggingface.co/alice/out"}))
        if "/preupload/" in req.full_url:
            payload = json.loads((raw_body or b"{}").decode("utf-8"))
            files_resp = []
            for item in payload["files"]:
                mode = "lfs" if item["path"].endswith((".safetensors", ".gguf")) else "regular"
                files_resp.append({"path": item["path"], "uploadMode": mode})
            return _FakeHttpResponse(json.dumps({"files": files_resp}))
        if ".git/info/lfs/objects/batch" in req.full_url:
            payload = json.loads((raw_body or b"{}").decode("utf-8"))
            objs = []
            for obj in payload["objects"]:
                objs.append(
                    {
                        "oid": obj["oid"],
                        "size": obj["size"],
                        "actions": {
                            "upload": {
                                "href": f"https://s3-lfs.example.net/put/{obj['oid']}",
                                "header": {"x-amz-test": "1"},
                            }
                        },
                    }
                )
            return _FakeHttpResponse(json.dumps({"objects": objs}))
        if req.full_url.startswith("https://s3-lfs.example.net/put/"):
            # Auth header must be stripped when uploading to external S3/LFS host!
            assert "authorization" not in hdrs
            return _FakeHttpResponse(b"")
        if "/commit/" in req.full_url:
            return _FakeHttpResponse(
                json.dumps(
                    {
                        "commitOid": _PINNED_SHA,
                        "commitUrl": f"https://huggingface.co/alice/out/commit/{_PINNED_SHA}",
                    }
                )
            )
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    opener = _MockHfOpener(routes)
    svc = _new_service(tmp_path, opener)

    # Missing token must raise DF618
    with pytest.raises(StudioError) as no_tok_exc:
        svc.hf_push(repo_id="alice/test", artifact_kind="lora_adapter", source_path=str(tmp_path))
    assert no_tok_exc.value.code == "DF618"

    svc.hf_auth(action="set", token=_SECRET_TOKEN)

    # 1. lora_adapter from .zip
    adapter_zip = tmp_path / "adapter.zip"
    with zipfile.ZipFile(adapter_zip, "w") as zf:
        zf.writestr("adapter_model.safetensors", _minimal_safetensors_bytes())
        zf.writestr("adapter_config.json", json.dumps({"r": 16, "lora_alpha": 32}))
    ft_run = StudioRunRecord(
        run_id="ft-1",
        kind="finetune",
        status="completed",
        execution_mode="local",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        runtime_spec="local_mps",
        created_at=utc_now_iso(),
        updated_at=utc_now_iso(),
        config_summary={"epochs": 2, "lora_r": 16, "learning_rate": 0.0002, "train_loss": 0.41},
        artifacts={"adapter_zip_path": str(adapter_zip)},
    )
    svc._save_run(ft_run)
    res_lora = svc.hf_push(
        repo_id="alice/qwen-lora",
        artifact_kind="lora_adapter",
        run_id="ft-1",
        private=True,
        license_id="apache-2.0",
    )
    assert "adapter_model.safetensors" in res_lora["lfs_files"]
    assert "README.md" in res_lora["uploaded_files"]
    assert "library_name: \"peft\"" in res_lora["model_card_preview"]
    assert _SECRET_TOKEN not in res_lora["model_card_preview"]

    # 2. steering_vector JSON
    vec_path = tmp_path / "studio" / "vectors" / "vec-1.json"
    vec_path.parent.mkdir(parents=True, exist_ok=True)
    vec_path.write_text(json.dumps({"vector": [0.1, -0.2, 0.3]}), encoding="utf-8")
    svc._save_vector(
        SteeringVectorArtifact(
            vector_id="vec-1",
            trait="concise",
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            target_layers=[12],
            layer_fraction=0.6,
            pair_count=8,
            vector_dim=3,
            top_neurons=(),
            vector_path=str(vec_path),
            notebook_path=None,
            source="local",
            created_at=utc_now_iso(),
        )
    )
    res_vec = svc.hf_push(
        repo_id="alice/qwen-concise-vec",
        artifact_kind="steering_vector",
        vector_id="vec-1",
    )
    assert "vec-1.json" in res_vec["uploaded_files"]

    # 3. gguf
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(_minimal_gguf_bytes())
    exp_gguf = StudioRunRecord(
        run_id="exp-gguf",
        kind="model_export",
        status="completed",
        execution_mode="local",
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        runtime_spec="local_mps",
        created_at=utc_now_iso(),
        updated_at=utc_now_iso(),
        config_summary={"export_format": "gguf_q4_k_m"},
        artifacts={"exported_model_path": str(gguf_file)},
    )
    svc._save_run(exp_gguf)
    res_gguf = svc.hf_push(repo_id="alice/qwen-gguf", artifact_kind="gguf", run_id="exp-gguf")
    assert "model.gguf" in res_gguf["lfs_files"]
    assert "library_name: \"gguf\"" in res_gguf["model_card_preview"]

    # 4. hf_merged directory
    merged_dir = tmp_path / "merged_hf"
    merged_dir.mkdir()
    (merged_dir / "model.safetensors").write_bytes(_minimal_safetensors_bytes())
    (merged_dir / "config.json").write_text('{"model_type":"qwen2"}\n', encoding="utf-8")
    res_merged = svc.hf_push(
        repo_id="alice/qwen-merged",
        artifact_kind="hf_merged",
        source_path=str(merged_dir),
    )
    assert "model.safetensors" in res_merged["lfs_files"]

    # Unsafe pickle file in push source must be blocked with DF618
    evil_dir = tmp_path / "evil_dir"
    evil_dir.mkdir()
    (evil_dir / "bad.pkl").write_bytes(b"\x80\x04\x95\x00")
    with pytest.raises(StudioError) as evil_exc:
        svc.hf_push(repo_id="alice/evil", artifact_kind="hf_merged", source_path=str(evil_dir))
    assert evil_exc.value.code == "DF618"

    # Model card secret redaction check
    card = generate_hf_model_card(
        repo_id="alice/safe",
        artifact_kind="lora_adapter",
        base_model="Qwen/Qwen2.5-0.5B",
        extra_notes=f"Accidental token {_SECRET_TOKEN} and ya29.oauth_leak_123456",
    )
    assert _SECRET_TOKEN not in card
    assert "ya29.oauth_leak_123456" not in card
    assert "[REDACTED_TOKEN]" in card
    assert validate_hf_repo_id("alice/safe") == "alice/safe"


@pytest.mark.parametrize("action", ["upload", "verify"])
@pytest.mark.parametrize(
    "href",
    ["http://storage.example/file", "file:///tmp/file", "https:///missing-host", "https://host:bad/file", "https://user:pass@host/file"],
)
def test_lfs_actions_validate_url_before_sending_bytes(action, href):
    import hashlib

    payload = _minimal_safetensors_bytes()
    oid = hashlib.sha256(payload).hexdigest()
    requests = []

    def opener(req):
        requests.append(req.full_url)
        if req.full_url.endswith("/api/repos/create"):
            return _FakeHttpResponse("{}")
        if "/preupload/" in req.full_url:
            return _FakeHttpResponse(json.dumps({"files": [{"path": "model.safetensors", "uploadMode": "lfs"}]}))
        if req.full_url.endswith("/objects/batch"):
            return _FakeHttpResponse(json.dumps({"objects": [{"oid": oid, "actions": {action: {"href": href}}}]}))
        raise AssertionError("unsafe action reached opener")

    client = HuggingFaceHubClient("hf_test_token", opener=opener)
    with pytest.raises(StudioError) as error:
        client.push("owner/model", [("model.safetensors", payload)])
    assert error.value.code == "DF618"
    assert len(requests) == 3


@pytest.mark.parametrize("url", ["http://example.com/file", "https:///file", "https://host:99999/file", "https://host\\evil/file"])
def test_every_hub_request_validates_https_authority(url):
    def opener(req):
        pytest.fail("invalid URL reached opener")

    with pytest.raises(StudioError) as error:
        HuggingFaceHubClient(opener=opener)._open_request(url)
    assert error.value.code == "DF618"
