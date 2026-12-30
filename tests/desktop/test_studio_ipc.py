"""E2E framed IPC protocol + DesktopAdapter tests for Data-Forge v2 Studio."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.__main__ import serve
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import (
    PROTOCOL_VERSION,
    encode_frame,
    parse_request,
    read_frame,
)
from dataforge_workbench.studio.colab import ColabTokenStore


def _request_frame(req_id: str, method: str, payload: dict[str, object]) -> bytes:
    return encode_frame(
        json.dumps({
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": req_id,
            "method": method,
            "payload": payload,
        }).encode("utf-8")
    )


def _send(adapter: DesktopAdapter, req_id: str, method: str, payload: dict[str, object]) -> dict:
    unframed = read_frame(io.BytesIO(_request_frame(req_id, method, payload)))
    assert unframed is not None
    req = parse_request(unframed)
    return adapter.dispatch(req)


@pytest.fixture
def training_rpc():
    adapter = DesktopAdapter(start_workers=False)

    def send(method: str, **payload):
        return _send(adapter, "00000000-0000-4000-8000-000000000200", method, payload)

    return send


def test_training_preflight_and_preset_roundtrip_without_workspace(training_rpc, monkeypatch) -> None:
    import dataforge_workbench.studio

    def unexpected_service(*_args, **_kwargs):
        pytest.fail("Read-only training RPCs must bypass StudioService")

    monkeypatch.setattr(dataforge_workbench.studio, "StudioService", unexpected_service)
    estimate = training_rpc(
        "studio.estimate_vram",
        base_model="example/vision-model",
        target_family="vlm",
        batch_size="2",
        max_seq_length="1024",
        lora_r="12",
        max_pixels="200704",
        available_vram_gb="32",
        known_model_params_b="3",
        pro_config={"quantization_mode": "4bit", "gradient_checkpointing": "standard"},
    )
    assert estimate["status"] == "fits"
    assert estimate["known_model_params_b"] == 3
    assert estimate["available_vram_gb"] == 32
    assert 0 < estimate["min_gb"] < estimate["max_gb"] < 32
    assert training_rpc("studio.estimate_vram", base_model="unknown/model")["status"] == "unknown"
    assert training_rpc(
        "studio.estimate_vram",
        base_model="openai/whisper-small",
        target_family="whisper",
        available_vram_gb="16",
        quantization_mode="none",
        gradient_checkpointing="off",
    )["status"] == "fits"

    exported = training_rpc(
        "studio.export_training_preset",
        pro_config='{"seed":42,"target_modules":["q_proj","v_proj"],"packing":false}',
        hyperparameters={"batch_size": 2},
        target_family="text_causal",
        name="Example",
        notes="Reproducible preset",
    )
    expected = {
        "schema_version": "dataforge.training_preset.v1",
        "name": "Example",
        "notes": "Reproducible preset",
        "target_family": "text_causal",
        "pro_config": {"seed": 42, "target_modules": ["q_proj", "v_proj"], "packing": False},
        "hyperparameters": {"batch_size": 2},
    }
    assert exported["preset"] == json.loads(exported["preset_json"]) == expected
    assert training_rpc("studio.import_training_preset", preset_json=exported["preset_json"]) == expected
    assert training_rpc("studio.import_training_preset", preset_json=exported["preset"]) == expected
    assert training_rpc("studio.export_training_preset")["preset"]["pro_config"] == {}
    assert training_rpc(
        "studio.export_training_preset", hyperparameters='{"epochs":2}', pro_config={"seed": 7}
    )["preset"]["hyperparameters"] == {"epochs": 2}


@pytest.mark.parametrize(("field", "value"), [
    ("batch_size", "false"),
    ("max_seq_length", "1.5"),
    ("lora_r", "0"),
    ("max_pixels", "NaN"),
    ("available_vram_gb", "1e999"),
    ("available_vram_gb", "1_000"),
    ("known_model_params_b", "true"),
    ("known_model_params_b", "-inf"),
])
def test_estimate_vram_rejects_invalid_input(training_rpc, field, value) -> None:
    with pytest.raises(ProtocolFault) as fault:
        training_rpc("studio.estimate_vram", base_model="openai/whisper-tiny", **{field: value})
    assert fault.value.code == "DF618"


@pytest.mark.parametrize("field", ["target_family", "quantization_mode", "gradient_checkpointing"])
def test_estimate_vram_rejects_invalid_enum_before_estimation(training_rpc, monkeypatch, field) -> None:
    from dataforge_workbench.studio import preflight

    def estimate(**_kwargs):
        pytest.fail("Invalid VRAM settings reached the estimator")

    monkeypatch.setattr(preflight, "estimate_training_vram", estimate)
    with pytest.raises(ProtocolFault) as fault:
        training_rpc("studio.estimate_vram", base_model="unknown/model", **{field: "banana"})
    assert fault.value.code == "DF618"


@pytest.mark.parametrize("config", [
    "{",
    "[]",
    "null",
    '{"seed":1,"seed":2}',
    '{"lora_dropout":1e999}',
    {"seed": True},
    {"seed": "true"},
    {"packing": "false"},
    {"unknown": 1},
])
def test_training_preview_rejects_invalid_pro_config(training_rpc, config) -> None:
    for method, args in (
        ("studio.estimate_vram", {"base_model": "openai/whisper-tiny"}),
        ("studio.export_training_preset", {}),
    ):
        with pytest.raises(ProtocolFault) as fault:
            training_rpc(method, **args, pro_config=config)
        assert fault.value.code == "DF618"


@pytest.mark.parametrize(("method", "payload"), [
    ("studio.export_training_preset", {"hyperparameters": "[1]"}),
    ("studio.export_training_preset", {"hyperparameters": {"unsupported": 42}}),
    ("studio.import_training_preset", {"preset_json": []}),
    ("studio.import_training_preset", {"preset_json": "{"}),
    ("studio.import_training_preset", {"preset_json": '{"schema_version":"unsupported","pro_config":{}}'}),
    ("studio.import_training_preset", {"preset_json": '{"schema_version":"dataforge.training_preset.v1","pro_config":{"seed":true}}'}),
])
def test_training_preset_rejects_invalid_metadata_and_json(training_rpc, method, payload) -> None:
    with pytest.raises(ProtocolFault) as fault:
        training_rpc(method, **payload)
    assert fault.value.code == "DF618"


@pytest.mark.parametrize("encode", [False, True], ids=["object", "json-string"])
@pytest.mark.parametrize(("field", "value"), [("epochs", True), ("learning_rate", False)])
def test_training_preset_rejects_boolean_numeric_hyperparameters(training_rpc, encode, field, value) -> None:
    hyperparameters = {field: value}
    preset = {
        "schema_version": "dataforge.training_preset.v1",
        "pro_config": {},
        "hyperparameters": hyperparameters,
    }
    with pytest.raises(ProtocolFault) as export_fault:
        training_rpc(
            "studio.export_training_preset",
            hyperparameters=json.dumps(hyperparameters) if encode else hyperparameters,
        )
    assert export_fault.value.code == "DF618"
    with pytest.raises(ProtocolFault) as import_fault:
        training_rpc("studio.import_training_preset", preset_json=json.dumps(preset) if encode else preset)
    assert import_fault.value.code == "DF618"


@pytest.mark.parametrize(("method", "launch", "required", "explicit_keyword"), [
    (
        "studio.finetune.launch", "finetune_launch",
        {
            "manifest_artifact_id": "manifest-1", "epochs": "1", "lora_r": "16",
            "learning_rate": "0.0002", "runtime_spec": "", "execution_mode": "", "vaccine_vector_id": "",
        },
        False,
    ),
    ("studio.notebook.export", "export_colab_notebook", {}, True),
    ("studio.vlm.finetune.launch", "vlm_finetune_launch", {"bundle_id": "bundle-1"}, False),
])
def test_legacy_launches_forward_only_valid_supplied_pro_config(
    training_rpc, tmp_path, monkeypatch, method, launch, required, explicit_keyword,
) -> None:
    from dataforge_workbench.studio import StudioService
    from dataforge_workbench.studio.training_config import ProTrainingConfig

    init_workspace(tmp_path)
    payload = {"workspace": str(tmp_path), "base_model": "example/model", **required}
    calls = []
    missing = object()

    def capture(_self, **kwargs):
        calls.append(kwargs)
        return {}

    def explicit(self, *, pro_config=missing, **kwargs):
        if pro_config is not missing:
            kwargs["pro_config"] = pro_config
        return capture(self, **kwargs)

    monkeypatch.setattr(StudioService, launch, explicit if explicit_keyword else capture)
    training_rpc(method, **payload)
    training_rpc(method, **payload, pro_config=None)
    training_rpc(method, **payload, pro_config='{"seed":7}')
    assert len(calls) == 3
    assert "pro_config" not in calls[0]
    assert calls[1] == calls[0]
    assert calls[2] == {**calls[0], "pro_config": ProTrainingConfig(seed=7)}
    for config in ("{", "null", {"seed": False}):
        with pytest.raises(ProtocolFault) as fault:
            training_rpc(method, **payload, pro_config=config)
        assert fault.value.code == "DF618"
    assert len(calls) == 3

    if method == "studio.finetune.launch":
        training_rpc(method, **payload, model_revision="a" * 40)
        assert calls[-1]["model_revision"] == "a" * 40
        with pytest.raises(ProtocolFault):
            training_rpc(method, **payload, model_revision="main")

    def old_launch(_self):
        pytest.fail("A launch with unsupported Pro Training settings reached the service")

    monkeypatch.setattr(StudioService, launch, old_launch)
    with pytest.raises(ProtocolFault) as fault:
        training_rpc(method, **payload, pro_config={})
    assert fault.value.code == "DF619"


def test_whisper_launch_dispatches_typed_arguments(training_rpc, tmp_path, monkeypatch) -> None:
    from dataforge_workbench.studio import StudioService
    from dataforge_workbench.studio.training_config import ProTrainingConfig

    init_workspace(tmp_path)
    calls = []

    def launch(_self, **kwargs):
        calls.append(kwargs)
        return {"run": {"run_id": "whisper-1", "status": "queued"}}

    monkeypatch.setattr(StudioService, "whisper_finetune_launch", launch, raising=False)
    required = {"workspace": str(tmp_path), "bundle_id": "audio-1", "base_model": "openai/whisper-small"}
    assert training_rpc(
        "studio.whisper.finetune.launch",
        **required,
        output_name="speech-adapter",
        epochs="2",
        lora_r="8",
        lora_alpha="16",
        learning_rate="0.0001",
        batch_size="3",
        language="vi",
        task="transcribe",
        max_duration_ms="15000",
        load_in_4bit="true",
        model_revision="a" * 40,
        execution_mode="colab_api",
        runtime_spec="gpu_t4",
        async_mode="false",
        pro_config={"seed": 42},
    ) == {"run": {"run_id": "whisper-1", "status": "queued"}}
    assert calls[0] == {
        "bundle_id": "audio-1", "base_model": "openai/whisper-small", "output_name": "speech-adapter",
        "epochs": 2, "lora_r": 8, "lora_alpha": 16, "learning_rate": 0.0001, "batch_size": 3,
        "language": "vi", "task": "transcribe", "max_duration_ms": 15000, "load_in_4bit": True,
        "model_revision": "a" * 40, "execution_mode": "colab_api", "runtime_spec": "gpu_t4",
        "async_mode": False, "pro_config": ProTrainingConfig(seed=42),
    }
    training_rpc("studio.whisper.finetune.launch", **required)
    assert calls[1]["async_mode"] is True
    assert calls[1]["max_duration_ms"] == 30_000
    assert "pro_config" not in calls[1]


@pytest.mark.parametrize(("field", "value"), [
    ("epochs", "true"), ("lora_r", "20.5"), ("lora_alpha", "8.0"), ("batch_size", "-1"),
    ("max_duration_ms", "0"), ("learning_rate", "inf"), ("learning_rate", "-1"),
    ("learning_rate", "1_0"),
    ("load_in_4bit", "yes"), ("async_mode", "yes"), ("task", "summarize"),
    ("output_name", "../adapter"), ("model_revision", "main"),
    ("pro_config", "{"), ("pro_config", "[]"), ("pro_config", {"seed": "false"}),
])
def test_whisper_launch_rejects_invalid_input_before_dispatch(
    training_rpc, tmp_path, monkeypatch, field, value,
) -> None:
    import dataforge_workbench.studio

    init_workspace(tmp_path)

    def construct(_workspace):
        pytest.fail("Invalid Whisper settings constructed StudioService")

    monkeypatch.setattr(dataforge_workbench.studio, "StudioService", construct)
    with pytest.raises(ProtocolFault) as fault:
        training_rpc(
            "studio.whisper.finetune.launch", workspace=str(tmp_path),
            bundle_id="audio-1", base_model="openai/whisper-small", **{field: value},
        )
    assert fault.value.code == "DF618"


def test_whisper_launch_rejects_cleanly_on_older_service(training_rpc, tmp_path, monkeypatch) -> None:
    import dataforge_workbench.studio

    init_workspace(tmp_path)

    class LegacyService:
        def __init__(self, _workspace):
            pass

    monkeypatch.setattr(dataforge_workbench.studio, "StudioService", LegacyService)
    for kwargs, code in (({"pro_config": "[]"}, "DF618"), ({}, "DF619")):
        with pytest.raises(ProtocolFault) as fault:
            training_rpc(
                "studio.whisper.finetune.launch", workspace=str(tmp_path),
                bundle_id="audio-1", base_model="openai/whisper-small", **kwargs,
            )
        assert fault.value.code == code


def test_whisper_unsupported_pro_config_returns_df619_and_keeps_serving(tmp_path, monkeypatch) -> None:
    import dataforge_workbench.studio

    class LegacyService:
        def __init__(self, _workspace):
            pass

        def whisper_finetune_launch(
            self, *, bundle_id, base_model, output_name, epochs, lora_r, lora_alpha,
            learning_rate, batch_size, language, task, max_duration_ms, load_in_4bit,
            model_revision, execution_mode, runtime_spec, async_mode,
        ):
            return {"bundle_id": bundle_id}

    init_workspace(tmp_path)
    monkeypatch.setattr(dataforge_workbench.studio, "StudioService", LegacyService)
    rejected_id = "00000000-0000-4000-8000-000000000201"
    accepted_id = "00000000-0000-4000-8000-000000000202"
    payload = {"workspace": str(tmp_path), "bundle_id": "audio-1", "base_model": "openai/whisper-small"}
    method = "studio.whisper.finetune.launch"
    incoming = io.BytesIO(
        encode_frame(json.dumps({"protocol": PROTOCOL_VERSION, "type": "hello"}).encode())
        + _request_frame(rejected_id, method, {**payload, "pro_config": {"seed": 7}})
        + _request_frame(accepted_id, method, payload)
    )
    output = io.BytesIO()

    assert serve(incoming, output) == 0
    output.seek(0)
    assert json.loads(read_frame(output))["type"] == "ready"
    rejected = json.loads(read_frame(output))
    assert rejected["id"] == rejected_id and rejected["ok"] is False
    assert [diagnostic["code"] for diagnostic in rejected["diagnostics"]] == ["DF619"]
    accepted = json.loads(read_frame(output))
    assert accepted["id"] == accepted_id and accepted["ok"] is True
    assert accepted["result"] == {"bundle_id": "audio-1"}
    assert read_frame(output) is None


def test_studio_ipc_end_to_end_and_secret_redaction(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    init_workspace(ws)
    ColabTokenStore(ws).save_token(
        access_token="ya29.ipc-secret-do-not-leak",
        refresh_token="1//refresh-secret-do-not-leak",
    )

    adapter = DesktopAdapter(start_workers=False)
    try:
        uid = "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
        status = _send(
            adapter,
            uid,
            "studio.colab.configure",
            {
                "workspace": str(ws),
                "client_id": "client-ipc.apps.googleusercontent.com",
                "default_spec": "gpu_t4",
                "execution_mode": "notebook_fallback",
            },
        )
        assert status["connected"] is True
        assert "do-not-leak" not in json.dumps(status)

        specs = _send(adapter, uid, "studio.colab.specs", {"workspace": str(ws)})
        assert specs["source"] == "cached_catalog"
        assert len(specs["specs"]) >= 4

        added = _send(
            adapter,
            uid,
            "studio.pairs.add",
            {
                "workspace": str(ws),
                "trait": "concise",
                "prompt": "What is LoRA?",
                "positive_response": "Low-rank adaptation freezes base weights.",
                "negative_response": "Let me tell a rambling story.",
            },
        )
        pair_id = added["pair"]["pair_id"]

        listed = _send(
            adapter,
            uid,
            "studio.pairs.list",
            {"workspace": str(ws), "trait": ""},
        )
        assert listed["total"] == 1

        extracted = _send(
            adapter,
            uid,
            "studio.steering.extract",
            {
                "workspace": str(ws),
                "base_model": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
                "trait": "concise",
                "layer_fraction": "0.6",
                "runtime_spec": "",
                "execution_mode": "notebook_fallback",
            },
        )
        vector_id = extracted["vector"]["vector_id"]

        compared = _send(
            adapter,
            uid,
            "studio.steering.compare",
            {
                "workspace": str(ws),
                "vector_id": vector_id,
                "prompt": "Explain LoRA concisely.",
                "alpha": "1.2",
                "bake_mode": "orthogonalize",
                "execution_mode": "notebook_fallback",
            },
        )
        assert compared["comparison"]["mode"] == "dry_run_preview"

        runs = _send(adapter, uid, "studio.runs.list", {"workspace": str(ws)})
        assert len(runs["runs"]) == 2

        overview = _send(adapter, uid, "studio.overview", {"workspace": str(ws)})
        assert overview["counts"]["pairs"] == 1
        assert "do-not-leak" not in json.dumps(overview)

        deleted = _send(
            adapter,
            uid,
            "studio.pairs.delete",
            {"workspace": str(ws), "pair_id": pair_id},
        )
        assert deleted["deleted"] is True
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "method,payload",
    [
        (
            "studio.colab.configure",
            {
                "workspace": "/tmp/ws",
                "client_id": "abc",
                "default_spec": "gpu_t4",
                "execution_mode": "invalid_mode",
            },
        ),
        (
            "studio.colab.configure",
            {
                "workspace": "/tmp/ws",
                "client_id": "abc",
                "default_spec": "gpu_t4",
                "execution_mode": "colab_api",
                "allow_gpu_fallback": "yes",
            },
        ),
        (
            "studio.adapter.compare",
            {
                "workspace": "/tmp/ws",
                "run_id": "",
                "prompt": "Hi",
                "runtime_spec": "",
                "execution_mode": "",
            },
        ),
        (
            "studio.steering.compare",
            {
                "workspace": "/tmp/ws",
                "vector_id": "vec-1",
                "prompt": "Hi",
                "alpha": "not-a-float",
                "bake_mode": "none",
                "execution_mode": "",
            },
        ),
        (
            "studio.finetune.launch",
            {
                "workspace": "/tmp/ws",
                "base_model": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
                "manifest_artifact_id": "m-1",
                "epochs": "99",
                "lora_r": "16",
                "learning_rate": "0.0002",
                "runtime_spec": "",
                "execution_mode": "",
                "vaccine_vector_id": "",
            },
        ),
        (
            "studio.colab.login",
            {
                "workspace": "/tmp/ws",
                "client_id": "",
                "client_id_file": "relative/oauth.json",
            },
        ),
    ],
)
def test_studio_ipc_rejects_invalid_payloads(method: str, payload: dict[str, str]) -> None:
    raw = json.dumps(
        {
            "protocol": "dataforge.desktop.v1",
            "type": "request",
            "id": "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d",
            "method": method,
            "payload": payload,
        }
    ).encode("utf-8")
    with pytest.raises(ProtocolFault) as exc:
        parse_request(raw)
    assert exc.value.code == "DF618"


def test_studio_ipc_import_pairs_and_colab_login(tmp_path: Path, monkeypatch) -> None:
    ws = tmp_path / "ws_sft"
    ws.mkdir()
    init_workspace(ws)

    jsonl_path = tmp_path / "jp_vi.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "おはようございます。"},
                            {"role": "assistant", "content": "Chào buổi sáng."},
                        ]
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "ありがとうございます！"},
                            {"role": "assistant", "content": "Cảm ơn bạn nhiều lắm!"},
                        ]
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    oauth_json = tmp_path / "oauth_client.json"
    oauth_json.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "cid-ipc.apps.googleusercontent.com",
                    "client_secret": "csec-ipc-secret-sentinel",
                }
            }
        ),
        encoding="utf-8",
    )

    def fake_login(*, workspace: Path, client_id: str, client_secret: str = "", **_kwargs):
        return ColabTokenStore(workspace).save_token(
            access_token="ya29.ipc-login-secret-sentinel",
            refresh_token="1//ref-login-secret-sentinel",
            expires_in_seconds=3600,
            client_id=client_id,
            client_secret=client_secret or None,
        )

    monkeypatch.setattr(
        "dataforge_workbench.studio.service.run_loopback_oauth_login",
        fake_login,
    )

    adapter = DesktopAdapter(start_workers=False)
    try:
        uid = "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
        imported = _send(
            adapter,
            uid,
            "studio.dataset.import_pairs",
            {
                "workspace": str(ws),
                "source": str(jsonl_path),
                "display_name": "JP-VI Test Set",
            },
        )
        assert imported["accepted_count"] == 2
        assert imported["display_name"] == "JP-VI Test Set"
        assert imported["manifest_artifact_id"]

        overview = _send(adapter, uid, "studio.overview", {"workspace": str(ws)})
        dataset_ids = [item["manifest_artifact_id"] for item in overview["datasets"]]
        assert imported["manifest_artifact_id"] in dataset_ids

        login = _send(
            adapter,
            uid,
            "studio.colab.login",
            {
                "workspace": str(ws),
                "client_id": "",
                "client_id_file": str(oauth_json),
            },
        )
        assert login["connected"] is True
        assert login["has_refresh_token"] is True
        serialized = json.dumps(login)
        assert "ya29.ipc-login-secret-sentinel" not in serialized
        assert "1//ref-login-secret-sentinel" not in serialized
        assert "csec-ipc-secret-sentinel" not in serialized

        cfg = _send(
            adapter,
            uid,
            "studio.colab.configure",
            {
                "workspace": str(ws),
                "client_id": "cid-ipc.apps.googleusercontent.com",
                "default_spec": "gpu_t4",
                "execution_mode": "colab_api",
                "allow_gpu_fallback": "true",
            },
        )
        assert cfg["allow_gpu_fallback"] is True

        # Create a finetune run with a local adapter zip and invoke studio.adapter.compare in notebook_fallback
        import zipfile

        ft_res = _send(
            adapter,
            uid,
            "studio.finetune.launch",
            {
                "workspace": str(ws),
                "base_model": "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
                "manifest_artifact_id": imported["manifest_artifact_id"],
                "epochs": "1",
                "lora_r": "16",
                "learning_rate": "0.0002",
                "runtime_spec": "gpu_t4",
                "execution_mode": "notebook_fallback",
                "vaccine_vector_id": "",
            },
        )
        run_id = ft_res["run"]["run_id"]
        zip_path = ws / "studio" / "adapters" / run_id / f"{run_id}_adapter.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("adapter_config.json", '{"r": 16}')
        run_file = ws / "studio" / "runs" / f"{run_id}.json"
        run_obj = json.loads(run_file.read_text(encoding="utf-8"))
        run_obj["status"] = "completed"
        run_obj["artifacts"]["adapter_zip_path"] = str(zip_path)
        run_file.write_text(json.dumps(run_obj), encoding="utf-8")

        cmp_res = _send(
            adapter,
            uid,
            "studio.adapter.compare",
            {
                "workspace": str(ws),
                "run_id": run_id,
                "prompt": "ありがとうございます",
                "runtime_spec": "",
                "execution_mode": "notebook_fallback",
            },
        )
        assert cmp_res["comparison"]["mode"] == "dry_run_preview"
        assert cmp_res["run"]["kind"] == "adapter_eval"
    finally:
        adapter.close()


def test_studio_ipc_weights_and_vector_inspect_edit(tmp_path: Path) -> None:
    import struct
    import zipfile

    ws = tmp_path / "ws_wv"
    ws.mkdir()
    init_workspace(ws)

    # Build a synthetic NLLB-style safetensors zip run
    tensor_a = struct.pack("<4f", 1.0, -1.0, 2.0, -2.0)
    tensor_b = struct.pack("<4f", 2.0, 0.0, 0.0, 2.0)
    header = {
        "__metadata__": {"format": "pt"},
        "base_model.model.model.encoder.layers.0.self_attn.q_proj.lora_B.weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, len(tensor_a)],
        },
        "base_model.model.model.decoder.layers.0.encoder_attn.v_proj.lora_B.weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [len(tensor_a), len(tensor_a) + len(tensor_b)],
        },
    }
    h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    h_bytes += b" " * ((8 - (len(h_bytes) % 8)) % 8)
    st_blob = struct.pack("<Q", len(h_bytes)) + h_bytes + tensor_a + tensor_b

    run_id = "ft-testwv1"
    zip_path = ws / "studio" / "adapters" / run_id / f"{run_id}_adapter.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("adapter_model.safetensors", st_blob)
        zf.writestr("adapter_config.json", json.dumps({"r": 2, "base_model_name_or_path": "facebook/nllb-200-distilled-600M"}))

    runs_dir = ws / "studio" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{run_id}.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "kind": "finetune",
                "status": "completed",
                "execution_mode": "colab_api",
                "base_model": "facebook/nllb-200-distilled-600M",
                "runtime_spec": "gpu_t4",
                "created_at": "2026-11-29T00:00:00Z",
                "updated_at": "2026-11-29T00:00:00Z",
                "config_summary": {"output_name": "nllb_init"},
                "artifacts": {"adapter_zip_path": str(zip_path)},
                "events": [],
            }
        ),
        encoding="utf-8",
    )

    vec_id = "vec-testwv1"
    vec_weights = ws / "studio" / "vectors" / "weights" / f"{vec_id}.json"
    vec_weights.parent.mkdir(parents=True, exist_ok=True)
    vec_weights.write_text(
        json.dumps({"vector_id": vec_id, "trait": "formal", "vector": [0.9, -0.4, 0.2, -0.1]}),
        encoding="utf-8",
    )
    (ws / "studio" / "vectors" / f"{vec_id}.json").write_text(
        json.dumps(
            {
                "vector_id": vec_id,
                "trait": "formal",
                "base_model": "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
                "target_layers": [14],
                "layer_fraction": 0.6,
                "pair_count": 4,
                "vector_dim": 4,
                "top_neurons": [{"neuron_index": 0, "weight": 0.9, "polarity": "positive"}],
                "vector_path": str(vec_weights),
                "source": "colab_api_live",
                "created_at": "2026-11-29T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    adapter = DesktopAdapter(start_workers=False)
    try:
        uid = "a6e5b9b6-4df6-47c5-92ec-0ab1e18b795d"
        w_insp = _send(adapter, uid, "studio.weights.inspect", {"workspace": str(ws), "run_id": run_id})
        assert w_insp["architecture_summary"] == "Seq2Seq Encoder-Decoder"
        assert w_insp["total_tensors"] == 2

        w_edit = _send(
            adapter,
            uid,
            "studio.weights.edit",
            {
                "workspace": str(ws),
                "run_id": run_id,
                "output_name": "nllb-scaled",
                "global_scale": "1.0",
                "layer_scales": json.dumps({"D0": 1.5}),
                "zero_modules": "[]",
            },
        )
        assert w_edit["edit_summary"]["modified_tensors"] == 1
        assert w_edit["run"]["kind"] == "finetune"

        v_insp = _send(adapter, uid, "studio.vector.inspect", {"workspace": str(ws), "vector_id": vec_id})
        assert v_insp["vector_dim"] == 4
        assert v_insp["has_dense_vector"] is True

        v_edit = _send(
            adapter,
            uid,
            "studio.vector.edit",
            {
                "workspace": str(ws),
                "vector_id": vec_id,
                "new_trait_name": "formal-muted0",
                "scale": "1.0",
                "zero_neuron_indices": "[0]",
                "normalize": "true",
            },
        )
        assert v_edit["vector"]["trait"] == "formal-muted0"
        assert v_edit["inspection"]["vector_dim"] == 4

        with pytest.raises(ProtocolFault) as exc_bad_w:
            _send(
                adapter,
                uid,
                "studio.weights.edit",
                {
                    "workspace": str(ws),
                    "run_id": run_id,
                    "output_name": "bad",
                    "global_scale": "not_a_float",
                },
            )
        assert exc_bad_w.value.code == "DF618"

        with pytest.raises(ProtocolFault) as exc_nan_w:
            _send(
                adapter,
                uid,
                "studio.weights.edit",
                {
                    "workspace": str(ws),
                    "run_id": run_id,
                    "output_name": "nan_bad",
                    "global_scale": "nan",
                },
            )
        assert exc_nan_w.value.code == "DF618"

        with pytest.raises(ProtocolFault) as exc_bad_v:
            _send(
                adapter,
                uid,
                "studio.vector.edit",
                {
                    "workspace": str(ws),
                    "vector_id": vec_id,
                    "scale": "abc",
                    "normalize": "false",
                },
            )
        assert exc_bad_v.value.code == "DF618"

        with pytest.raises(ProtocolFault) as exc_bad_topk:
            _send(
                adapter,
                uid,
                "studio.vector.edit",
                {
                    "workspace": str(ws),
                    "vector_id": vec_id,
                    "scale": "1.0",
                    "keep_top_k": "not_int",
                    "normalize": "false",
                },
            )
        assert exc_bad_topk.value.code == "DF618"
    finally:
        adapter.close()


@pytest.mark.usefixtures("local_worker_on_windows")
def test_studio_runs_cancel_stops_active_subprocess_and_handles_terminal(tmp_path: Path) -> None:
    import sys
    import threading

    from dataforge_workbench.studio.models import StudioRunRecord, utc_now_iso
    from dataforge_workbench.studio.service import StudioService

    ws = tmp_path / "ws_cancel"
    ws.mkdir()
    init_workspace(ws)
    service = StudioService(ws)
    service.colab_configure(
        client_id="",
        default_spec="gpu_t4",
        execution_mode="local",
        local_python=sys.executable,
    )
    launched = service.finetune_launch(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        records=[{"instruction": "Hi", "output": "Hello"}],
        epochs=1,
        execution_mode="notebook_fallback",
    )
    completed_run_id = launched["run"]["run_id"]
    completed_rec = service._load_run(completed_run_id)
    service._save_run(
        StudioRunRecord(
            run_id=completed_rec.run_id,
            kind=completed_rec.kind,
            status="completed",
            execution_mode=completed_rec.execution_mode,
            base_model=completed_rec.base_model,
            runtime_spec=completed_rec.runtime_spec,
            created_at=completed_rec.created_at,
            updated_at=utc_now_iso(),
            config_summary=completed_rec.config_summary,
            artifacts=completed_rec.artifacts,
        )
    )

    orphan_run = StudioRunRecord(
        run_id="ft-orphan-1",
        kind="finetune",
        status="running_training",
        execution_mode="local",
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        runtime_spec="local_cpu",
        created_at=utc_now_iso(),
        updated_at=utc_now_iso(),
    )
    service._save_run(orphan_run)

    adapter = DesktopAdapter(start_workers=False)
    try:
        uid = "d7e8a9c0-1b2c-4d5e-8f90-123456789abc"
        term = _send(
            adapter,
            uid,
            "studio.runs.cancel",
            {"workspace": str(ws), "run_id": completed_run_id},
        )
        assert term["already_terminal"] is True
        assert term["run"]["status"] == "completed"

        orphaned = _send(
            adapter,
            uid,
            "studio.runs.cancel",
            {"workspace": str(ws), "run_id": "ft-orphan-1"},
        )
        assert orphaned["already_terminal"] is False
        assert orphaned["run"]["status"] == "cancelled"
        assert orphaned["run"]["events"][-1]["stage"] == "cancelled"

        # Active local subprocess cancellation via run_local_script + studio.runs.cancel
        from dataforge_workbench.studio.local import run_local_script
        from dataforge_workbench.studio.telemetry import format_dataforge_event

        started = threading.Event()
        started_event = format_dataforge_event("started")
        processes = []

        def _slow_local_runner(**kwargs):
            def on_process_start(process):
                kwargs["on_process_start"](process)
                processes.append(process)

            return run_local_script(
                script=f"import time\nprint({started_event!r}, flush=True)\ntime.sleep(30)\n",
                work_dir=kwargs["work_dir"],
                uploads=(),
                python_executable=sys.executable,
                job_tag=kwargs["job_tag"],
                cancel_event=kwargs.get("cancel_event"),
                on_process_start=on_process_start,
                on_event=lambda _: started.set(),
                timeout_s=30.0,
            )

        bg_service = StudioService(ws, local_runner=_slow_local_runner)
        bg_res = bg_service.finetune_launch(
            base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
            records=[{"instruction": "Ping", "output": "Pong"}],
            epochs=1,
            execution_mode="local",
            async_mode=True,
        )
        live_run_id = bg_res["run"]["run_id"]
        assert started.wait(timeout=10), bg_service._load_run(live_run_id).to_dict()
        assert processes[0].poll() is None
        cancelled = _send(
            adapter,
            uid,
            "studio.runs.cancel",
            {"workspace": str(ws), "run_id": live_run_id},
        )
        assert cancelled["already_terminal"] is False
        assert cancelled["run"]["status"] == "cancelled"
        assert bg_service.wait_for_background_jobs(timeout_s=10)
        assert processes[0].poll() is not None
        assert bg_service._load_run(live_run_id).status == "cancelled"
    finally:
        adapter.close()


@pytest.mark.usefixtures("local_worker_on_windows")
def test_studio_ipc_colab_scratchpad_disconnect_and_notebook_export(tmp_path: Path) -> None:
    ws = tmp_path / "ws_colab"
    ws.mkdir()
    init_workspace(ws)
    adapter = DesktopAdapter(start_workers=False)
    try:
        uid = "b7f5b9b6-4df6-47c5-92ec-0ab1e18b795e"
        cfg = _send(
            adapter,
            uid,
            "studio.colab.configure",
            {
                "workspace": str(ws),
                "client_id": "ipc-colab.apps.googleusercontent.com",
                "default_spec": "gpu_t4",
                "execution_mode": "local",
                "idle_timeout_minutes": "15",
            },
        )
        assert cfg["idle_timeout_minutes"] == 15
        assert len(cfg["oauth_checklist"]) == 3

        cell_res = _send(
            adapter,
            uid,
            "studio.colab.exec_cell",
            {
                "workspace": str(ws),
                "code": "print('ipc-cell-ok')",
                "execution_mode": "local",
                "timeout_s": "30",
            },
        )
        assert cell_res["ok"] is True
        assert "ipc-cell-ok" in cell_res["stdout"]

        disc_res = _send(
            adapter,
            uid,
            "studio.colab.disconnect",
            {"workspace": str(ws), "suppress_errors": "true"},
        )
        assert disc_res["disconnected"] is False

        nb_res = _send(
            adapter,
            uid,
            "studio.notebook.export",
            {
                "workspace": str(ws),
                "base_model": "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
                "epochs": "1",
                "lora_r": "16",
                "learning_rate": "0.0002",
                "scratchpad_code": "print('cell')",
            },
        )
        assert nb_res["filename"].endswith("_colab.ipynb")
        assert (ws / nb_res["relative_path"]).is_file()

        with pytest.raises(ProtocolFault) as exc_bad_timeout:
            _send(
                adapter,
                uid,
                "studio.colab.configure",
                {
                    "workspace": str(ws),
                    "client_id": "",
                    "default_spec": "gpu_t4",
                    "execution_mode": "local",
                    "idle_timeout_minutes": "241",
                },
            )
        assert exc_bad_timeout.value.code == "DF618"
    finally:
        adapter.close()


def test_studio_compare_allows_empty_prompt_when_prompts_provided_and_partial_colab_configure(
    tmp_path: Path,
) -> None:
    """Batch --prompts compare RPCs and partial colab_configure updates succeed over IPC."""
    import uuid

    from dataforge_workbench.desktop.protocol import PROTOCOL_VERSION, parse_request

    for method, key_id in (
        ("studio.steering.compare", "vector_id"),
        ("studio.adapter.compare", "run_id"),
    ):
        extra = (
            {"alpha": "1.0", "bake_mode": "none", "execution_mode": "notebook_fallback"}
            if method == "studio.steering.compare"
            else {"runtime_spec": "", "execution_mode": "notebook_fallback"}
        )
        ok_req = parse_request(
            json.dumps(
                {
                    "protocol": PROTOCOL_VERSION,
                    "type": "request",
                    "id": str(uuid.uuid4()),
                    "method": method,
                    "payload": {
                        "workspace": str(tmp_path),
                        key_id: "id-1",
                        "prompt": "",
                        "prompts": '["Prompt A", "Prompt B"]',
                        **extra,
                    },
                }
            ).encode()
        )
        assert ok_req.payload["prompts"] == '["Prompt A", "Prompt B"]'

        with pytest.raises(ProtocolFault) as exc_empty:
            parse_request(
                json.dumps(
                    {
                        "protocol": PROTOCOL_VERSION,
                        "type": "request",
                        "id": str(uuid.uuid4()),
                        "method": method,
                        "payload": {
                            "workspace": str(tmp_path),
                            key_id: "id-1",
                            "prompt": "",
                            **extra,
                        },
                    }
                ).encode()
            )
        assert exc_empty.value.code == "DF618"

    ws = tmp_path / "partial_cfg_ws"
    ws.mkdir()
    adapter = DesktopAdapter()
    uid = "00000000-0000-4000-8000-000000000099"
    try:
        _send(adapter, uid, "workspace.init", {"workspace": str(ws)})
        initial = _send(
            adapter,
            uid,
            "studio.colab.configure",
            {
                "workspace": str(ws),
                "client_id": "keep-oauth-client.apps.googleusercontent.com",
                "default_spec": "gpu_t4",
                "execution_mode": "colab_api",
            },
        )
        assert initial["client_id"] == "keep-oauth-client.apps.googleusercontent.com"

        updated = _send(
            adapter,
            uid,
            "studio.colab.configure",
            {"workspace": str(ws), "default_spec": "gpu_l4"},
        )
        assert updated["client_id"] == "keep-oauth-client.apps.googleusercontent.com"
        assert updated["default_spec"] == "gpu_l4"
        assert updated["execution_mode"] == "colab_api"

        cleared = _send(
            adapter,
            uid,
            "studio.colab.configure",
            {"workspace": str(ws), "client_id": ""},
        )
        assert cleared["client_id"] == ""
        assert cleared["default_spec"] == "gpu_l4"
        assert cleared["execution_mode"] == "colab_api"
    finally:
        adapter.close()


@pytest.mark.usefixtures("local_worker_on_windows")
def test_studio_ipc_local_mlx_configure_and_launch(tmp_path: Path) -> None:
    """Desktop IPC validates and executes execution_mode='local_mlx' end-to-end with 64 RPCs intact."""
    import sys
    import uuid

    from dataforge_workbench.desktop.protocol import PROTOCOL_VERSION, parse_request

    req = parse_request(
        json.dumps(
            {
                "protocol": PROTOCOL_VERSION,
                "type": "request",
                "id": str(uuid.uuid4()),
                "method": "studio.colab.configure",
                "payload": {
                    "workspace": str(tmp_path),
                    "client_id": "",
                    "default_spec": "gpu_t4",
                    "execution_mode": "local_mlx",
                },
            }
        ).encode()
    )
    assert req.payload["execution_mode"] == "local_mlx"

    ws = tmp_path / "mlx_ipc_ws"
    ws.mkdir()
    adapter = DesktopAdapter()
    uid = "00000000-0000-4000-8000-000000000098"
    try:
        _send(adapter, uid, "workspace.init", {"workspace": str(ws)})
        configured = _send(
            adapter,
            uid,
            "studio.colab.configure",
            {
                "workspace": str(ws),
                "client_id": "",
                "default_spec": "gpu_t4",
                "execution_mode": "local_mlx",
                "local_python": sys.executable,
            },
        )
        assert configured["execution_mode"] == "local_mlx"
        assert configured["oauth_checklist"][2]["ok"] is True
        exec_res = _send(
            adapter,
            uid,
            "studio.colab.exec_cell",
            {
                "workspace": str(ws),
                "code": "import os\nprint('ok-mlx-cell')",
                "execution_mode": "local_mlx",
                "runtime_spec": "local_mlx",
            },
        )
        assert exec_res["ok"] is True
        assert exec_res["runtime_spec"] == "local_mlx"
        assert "ok-mlx-cell" in exec_res["stdout"]
    finally:
        adapter.close()


def test_studio_ipc_huggingface_hub_roundtrip(tmp_path: Path, monkeypatch) -> None:
    import struct

    from dataforge_workbench.security.secrets import InMemorySecretBackend
    from dataforge_workbench.studio import HuggingFaceHubClient

    monkeypatch.setenv("DATAFORGE_MODEL_STORE_DIR", str(tmp_path / "global_models"))
    ws = tmp_path / "hf_ipc_ws"
    ws.mkdir()
    init_workspace(ws)
    sha40 = "0123456789abcdef0123456789abcdef01234567"
    st_header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    st_bytes = struct.pack("<Q", len(st_header)) + st_header + (b"\x00" * 8)

    shared_backend = InMemorySecretBackend()
    monkeypatch.setattr(
        "dataforge_workbench.security.secrets._select_backend",
        lambda _ws, _b=None: shared_backend,
    )

    class _FakeResp:
        def __init__(self, body: bytes | str) -> None:
            import io

            self._buf = io.BytesIO(body.encode("utf-8") if isinstance(body, str) else body)

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

    def fake_opener(req):
        url = req.full_url
        if url.endswith("/api/whoami-v2"):
            return _FakeResp(json.dumps({"name": "hf_ipc_user", "fullname": "HF IPC", "orgs": []}))
        if "/api/models?" in url:
            return _FakeResp(
                json.dumps(
                    [
                        {
                            "id": "Qwen/Qwen2.5-0.5B-Instruct",
                            "sha": sha40,
                            "downloads": 99,
                            "likes": 5,
                            "tags": ["safetensors"],
                            "siblings": [{"rfilename": "model.safetensors", "size": len(st_bytes)}],
                        }
                    ]
                )
            )
        if "/tree/" in url:
            return _FakeResp(
                json.dumps([{"type": "file", "path": "model.safetensors", "size": len(st_bytes)}])
            )
        if url.endswith("/model.safetensors"):
            return _FakeResp(st_bytes)
        if url.endswith("/api/repos/create"):
            return _FakeResp(json.dumps({"url": "https://huggingface.co/hf_ipc_user/vec"}))
        if "/preupload/" in url:
            return _FakeResp(json.dumps({"files": [{"path": "README.md", "uploadMode": "regular"}]}))
        if "/commit/" in url:
            return _FakeResp(json.dumps({"commitOid": sha40, "commitUrl": "https://huggingface.co/hf_ipc_user/vec/commit/1"}))
        raise AssertionError(f"Unexpected HF URL: {url}")

    monkeypatch.setattr(
        "dataforge_workbench.studio.service.HuggingFaceHubClient",
        lambda tok: HuggingFaceHubClient(tok, opener=fake_opener),
    )

    vec_file = ws / "studio" / "vectors" / "vec-hf.json"
    vec_file.parent.mkdir(parents=True, exist_ok=True)
    vec_file.write_text(json.dumps({"vector": [0.2, -0.4]}), encoding="utf-8")
    from dataforge_workbench.studio.models import SteeringVectorArtifact, utc_now_iso
    from dataforge_workbench.studio.service import StudioService

    StudioService(ws)._save_vector(
        SteeringVectorArtifact(
            vector_id="vec-hf",
            trait="concise",
            base_model="Qwen/Qwen2.5-0.5B-Instruct",
            target_layers=[8],
            layer_fraction=0.5,
            pair_count=4,
            vector_dim=2,
            top_neurons=(),
            vector_path=str(vec_file),
            notebook_path=None,
            source="local",
            created_at=utc_now_iso(),
        )
    )

    adapter = DesktopAdapter(start_workers=False)
    uid = "00000000-0000-4000-8000-000000000077"
    try:
        auth_set = _send(
            adapter,
            uid,
            "studio.hf.auth",
            {"workspace": str(ws), "action": "set", "token": "hf_ipcSecretToken123456"},
        )
        assert auth_set["authenticated"] is True
        assert "hf_ipcSecretToken123456" not in json.dumps(auth_set)

        st = _send(adapter, uid, "studio.hf.status", {"workspace": str(ws), "verify": "true"})
        assert st["verified"] is True
        assert st["username"] == "hf_ipc_user"

        searched = _send(
            adapter,
            uid,
            "studio.hf.search",
            {"workspace": str(ws), "query": "Qwen2.5", "kind": "model", "limit": "5"},
        )
        assert searched["count"] == 1
        assert searched["results"][0]["sha"] == sha40

        pulled = _send(
            adapter,
            uid,
            "studio.hf.pull",
            {
                "workspace": str(ws),
                "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": sha40,
                "kind": "model",
            },
        )
        assert pulled["security_report"]["passed"] is True
        assert Path(pulled["local_dir"]).is_dir()

        pushed = _send(
            adapter,
            uid,
            "studio.hf.push",
            {
                "workspace": str(ws),
                "repo_id": "hf_ipc_user/vec",
                "artifact_kind": "steering_vector",
                "vector_id": "vec-hf",
                "confirmation": "PUSH_HUGGINGFACE_HUB",
            },
        )
        assert pushed["repo_id"] == "hf_ipc_user/vec"
        assert "README.md" in pushed["uploaded_files"]
    finally:
        adapter.close()


def test_studio_ipc_ssh_configure_probe_and_secrets_roundtrip_without_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATAFORGE_SECRET_BACKEND", "file")
    ws = tmp_path / "ws-ssh-ipc"
    ws.mkdir()
    init_workspace(ws)
    (tmp_path / "known_hosts").write_text("gpu.ipc.test ssh-ed25519 AAAA\n", encoding="utf-8")

    adapter = DesktopAdapter(start_workers=False)
    uid = "00000000-0000-4000-8000-000000000088"
    pem = "-----BEGIN OPENSSH PRIVATE KEY-----\nIPC-SECRET-KEY-LINE\n-----END OPENSSH PRIVATE KEY-----"
    try:
        cfg_res = _send(
            adapter,
            uid,
            "studio.ssh.configure",
            {
                "workspace": str(ws),
                "host_id": "ipc_pod",
                "hostname": "gpu.ipc.test",
                "port": "2202",
                "username": "ubuntu",
                "remote_work_dir": "~/df_ipc",
                "host_key_policy": "strict",
                "known_hosts_path": str(tmp_path / "known_hosts"),
                "set_as_default_mode": "true",
            },
        )
        assert cfg_res["execution_mode"] == "ssh_remote"
        assert cfg_res["ssh"]["configured"] is True
        assert cfg_res["ssh"]["target"] == "ubuntu@gpu.ipc.test:2202"
        assert cfg_res["ssh"]["has_key"] is False

        set_res = _send(
            adapter,
            uid,
            "secrets.set",
            {"workspace": str(ws), "slot": "ssh_key:ipc_pod", "value": pem},
        )
        assert set_res["slot"] == "ssh_key:ipc_pod"
        assert set_res["present"] is True
        assert set_res["windows_compatible"] is True
        assert "IPC-SECRET-KEY-LINE" not in json.dumps(set_res)

        st_res = _send(
            adapter,
            uid,
            "secrets.status",
            {"workspace": str(ws), "slot": "ssh_key:ipc_pod"},
        )
        assert st_res["slots"] == [
            {"slot": "ssh_key:ipc_pod", "present": True, "backend": "file_fallback"}
        ]

        # Mock probe_ssh_remote imported in studio.service
        def _fake_probe_ssh_remote(host: object, **_kwargs: object) -> dict[str, object]:
            return {
                "backend": "ssh_remote",
                "configured": True,
                "reachable": True,
                "target": getattr(host, "display_target", lambda: "ubuntu@gpu.ipc.test:2202")(),
                "remote_os": "Linux",
                "python_version": "3.11.8",
                "cuda_available": True,
                "gpu_name": "NVIDIA L40S",
                "gpu_vram_gb": 48.0,
                "disk_free_gb": 180.0,
                "packages": {"torch": "2.5.0", "unsloth": "2025.1", "transformers": "4.49.0"},
                "finetune_ready": True,
                "steering_ready": True,
                "probe_error": None,
            }

        monkeypatch.setattr("dataforge_workbench.studio.service.probe_ssh_remote", _fake_probe_ssh_remote)
        probe_res = _send(adapter, uid, "studio.ssh.probe", {"workspace": str(ws)})
        assert probe_res["reachable"] is True
        assert probe_res["gpu_name"] == "NVIDIA L40S"
        assert probe_res["finetune_ready"] is True

        del_res = _send(
            adapter,
            uid,
            "secrets.delete",
            {"workspace": str(ws), "slot": "ssh_key:ipc_pod"},
        )
        assert del_res["deleted"] is True
        assert del_res["present"] is False
    finally:
        adapter.close()


def test_preference_and_eval_rpc_contracts(tmp_path: Path) -> None:
    import hashlib

    from dataforge_workbench.studio.eval_lab import EvalSuiteResult, ExperimentDiffResult
    from dataforge_workbench.studio.service import StudioService

    ws = tmp_path / "workspace"
    ws.mkdir()
    init_workspace(ws)
    adapter = DesktopAdapter(start_workers=False)
    uid = "00000000-0000-4000-8000-000000000100"

    def send(method: str, **payload: str) -> dict:
        return _send(adapter, uid, method, {"workspace": str(ws), **payload})

    try:
        pair = send("studio.pairs.add", trait="tone", prompt="Hi", positive_response="Hello", negative_response="Bye")["pair"]
        report = send("studio.pairs.export_preference", trait="tone", output_name="example")
        path = Path(report["path"])
        assert path.parent == ws.resolve() / "studio" / "exports"
        content = path.read_bytes()
        assert json.loads(content) == {
            "prompt": "Hi", "chosen": "Hello", "rejected": "Bye", "trait": "tone", "pair_id": pair["pair_id"],
        }
        assert report["sha256"] == hashlib.sha256(content).hexdigest()
        assert report["pair_count"] == report["valid_count"] == 1
        assert report["dropped_count"] == 0
        assert report["qa"] == {
            "empty_fields_count": 0,
            "identical_response_count": 0,
            "duplicate_prompt_count": 0,
            "length_ratio_warnings": 0,
            "valid_count": 1,
            "dropped_count": 0,
            "warnings": [],
        }
        assert report["trait"] == "tone"

        svc = StudioService(ws)
        config = {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "records": [{"prompt": "Hi", "output": "Hello"}],
            "execution_mode": "notebook_fallback",
        }
        baseline = svc.finetune_launch(**config)["run"]["run_id"]
        candidate = svc.finetune_launch(**config)["run"]["run_id"]
        report = send(
            "studio.eval.diff_runs", run_ids=json.dumps([baseline, candidate]), metrics='["train_loss"]',
        )
        diff = ExperimentDiffResult.from_dict(report)
        assert diff.baseline_run_id == baseline
        assert diff.run_ids == (baseline, candidate)
        assert diff.summary["metrics"] == ["train_loss"]
        assert diff.to_dict() == report

        report = send(
            "studio.eval.run_rubric", run_id=candidate,
            rubric=json.dumps({
                "rubric_id": "basic", "name": "Basic",
                "rules": [{"rule_id": "hello", "kind": "contains", "target": "Hello"}],
            }),
            samples=json.dumps([{"prompt": "Hi", "output": "Hello"}]),
        )
        result = EvalSuiteResult.from_dict(report)
        assert result.run_id == candidate
        assert result.sample_count == 1
        assert result.samples[0].output == "Hello"
        assert result.overall_score == 100.0
        assert result.passed_count == 1
        assert len(result.samples[0].rule_scores) == 1
        assert result.samples[0].rule_scores[0]["passed"] is True
        assert result.to_dict() == report
        eval_path = Path(report["artifact_path"])
        assert eval_path.parent == ws.resolve() / "studio" / "evals"
        assert json.loads(eval_path.read_text(encoding="utf-8")) == report
        assert send("studio.eval.results.list", limit="200", run_id=candidate) == {"results": [report]}
    finally:
        adapter.close()


def test_preference_finetune_and_notebook_rpc(tmp_path: Path) -> None:
    import ast
    import subprocess
    import sys

    ws = tmp_path / "workspace"
    ws.mkdir()
    init_workspace(ws)
    adapter = DesktopAdapter(start_workers=False)
    uid = "00000000-0000-4000-8000-000000000101"

    def send(method: str, **payload: str) -> dict:
        return _send(adapter, uid, method, {"workspace": str(ws), **payload})

    try:
        assert send("studio.colab.status")["colab_gpu_fallback_order"] == ["A100", "L4", "T4"]
        order = send("studio.colab.configure", colab_gpu_fallback_order='[" h100 ","H100","g4"]')
        assert order["colab_gpu_fallback_order"] == ["H100", "G4"]
        assert send("studio.colab.configure", idle_timeout_minutes="15")["colab_gpu_fallback_order"] == ["H100", "G4"]

        options = {
            "training_objective": "orpo", "beta": "0.25", "preference_source": "pairs",
            "pair_trait_filter": "tone", "resume_from_checkpoint": "checkpoint/1",
            "colab_gpu_fallback_order": '["g4","T4"]',
        }
        expected = {**options, "beta": 0.25, "colab_gpu_fallback_order": ["G4", "T4"]}
        launch = {
            "base_model": "model", "manifest_artifact_id": "", "epochs": "1",
            "lora_r": "16", "learning_rate": "0.0002", "runtime_spec": "", "execution_mode": "notebook_fallback",
            "vaccine_vector_id": "",
        }
        notebook_options = {"base_model": "model"}
        for method, payload in (
            ("studio.finetune.launch", launch), ("studio.notebook.export", notebook_options),
        ):
            with pytest.raises(ProtocolFault) as error:
                send(method, **payload, **options)
            assert error.value.code == "DF618"
        assert not (ws / "studio" / "scripts").exists()
        assert not (ws / "studio" / "notebooks").exists()

        send("studio.pairs.add", trait="tone", prompt="Hi", positive_response="Hello", negative_response="Bye")
        mlx_launch = {**launch, "execution_mode": "local_mlx"}
        seq2seq_model = "facebook/nllb-200-distilled-600M"
        for method, payload in (
            ("studio.finetune.launch", {**mlx_launch, **options}),
            ("studio.finetune.launch", {
                **mlx_launch, "manifest_artifact_id": "unused-manifest", "resume_from_checkpoint": "checkpoint/1",
            }),
            ("studio.finetune.launch", {**launch, **options, "base_model": seq2seq_model}),
            ("studio.notebook.export", {**notebook_options, **options, "execution_mode": "local_mlx"}),
            ("studio.notebook.export", {**notebook_options, **options, "base_model": seq2seq_model}),
        ):
            with pytest.raises(ProtocolFault) as error:
                send(method, **payload)
            assert error.value.code == "DF618"
        assert not (ws / "studio" / "scripts").exists()
        assert not (ws / "studio" / "notebooks").exists()

        run = send("studio.finetune.launch", **launch, **options)["run"]
        assert run["status"] == "ready_for_colab_notebook"
        assert {key: run["config_summary"][key] for key in options} == expected
        assert run["config_summary"]["record_count"] == 1
        assert run["artifacts"]["preference_jsonl_path"] == run["artifacts"]["sft_jsonl_path"]

        notebook = send("studio.notebook.export", **notebook_options, **options)
        cells = json.loads(notebook["notebook_json"])["cells"]
        sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
        config_expr = next(line for line in sources[-1].splitlines() if line.startswith("CONFIG = json.loads("))
        config = json.loads(ast.literal_eval(config_expr.removeprefix("CONFIG = json.loads(").removesuffix(")")))
        assert {key: config[key] for key in expected} == expected
        assert config["dataset_path"] == "preference_dataset.jsonl"
        assert (ws / notebook["relative_path"]).is_file()
        subprocess.run([sys.executable, "-c", sources[-2]], cwd=tmp_path, check=True)
        assert (tmp_path / "preference_dataset.jsonl").read_bytes() == Path(run["artifacts"]["preference_jsonl_path"]).read_bytes()
    finally:
        adapter.close()


def test_phase_one_model_validation_and_round_trips() -> None:
    from dataforge_workbench.studio.eval_lab import (
        EvalRubricRule,
        EvalRubricSpec,
        EvalSuiteRequest,
    )
    from dataforge_workbench.studio.finetune import FinetuneJobConfig
    from dataforge_workbench.studio.models import ColabConfig, ColabFallbackState, StudioError

    state = ColabFallbackState("gpu_a100", "gpu_t4", attempted_specs=("gpu_a100", "gpu_t4"))
    assert ColabFallbackState.from_dict(state.to_dict()) == state
    assert ColabConfig.from_dict({}).colab_gpu_fallback_order == ("A100", "L4", "T4")
    for options in (
        {"beta": True}, {"beta": float("inf")}, {"training_objective": "ppo"},
        {"preference_source": "file"}, {"resume_from_checkpoint": r"C:..\file"},
        {"resume_from_checkpoint": "\t"}, {"colab_gpu_fallback_order": ()},
    ):
        with pytest.raises(StudioError) as error:
            FinetuneJobConfig("model", "sft.jsonl", "job", **options)
        assert error.value.code == "DF618"

    rule = EvalRubricRule("rule", "contains", target="Hello")
    spec = EvalRubricSpec("rubric", "Sample", (rule,))
    request = EvalSuiteRequest("Sample", spec, samples=({"prompt": "Hi", "output": "Hello"},))
    assert isinstance(request.to_dict()["rubric"]["rules"], list)
    assert EvalSuiteRequest.from_dict(request.to_dict()) == request
    with pytest.raises(StudioError, match="pass_threshold"):
        EvalRubricSpec("rubric", "Sample", (rule,), pass_threshold=101)


def test_phase_one_exports_and_eval_reject_symlinked_workspace_artifacts(tmp_path: Path) -> None:
    from dataforge_workbench.studio.models import StudioError
    from dataforge_workbench.studio.service import StudioService

    ws = tmp_path / "workspace"
    svc = StudioService(ws)
    svc.studio_dir.mkdir(parents=True, exist_ok=True)
    svc.runs_dir.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    unrelated_file = external / "data.json"
    unrelated_file.write_text("[]", encoding="utf-8")
    try:
        svc.pair_store.path.symlink_to(unrelated_file)
        (svc.runs_dir / "linked.json").symlink_to(unrelated_file)
        svc.exports_dir.symlink_to(external, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks requires privileges on some Windows hosts")

    with pytest.raises(StudioError, match="safely export"):
        svc.pairs_export_preference()
    svc.pair_store.path.unlink()
    with pytest.raises(StudioError, match="safely export"):
        svc.pairs_export_preference()
    with pytest.raises(StudioError, match="safely load"):
        svc.eval_diff_runs(run_ids=("linked", "missing"))
    assert list(external.iterdir()) == [unrelated_file]
