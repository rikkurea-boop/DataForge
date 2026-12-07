"""Wave 3A integration across desktop IPC, Studio, and the training recipes."""

from __future__ import annotations

import ast
import hashlib
import json
import runpy
import shutil
import struct
import subprocess
import sys
import wave
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import PROTOCOL_VERSION, parse_request
from dataforge_workbench.studio import StudioError, StudioService
from dataforge_workbench.studio import service as studio_service
from dataforge_workbench.studio.bundles import MultimodalBundleStore
from dataforge_workbench.studio.recipes import (
    RecipeCapabilities,
    TrlVlmSftRecipe,
    WhisperLoraRecipe,
)
from dataforge_workbench.studio.telemetry import (
    extract_emitted_artifact_targets,
    parse_dataforge_events,
)
from dataforge_workbench.studio.training_config import ProTrainingConfig


@pytest.fixture
def service(tmp_path):
    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    return StudioService(workspace)


@pytest.fixture
def rpc():
    adapter = DesktopAdapter(start_workers=False)

    def send(method, **payload):
        request = parse_request(json.dumps({
            "protocol": PROTOCOL_VERSION,
            "type": "request",
            "id": str(uuid4()),
            "method": method,
            "payload": payload,
        }).encode("utf-8"))
        return adapter.dispatch(request)

    return send


@pytest.fixture
def text_manifest(service, tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"input":"A","output":"First"}\n{"input":"B","output":"Second"}\n', encoding="utf-8")
    return service.import_sft_file(source_path=path)["manifest_artifact_id"]


def _script_value(script, name):
    for node in ast.parse(script).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            if name == "CONFIG":
                return json.loads(ast.literal_eval(node.value.args[0]))
            return ast.literal_eval(node.value)
    pytest.fail(f"Generated script has no {name} assignment")


def _write_png(path, pixel):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes([0, pixel])))
        + chunk(b"IEND", b"")
    )


def _bundle(service, modality, part):
    return service.bundles_build(modality=modality, samples=[{
        "sample_id": "row",
        "split": "train",
        "split_group": "group",
        "messages": [
            {"role": "user", "content": [part]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
        ],
    }])["bundle"]


@pytest.fixture
def audio_bundle(service, tmp_path):
    source = tmp_path / "speech.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x00" * 160)
    asset = service.bundles_register_asset(source_path=source, media_type="audio/wav")["asset"]
    return _bundle(service, "audio_stt", {
        "type": "audio", "rel_path": "audio/speech.wav", "asset_digest": asset["asset_digest"],
    })


def test_preflight_and_preset_rpc_match_service(service, rpc):
    pro = ProTrainingConfig(seed=5, quantization_mode="4bit", gradient_checkpointing="standard")
    raw_pro = pro.to_canonical_dict()
    estimate = rpc(
        "studio.estimate_vram", base_model="openai/whisper-small", target_family="whisper",
        available_vram_gb="16", pro_config=raw_pro,
    )
    assert estimate == service.estimate_vram(
        base_model="openai/whisper-small", target_family="whisper", available_vram_gb=16,
        pro_config=raw_pro,
    )
    assert estimate["status"] == "fits"

    metadata = {"name": "Small GPU", "target_family": "whisper", "hyperparameters": {"batch_size": 2}}
    exported = rpc("studio.export_training_preset", pro_config=raw_pro, **metadata)
    assert exported == service.export_training_preset(pro_config=pro, **metadata)
    imported = rpc("studio.import_training_preset", preset_json=exported["preset_json"])
    assert imported == service.import_training_preset(preset_json=exported["preset"])
    assert imported["pro_config"] == raw_pro
    with pytest.raises(StudioError) as error:
        service.estimate_vram(base_model="openai/whisper-small", pro_config={"seed": True})
    assert error.value.code == "DF618"


@pytest.mark.parametrize("key", [
    "epochs", "lora_r", "lora_alpha", "learning_rate", "batch_size", "max_seq_length",
    "max_duration_ms", "min_pixels", "max_pixels", "lisa_layers", "beta", "runtime_spec",
])
@pytest.mark.parametrize("value", [False, True])
def test_direct_preset_rejects_booleans_outside_boolean_fields(service, key, value):
    hyperparameters = {key: value}
    with pytest.raises(StudioError, match=rf"\b{key}\b") as error:
        service.export_training_preset(hyperparameters=hyperparameters)
    assert error.value.code == "DF618"

    preset = service.export_training_preset()["preset"]
    with pytest.raises(StudioError, match=rf"\b{key}\b") as error:
        service.import_training_preset(preset_json={**preset, "hyperparameters": hyperparameters})
    assert error.value.code == "DF618"


@pytest.mark.parametrize("value", [False, True])
def test_direct_preset_round_trips_4bit_flag_and_numeric_lora_alpha(service, rpc, value):
    hyperparameters = {"load_in_4bit": value, "lora_alpha": 32}
    exported = service.export_training_preset(hyperparameters=hyperparameters)
    assert rpc("studio.export_training_preset", hyperparameters=hyperparameters) == exported
    for imported in (
        service.import_training_preset(preset_json=exported["preset_json"]),
        rpc("studio.import_training_preset", preset_json=exported["preset_json"]),
    ):
        assert imported["hyperparameters"] == hyperparameters
        assert imported["hyperparameters"]["load_in_4bit"] is value


@pytest.mark.parametrize("objective", ["sft", "dpo"])
def test_text_launch_and_notebook_share_effective_digest(service, rpc, text_manifest, objective):
    if objective == "dpo":
        service.pairs_add(trait="concise", prompt="A", positive_response="Good", negative_response="Bad")
    settings = {
        "workspace": str(service.workspace),
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "manifest_artifact_id": text_manifest,
        "epochs": "2",
        "lora_r": "8",
        "learning_rate": "0.0003",
        "runtime_spec": "gpu_t4",
        "vaccine_vector_id": "",
        "training_objective": objective,
        "pro_config": {"seed": 17, "lora_alpha": 24, "gradient_accumulation_steps": 4},
    }
    exported = rpc("studio.notebook.export", **settings)
    launched = rpc("studio.finetune.launch", execution_mode="notebook_fallback", **settings)
    run = launched["run"]
    assert run["status"] == "ready_for_colab_notebook"
    digest = exported["effective_settings_digest"]
    assert digest == launched["effective_settings_digest"] == run["config_summary"]["effective_settings_digest"]

    export_notebook = json.loads(exported["notebook_json"])
    launch_notebook = json.loads(Path(run["artifacts"]["notebook_path"]).read_text())
    script = Path(run["artifacts"]["script_path"]).read_text()
    configs = [_script_value(script, "CONFIG")]
    export_script = next(
        "".join(cell["source"]) for cell in export_notebook["cells"] if "CONFIG = " in "".join(cell["source"])
    )
    launch_cell = ast.parse("".join(launch_notebook["cells"][3]["source"]))
    launch_script = next(
        ast.literal_eval(node.args[0]) for node in ast.walk(launch_cell)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "write_text"
    )
    configs.extend(_script_value(source, "CONFIG") for source in (export_script, launch_script))
    dataset_sha = hashlib.sha256(Path(run["artifacts"]["sft_jsonl_path"]).read_bytes()).hexdigest()
    for config in configs:
        assert config["effective_settings_digest"] == digest
        assert config["dataset_sha256"] == dataset_sha
        assert (config["seed"], config["lora_alpha"], config["gradient_accumulation_steps"]) == (17, 24, 4)

    changed = rpc("studio.notebook.export", **{**settings, "pro_config": {"seed": 18}})
    assert changed["effective_settings_digest"] != digest


@pytest.mark.parametrize("field", [
    "base_model", "scratchpad_code", "runtime_spec", "training_objective", "preference_source",
    "pair_trait_filter", "resume_from_checkpoint", "manifest_artifact_id", "vaccine_vector_id",
    "epochs", "lora_r", "learning_rate", "lisa_layers",
])
def test_text_notebook_export_rejects_invalid_unicode(service, rpc, field):
    args = {"base_model": "Qwen/Qwen2.5-0.5B-Instruct"}
    args[field] = chr(0xD800)

    with pytest.raises(StudioError, match=f"{field} must contain valid Unicode") as service_error:
        service.export_colab_notebook(**args)
    assert service_error.value.code == "DF618"

    with pytest.raises(ProtocolFault) as rpc_error:
        rpc("studio.notebook.export", workspace=str(service.workspace), **args)
    assert rpc_error.value.code == "DF618"
    assert not list(service.notebooks_dir.glob("*"))


def test_text_notebook_export_validates_generated_json_before_writing(service, monkeypatch):
    monkeypatch.setattr(
        "dataforge_workbench.studio.service_training.build_ipynb_notebook",
        lambda *_: {"metadata": {"name": chr(0xD800)}},
    )

    with pytest.raises(StudioError, match="notebook_json must contain valid Unicode") as error:
        service.export_colab_notebook(base_model="Qwen/Qwen2.5-0.5B-Instruct")
    assert error.value.code == "DF618"
    assert not list(service.notebooks_dir.glob("*"))


def test_vlm_rpc_resolves_verified_asset_lineage(service, rpc, tmp_path, monkeypatch):
    parent = tmp_path / "parent.png"
    child = tmp_path / "child.png"
    _write_png(parent, 0)
    _write_png(child, 255)
    parent_digest = service.bundles_register_asset(source_path=parent, media_type="image/png")["asset"]["asset_digest"]
    child_digest = service.bundles_register_asset(
        source_path=child, media_type="image/png", parent_digest=parent_digest, transform_fingerprint="fixture",
    )["asset"]["asset_digest"]
    bundle = _bundle(service, "vlm", {"type": "image", "rel_path": "images/child.png", "asset_digest": child_digest})
    verification = MultimodalBundleStore.verify_bundle
    verified = []
    compile_recipe = TrlVlmSftRecipe.compile

    def verify(store, bundle_id):
        result = verification(store, bundle_id)
        verified.append((store, bundle_id))
        return result

    def compile_verified(recipe, **kwargs):
        store = kwargs["options"]["bundle_store"]
        assert (store, bundle["bundle_id"]) in verified
        assert store.resolve_root_lineage(child_digest) == parent_digest
        return compile_recipe(recipe, **kwargs)

    monkeypatch.setattr(MultimodalBundleStore, "verify_bundle", verify)
    monkeypatch.setattr(TrlVlmSftRecipe, "compile", compile_verified)
    launched = rpc(
        "studio.vlm.finetune.launch", workspace=str(service.workspace), bundle_id=bundle["bundle_id"],
        base_model="Qwen/Qwen2.5-VL-3B-Instruct", execution_mode="notebook_fallback",
        batch_size="2", max_seq_length="512", pro_config={"lora_alpha": 32, "eval_split_ratio": 0.25, "seed": 11},
    )
    run = launched["run"]
    assert run["status"] == "ready_for_colab_notebook"
    assert run["config_summary"]["lora_alpha"] == 32
    script = Path(run["artifacts"]["script_path"]).read_text()
    config = _script_value(script, "CONFIG")
    assert config["lineage_roots"] == {child_digest: parent_digest}
    assert (config["lora_alpha"], config["batch_size"], config["max_seq_length"]) == (32, 2, 512)
    assert (config["eval_split_ratio"], config["seed"]) == (0.25, 11)


@pytest.mark.parametrize(("overrides", "message"), [
    ({"output_name": "CON"}, "output_name must be a safe single filename"),
    ({"output_name": "con.txt"}, "output_name must be a safe single filename"),
    ({"output_name": "NUL"}, "output_name must be a safe single filename"),
    ({"output_name": chr(0xD800)}, "output_name must contain valid Unicode"),
    ({"base_model": chr(0xD800)}, "base_model must contain valid Unicode"),
])
def test_vlm_launch_rejects_invalid_model_or_output_name(service, rpc, tmp_path, overrides, message):
    image = tmp_path / "image.png"
    _write_png(image, 0)
    digest = service.bundles_register_asset(source_path=image, media_type="image/png")["asset"]["asset_digest"]
    bundle = _bundle(service, "vlm", {"type": "image", "rel_path": "images/image.png", "asset_digest": digest})
    args = {
        "bundle_id": bundle["bundle_id"],
        "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "execution_mode": "notebook_fallback",
        **overrides,
    }

    with pytest.raises(StudioError, match=message) as service_error:
        service.vlm_finetune_launch(**args)
    assert service_error.value.code == "DF618"

    with pytest.raises(ProtocolFault) as rpc_error:
        rpc("studio.vlm.finetune.launch", workspace=str(service.workspace), **args)
    assert rpc_error.value.code == "DF618"


def test_vlm_rejects_truthy_consent_and_reports_bin_checkpoint_error(service, tmp_path, monkeypatch):
    image = tmp_path / "image.png"
    _write_png(image, 0)
    digest = service.bundles_register_asset(source_path=image, media_type="image/png")["asset"]["asset_digest"]
    bundle = _bundle(service, "vlm", {"type": "image", "rel_path": "images/image.png", "asset_digest": digest})
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "pytorch_model.bin").touch()

    with MultimodalBundleStore.for_workspace(service.workspace) as store:
        plan = TrlVlmSftRecipe().compile(
            bundle=store.load_bundle(bundle["bundle_id"]),
            capabilities=RecipeCapabilities(
                execution_mode="local", allow_unsloth_lgpl="true", packages={"unsloth": "2026.1"},
            ),
            options={"base_model": str(checkpoint), "output_name": "vlm"},
        )
    assert plan.options["use_unsloth"] is False

    launched = service.vlm_finetune_launch(
        bundle_id=bundle["bundle_id"], base_model=str(checkpoint),
        execution_mode="notebook_fallback", allow_unsloth_lgpl="true",
    )
    assert launched["run"]["config_summary"]["allow_unsloth_lgpl"] is False

    pytest.importorskip("safetensors")
    script = runpy.run_path(launched["run"]["artifacts"]["script_path"])
    with pytest.raises(ValueError) as error:
        script["_check_local_checkpoint"](str(checkpoint))
    message = "DF618: Local base_model contains .bin files without valid .safetensors weights"
    assert str(error.value) == message

    main = script["main"]
    runtime = main.__globals__
    monkeypatch.setitem(runtime, "ensure_dependencies", lambda: None)
    monkeypatch.setitem(runtime, "_resolve_bundle_root", lambda: tmp_path)
    monkeypatch.setitem(runtime, "_load_bundle_splits", lambda _root: ({}, [], []))
    for name, stub in {
        "torch": SimpleNamespace(),
        "datasets": SimpleNamespace(Dataset=None),
        "peft": SimpleNamespace(LoraConfig=None),
        "transformers": SimpleNamespace(EarlyStoppingCallback=None, set_seed=lambda _seed: None),
        "trl": SimpleNamespace(SFTConfig=None, SFTTrainer=None),
        "trl.trainer.sft_trainer": SimpleNamespace(DataCollatorForVisionLanguageModeling=None),
    }.items():
        monkeypatch.setitem(sys.modules, name, stub)
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == message


def test_whisper_rpc_notebook_and_mlx_rejection(service, rpc, audio_bundle):
    args = {
        "workspace": str(service.workspace),
        "bundle_id": audio_bundle["bundle_id"],
        "base_model": "openai/whisper-tiny",
        "language": "en",
        "task": "translate",
        "pro_config": {"lora_alpha": 32, "seed": 11},
    }
    result = rpc("studio.whisper.finetune.launch", execution_mode="notebook_fallback", **args)
    run = result["run"]
    assert run["status"] == "ready_for_colab_notebook"
    assert run["config_summary"]["recipe_id"] == WhisperLoraRecipe.recipe_id
    notebook = json.loads(Path(run["artifacts"]["notebook_path"]).read_text())
    assert notebook["metadata"]["accelerator"] == "GPU"
    script = Path(run["artifacts"]["script_path"]).read_text()
    config = _script_value(script, "CONFIG")
    assert result["plan_digest"] == _script_value(script, "PLAN_DIGEST")
    assert result["effective_settings_digest"] == config["effective_settings_digest"]
    assert (config["language"], config["task"], config["lora_alpha"], config["pro_config"]["seed"]) == ("en", "translate", 32, 11)

    # A missing bundle would fail differently if MLX reached the store.
    with pytest.raises(ProtocolFault) as error:
        rpc("studio.whisper.finetune.launch", **{**args, "bundle_id": "missing", "execution_mode": "local_mlx"})
    assert error.value.code == "DF618"
    with pytest.raises(StudioError, match="CUDA Preview"):
        service.whisper_finetune_launch(
            bundle_id="missing", base_model="openai/whisper-tiny", execution_mode="local_mlx",
        )
    assert len(service.runs_list()["runs"]) == 1


@pytest.mark.parametrize(
    ("mode", "wrong_plan"),
    [("local", False), ("colab_api", False), ("ssh_remote", False), ("colab_api", True)],
)
def test_whisper_dispatch_persists_verified_output(service, audio_bundle, mode, wrong_plan, monkeypatch, tmp_path):
    bundle_id = audio_bundle["bundle_id"]
    calls = []
    staged = []
    remote_root = f"/workspace/df/bundles/{bundle_id}"
    if mode == "colab_api":
        monkeypatch.setattr(service.token_store, "ensure_fresh_access_token", lambda **kwargs: "fixture-token")
    if mode == "ssh_remote":
        def stage_bundle(host, *, bundle_store, bundle_id, **kwargs):
            staged.append(bundle_store.verify_bundle(bundle_id))
            return SimpleNamespace(published_location=remote_root)

        monkeypatch.setattr(studio_service, "stage_bundle_over_ssh", stage_bundle)
        service.ssh_configure(hostname="gpu.example.com", username="trainer", remote_work_dir="/workspace/df")

    def launch(request):
        calls.append(request)
        config = _script_value(request.script, "CONFIG")
        assert config["pro_config"]["seed"] == 4
        work = tmp_path / "runner"
        work.mkdir()
        if mode == "local":
            mount, = request.readonly_mount_dirs
            assert request.bundle_manifest_path == mount / "manifest.json"
            assert request.bundle_manifest_path.is_file()
            assert config["bundle_root"] == str(mount)
        elif mode == "colab_api":
            assert request.extra["token"] == "fixture-token"
            files = {"manifest.json", *(entry["rel_path"] for entry in (*audio_bundle["shards"], *audio_bundle["assets"]))}
            (archive_name, archive), = request.uploads
            assert archive_name == f"{request.job_tag}-bundle.zip"
            with zipfile.ZipFile(archive) as bundle_zip:
                assert set(bundle_zip.namelist()) == files
            shutil.copyfile(archive, work / archive_name)
            assert config["bundle_root"] == f"bundles/{bundle_id}"
        else:
            assert len(staged) == 1 and staged[0]["ok"]
            assert config["bundle_root"] == remote_root
            assert not request.uploads

        outputs = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"fake-weights"}
        manifest = {
            "bundle_digest": audio_bundle["bundle_digest"],
            "plan_digest": "sha256:" + "0" * 64 if wrong_plan else _script_value(request.script, "PLAN_DIGEST"),
            "files": [
                {"rel_path": name, "byte_size": len(data), "sha256": f"sha256:{hashlib.sha256(data).hexdigest()}"}
                for name, data in outputs.items()
            ],
        }
        outputs["output_manifest.json"] = json.dumps(manifest).encode()
        fixture_runner = f'''
import json

def emit(stage, **fields):
    print("DATAFORGE_EVENT:" + json.dumps({{"stage": stage, **fields}}))

def main():
    if {mode!r} == "colab_api":
        root = Path(os.environ["DATAFORGE_BUNDLE_ROOT"])
        assert json.loads((root / "manifest.json").read_text())["bundle_id"] == {bundle_id!r}
    adapter = Path("dataforge_outputs/test/adapter")
    adapter.mkdir(parents=True)
    for name, content in {outputs!r}.items():
        (adapter / name).write_bytes(content)
    emit("training_completed", adapter_dir=str(adapter), train_rows=1)
'''
        transport = request.script[request.script.index("\n_BUNDLE_ARCHIVE ="):]
        executed = subprocess.run(
            [sys.executable, "-B", "-S", "-c", fixture_runner + transport],
            cwd=work, check=True, capture_output=True, text=True, timeout=15,
        )
        events = parse_dataforge_events(executed.stdout)
        targets, _ = extract_emitted_artifact_targets(events)
        (artifact, remote_path), = targets
        assert artifact == "adapter_zip_path"
        destination = request.download_dir / Path(remote_path).name
        destination.parent.mkdir(parents=True)
        shutil.copyfile(work / remote_path, destination)
        return {"events": events, "downloaded_artifacts": {artifact: str(destination)}}

    monkeypatch.setattr(service.compute_backends.get(mode), "launch", launch)
    kwargs = {
        "bundle_id": bundle_id,
        "base_model": "openai/whisper-tiny",
        "execution_mode": mode,
        "async_mode": mode == "local",
        "pro_config": ProTrainingConfig(seed=4),
    }
    if wrong_plan:
        with pytest.raises(StudioError, match="plan_digest mismatch"):
            service.whisper_finetune_launch(**kwargs)
        failed, = service.runs_list()["runs"]
        assert failed["status"] == "failed"
        assert not (calls[0].download_dir / "adapter").exists()
        return

    result = service.whisper_finetune_launch(**kwargs)
    if mode == "local":
        assert result["run"]["status"] == "running_training"
        assert service.wait_for_background_jobs(timeout_s=5)
    run = service._load_run(result["run"]["run_id"])
    assert run.status == "completed", run.error
    assert run.config_summary["verified_output_manifest"]["verified"] is True
    assert run.config_summary["effective_settings_digest"] == result["effective_settings_digest"]
    assert (Path(run.artifacts["adapter_dir"]) / "adapter_model.safetensors").read_bytes() == b"fake-weights"
    assert Path(run.artifacts["adapter_zip_path"]).is_file()
    assert len(calls) == 1
    assert all(not path.exists() for _, path in calls[0].uploads)
    assert all(not path.exists() for path in calls[0].readonly_mount_dirs)


def test_eval_diff_marks_missing_and_empty_references_as_incomparable(service, text_manifest):
    rubric = {"rules": [{"rule_id": "word-error", "kind": "max_wer", "threshold": 0.25}]}
    run_ids = []
    for reference in ({}, {"reference": ""}):
        run = service.finetune_launch(
            base_model="Qwen/Qwen2.5-0.5B-Instruct", manifest_artifact_id=text_manifest,
            execution_mode="notebook_fallback",
        )["run"]
        run_ids.append(run["run_id"])
        graded = service.eval_run_rubric(
            rubric=rubric, run_id=run["run_id"], samples=[{"prompt": "Say hello", "output": "Hello", **reference}],
        )
        assert graded["samples"][0]["reference"] == ""
        assert bool(graded["samples"][0].get("reference_missing")) == ("reference" not in reference)

    report = service.eval_diff_runs(run_ids=run_ids, metrics=["overall_score"])
    assert report["summary"]["eval_comparable"] is False
    assert report["deltas"][0]["direction"] == "unknown"


def test_multimodal_launch_rejects_invalid_unicode_before_writing(service, tmp_path, audio_bundle):
    image = tmp_path / "image.png"
    _write_png(image, 0)
    digest = service.bundles_register_asset(source_path=image, media_type="image/png")["asset"]["asset_digest"]
    vlm_bundle = _bundle(service, "vlm", {"type": "image", "rel_path": "images/image.png", "asset_digest": digest})

    with pytest.raises(StudioError, match="runtime_spec must contain valid Unicode") as whisper_err:
        service.whisper_finetune_launch(
            bundle_id=audio_bundle["bundle_id"],
            base_model="openai/whisper-tiny",
            execution_mode="notebook_fallback",
            runtime_spec=chr(0xD800),
        )
    assert whisper_err.value.code == "DF618"

    with pytest.raises(StudioError, match="runtime_spec must contain valid Unicode") as vlm_err:
        service.vlm_finetune_launch(
            bundle_id=vlm_bundle["bundle_id"],
            base_model="Qwen/Qwen2.5-VL-3B-Instruct",
            execution_mode="notebook_fallback",
            runtime_spec=chr(0xD800),
        )
    assert vlm_err.value.code == "DF618"

    assert not any(service.notebooks_dir.glob("*")) if service.notebooks_dir.exists() else True
    assert not any(service.scripts_dir.glob("*")) if service.scripts_dir.exists() else True
    assert not any(service.runs_dir.glob("*")) if service.runs_dir.exists() else True
