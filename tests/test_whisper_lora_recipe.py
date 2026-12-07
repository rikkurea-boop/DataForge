from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import struct
import sys
import wave
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from dataforge_workbench.studio.bundles import (
    BUNDLE_SCHEMA_VERSION,
    MultimodalBundleManifest,
    MultimodalBundleStore,
    MultimodalSample,
    _compute_bundle_digest,
    cleanup_readonly_view,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.recipes import (
    RecipeCapabilities,
    TrainingRecipe,
    verify_output_manifest,
)
from dataforge_workbench.studio.recipes_whisper import (
    WhisperLoraRecipe,
    _format_bundle_root,
    verify_whisper_output_manifest,
)
from dataforge_workbench.studio.training_config import ProTrainingConfig

_OPTIONS = {"base_model": "openai/whisper-tiny", "output_name": "whisper-test"}
_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _wav(frames=160, *, sample=0, rate=16_000):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<h", sample) * frames)
    return stream.getvalue()


def _digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


@pytest.fixture
def abstract_bundle():
    return MultimodalBundleManifest(
        bundle_id="example-audio",
        schema_version=BUNDLE_SCHEMA_VERSION,
        modality="audio_stt",
        bundle_digest=_digest(b"example"),
        manifest_artifact_id="example-manifest",
        shards=(),
        assets=(),
        split_counts={"train": 1},
        total_asset_bytes=0,
        created_at="2026-01-01T00:00:00Z",
    )


@pytest.fixture
def mount_bundle(tmp_path):
    root = tmp_path / "view"

    def mount(clips=None, *, clip_bounds=None):
        if clips is None:
            clips = ((_wav(), "audio/wav"), (_wav(sample=1), "audio/wav"))
        samples = []
        with MultimodalBundleStore.for_workspace(tmp_path / "workspace") as store:
            for index, (data, media_type) in enumerate(clips):
                name = f"clip-{index}.{media_type.split('/')[1]}"
                source = tmp_path / name
                source.write_bytes(data)
                asset = store.register_asset(source, media_type=media_type)
                audio = {
                    "type": "audio", "rel_path": f"audio/{name}", "asset_digest": asset.asset_digest,
                }
                if clip_bounds and index == 0:
                    audio.update(clip_start_ms=clip_bounds[0], clip_end_ms=clip_bounds[1])
                samples.append(MultimodalSample(
                    sample_id=f"row-{index}", split=("train", "val")[index], split_group=f"group-{index}",
                    messages=(
                        {"role": "user", "content": [audio]},
                        {"role": "assistant", "content": [{"type": "text", "text": "Xin chào"}]},
                    ),
                    target="Chào bạn" if index == 0 else None,
                ))
            manifest = store.build_bundle(samples, modality="audio_stt")
            store.materialize_readonly_view(manifest.bundle_id, root)
        return root, manifest

    yield mount
    cleanup_readonly_view(root)


def _compile(bundle, mode="local", **options):
    return WhisperLoraRecipe().compile(
        bundle=bundle, capabilities=RecipeCapabilities(execution_mode=mode),
        options={**_OPTIONS, **options},
    )


def _load_runner(plan):
    namespace = {"__name__": "test_whisper_runner"}
    exec(compile(plan.script_text, "<whisper-runner>", "exec"), namespace)  # noqa: S102
    return namespace


def _load_splits(runner, root):
    with runner["pin_bundle_root"](root) as pinned_root:
        return runner["load_bundle_splits"](pinned_root)


def _leak_validation_group(root, manifest):
    shard, = manifest.shards
    path = root / shard.rel_path
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    train = next(row for row in rows if row["split"] == "train")
    val = next(row for row in rows if row["split"] == "val")
    val["split_group"] = train["split_group"]
    encoded = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    shard = replace(shard, sha256=_digest(encoded), byte_size=len(encoded))
    manifest = replace(manifest, shards=(shard,), bundle_digest=_compute_bundle_digest(
        schema_version=manifest.schema_version, modality=manifest.modality, shards=(shard,),
        assets=manifest.assets, split_counts=manifest.split_counts,
        total_asset_bytes=manifest.total_asset_bytes, digest_version=manifest.digest_version,
    ))
    path.chmod(0o600)
    path.write_bytes(encoded)
    path = root / "manifest.json"
    path.chmod(0o600)
    path.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    return manifest


@pytest.mark.parametrize("mode", ["local", "colab_api", "notebook_fallback", "ssh_remote"])
@pytest.mark.parametrize("task", ["audio_stt_sft", "audio_whisper_lora"])
def test_supports_and_compiles_cuda_preview(abstract_bundle, mode, task):
    recipe = WhisperLoraRecipe()
    assert isinstance(recipe, TrainingRecipe)
    assert recipe.supports(task, "whisper", mode)
    assert recipe.supports(task, "audio_stt", mode)
    assert not recipe.supports("whisper_lora", "whisper", mode)
    assert not recipe.supports(task, "vlm", mode)
    assert not recipe.supports(task, "whisper", "local_mlx")

    plan = _compile(abstract_bundle, mode, task=task, model_family="audio_stt")
    assert (plan.recipe_id, plan.recipe_version) == ("audio.whisper_lora.v1", "1.0.0")
    assert (plan.task, plan.model_family) == (task, "audio_stt")
    assert plan.options["execution_mode"] == mode
    assert plan.plan_digest == _compile(abstract_bundle, mode, task=task, model_family="audio_stt").plan_digest
    assert plan.plan_digest != _compile(
        abstract_bundle, mode, task=task, model_family="audio_stt", epochs=2,
    ).plan_digest
    assert plan.notebook_dict["metadata"]["accelerator"] == "GPU"
    ast.parse(plan.script_text)


def test_rejects_local_mlx_and_wrong_or_empty_bundle(abstract_bundle):
    with pytest.raises(StudioError, match="CUDA Preview.*MLX") as error:
        _compile(abstract_bundle, "local_mlx")
    assert error.value.code == "DF618"
    for bundle, message in [
        ({}, "audio_stt MultimodalBundleManifest"),
        (replace(abstract_bundle, modality="vlm"), "audio_stt MultimodalBundleManifest"),
        (replace(abstract_bundle, split_counts={"val": 1}), "train sample count"),
    ]:
        with pytest.raises(StudioError, match=message) as error:
            _compile(bundle)
        assert error.value.code == "DF618"


@pytest.mark.parametrize("path_option", ["readonly_view_dir", "manifest_path", "bundle_root"])
def test_materialized_wav_yields_safe_runner_and_notebook(mount_bundle, path_option, tmp_path):
    root, bundle = mount_bundle()
    path = root / "manifest.json" if path_option == "manifest_path" else root
    notebook_path = tmp_path / "notebooks" / "whisper.ipynb"
    plan = WhisperLoraRecipe().compile(
        bundle=bundle,
        capabilities=RecipeCapabilities(execution_mode="local"),
        options={**_OPTIONS, path_option: path, "model_revision": _REVISION, "require_pinned_revision": True},
        notebook_destination=notebook_path,
    )
    assert plan.bundle_digest == bundle.bundle_digest
    assert plan.model_revision == _REVISION
    assert plan.readonly_mount_dirs == ((root,) if path_option == "readonly_view_dir" else ())
    assert plan.expected_outputs.required_files == ("adapter_config.json", "adapter_model.safetensors")
    assert plan.expected_outputs.optional_files == ("tokenizer_config.json", "preprocessor_config.json")
    script = plan.script_text
    assert "CONFIG = json.loads(" in script
    assert "use_safetensors=True" in script
    assert "trust_remote_code=False" in script
    assert plan.options["requirements"] == [
        "torch==2.6.0", "transformers==4.57.6", "peft==0.18.1", "accelerate==1.12.0",
        "datasets==4.4.0", "safetensors==0.5.3",
    ]
    ast.parse(script)
    notebook = json.loads(notebook_path.read_bytes())
    assert notebook == plan.notebook_dict
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    runner = _load_runner(plan)
    assert runner["PLAN_DIGEST"] == plan.plan_digest
    train, val = _load_splits(runner, root)
    assert [row["transcript"] for row in train] == ["Chào bạn"]
    assert [row["transcript"] for row in val] == ["Xin chào"]


@pytest.mark.parametrize(
    "data, media_type, message",
    [
        (struct.pack(">4s5Ih", b".snd", 24, 2, 3, 16_000, 1, 0), "audio/basic", "normalized WAV"),
        (_wav(rate=8000), "audio/wav", "normalized WAV"),
        (_wav(frames=480_001), "audio/wav", "max_duration_ms=30000"),
    ],
)
def test_materialized_audio_fails_compile_and_abstract_runner_validation(mount_bundle, data, media_type, message):
    root, bundle = mount_bundle(((data, media_type),))
    with pytest.raises(StudioError, match=message) as error:
        _compile(bundle, bundle_root=root, validate_manifest=False)
    assert error.value.code == "DF618"

    runner = _load_runner(_compile(bundle))
    with pytest.raises(ValueError, match="WAV|max_duration_ms=30000"):
        _load_splits(runner, root)


def test_materialized_validation_split_leak_fails_closed(mount_bundle):
    root, bundle = mount_bundle()
    leaked_bundle = _leak_validation_group(root, bundle)
    with pytest.raises(StudioError, match="split leakage") as error:
        _compile(leaked_bundle, manifest_path=root / "manifest.json")
    assert error.value.code == "DF618"
    runner = _load_runner(_compile(leaked_bundle))
    with pytest.raises(ValueError, match="split leakage"):
        _load_splits(runner, root)
    with pytest.raises(StudioError, match="does not match the planned bundle"):
        _compile(bundle, readonly_view_dir=root)


def test_configurable_duration_preserves_the_model_window(mount_bundle):
    root, bundle = mount_bundle(((_wav(frames=480_001), "audio/wav"),), clip_bounds=(5, 10))
    plan = _compile(bundle, bundle_root=root, max_duration_ms=30_001)
    runner = _load_runner(plan)
    with runner["pin_bundle_root"](root) as pinned_root:
        train, _ = runner["load_bundle_splits"](pinned_root)
        row, = train
        assert len(runner["read_pcm"](pinned_root, row["asset"], row)) == 160


@pytest.mark.parametrize("frames, clip_bounds", [(480_001, None), (480_016, (0, 30_001))])
def test_compile_enforces_whisper_window_with_extended_source_limit(mount_bundle, frames, clip_bounds):
    root, bundle = mount_bundle(((_wav(frames=frames), "audio/wav"),), clip_bounds=clip_bounds)
    with pytest.raises(StudioError, match="clip at most 30 seconds") as error:
        _compile(bundle, bundle_root=root, max_duration_ms=30_001)
    assert error.value.code == "DF618"
    runner = _load_runner(_compile(bundle, max_duration_ms=30_001))
    with pytest.raises(ValueError, match="clip at most 30 seconds"):
        _load_splits(runner, root)


def test_compile_allows_exact_whisper_window_with_extended_source_limit(mount_bundle):
    root, bundle = mount_bundle(((_wav(frames=480_000), "audio/wav"),))
    _compile(bundle, bundle_root=root, max_duration_ms=30_001)


@pytest.mark.parametrize("missing", ["manifest_path", "readonly_view_dir", "bundle_root"])
def test_compile_rejects_missing_conflicting_bundle_paths(mount_bundle, tmp_path, missing):
    root, bundle = mount_bundle()
    options = {"manifest_path": root / "manifest.json", "readonly_view_dir": root, "bundle_root": root}
    options[missing] = tmp_path / "missing"
    with pytest.raises(StudioError, match="Conflicting audio STT bundle paths") as error:
        _compile(bundle, **options)
    assert error.value.code == "DF618"


def test_compile_rejects_conflicting_existing_manifests(mount_bundle):
    root, bundle = mount_bundle()
    root.chmod(0o700)
    alternate = root / "alternate.json"
    alternate.write_bytes((root / "manifest.json").read_bytes())
    with pytest.raises(StudioError, match="Conflicting audio STT bundle paths") as error:
        _compile(bundle, manifest_path=alternate, bundle_root=root)
    assert error.value.code == "DF618"


def test_compile_accepts_equivalent_bundle_path_options(mount_bundle, tmp_path, monkeypatch):
    root, bundle = mount_bundle()
    monkeypatch.chdir(tmp_path)
    plan = _compile(bundle, manifest_path=Path("view/manifest.json"), readonly_view_dir=root, bundle_root=root)
    assert plan.options["bundle_root"] == "view"
    assert plan.options["manifest_name"] == "manifest.json"
    assert plan.readonly_mount_dirs == (root,)


def test_runner_rejects_symlinked_root_before_loading_bundle(mount_bundle, tmp_path, monkeypatch):
    root, bundle = mount_bundle()
    runner = _load_runner(_compile(bundle, bundle_root=root))
    linked_root = tmp_path / "linked-view"
    linked_root.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("DATAFORGE_BUNDLE_ROOT", str(linked_root))
    monkeypatch.setitem(runner, "load_bundle_splits", lambda _: pytest.fail("Opened a symlinked bundle"))
    with pytest.raises(ValueError, match="Symlinked bundle root"):
        runner["main"]()


@pytest.mark.parametrize("kind", ["manifest", "shard", "wav", "directory"])
def test_runner_rejects_symlinked_bundle_entries(mount_bundle, tmp_path, kind):
    root, bundle = mount_bundle()
    runner = _load_runner(_compile(bundle, bundle_root=root))
    asset = root / bundle.assets[0].rel_path
    path = {
        "manifest": root / "manifest.json", "shard": root / bundle.shards[0].rel_path,
        "wav": asset, "directory": asset.parent,
    }[kind]
    target = tmp_path / "outside"
    path.parent.chmod(0o700)
    if kind == "directory":
        path.chmod(0o700)
    path.rename(target)
    path.symlink_to(target, target_is_directory=kind == "directory")
    try:
        with pytest.raises(ValueError, match="(?i)symlink"):
            _load_splits(runner, root)
    finally:
        path.unlink()
        target.rename(path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX descriptor pinning")
def test_runner_reads_from_pinned_root_after_rename(mount_bundle, tmp_path):
    root, bundle = mount_bundle()
    runner = _load_runner(_compile(bundle, bundle_root=root))
    moved = tmp_path / "moved"
    with runner["pin_bundle_root"](root) as pinned_root:
        root.chmod(0o700)
        try:
            root.rename(moved)
            try:
                train, val = runner["load_bundle_splits"](pinned_root)
                assert len(train) == len(val) == 1
            finally:
                moved.rename(root)
        finally:
            root.chmod(0o555)


@pytest.mark.skipif(os.name != "nt", reason="Requires Win32 file sharing")
def test_runner_pins_windows_ancestors_and_open_file(abstract_bundle, tmp_path):
    runner = _load_runner(_compile(abstract_bundle))
    ancestor = tmp_path / "ancestor"
    root = ancestor / "view"
    folder = root / "shards"
    folder.mkdir(parents=True)
    asset = folder / "sample.jsonl"
    asset.write_bytes(b"sample")

    with (
        runner["pin_bundle_root"](root) as pinned_root,
        runner["open_bundle_file"](pinned_root, "shards/sample.jsonl") as stream,
    ):
        assert os.fstat(stream.fileno()).st_size == 6
        assert stream.read() == b"sample"
        for path in (ancestor, root, folder, asset):
            with pytest.raises(PermissionError):
                path.rename(path.with_suffix(".moved"))

    for path in (asset, folder, root, ancestor):
        path.rename(path.with_suffix(".moved"))


@pytest.mark.parametrize("mode, preinstalled, leaves_mismatch", [
    ("colab_api", "0.21.0+cu118", False),
    ("notebook_fallback", None, False),
    ("colab_api", "0.21.0+cu118", True),
])
def test_colab_dependencies_align_torchvision(abstract_bundle, monkeypatch, mode, preinstalled, leaves_mismatch):
    plan = WhisperLoraRecipe().compile(
        bundle=abstract_bundle, capabilities=RecipeCapabilities(execution_mode=mode, allow_network=True),
        options=_OPTIONS,
    )
    runner = _load_runner(plan)
    pins = dict(spec.split("==") for spec in plan.options["requirements"])
    installed = {**pins, "torch": "2.6.0+cu124"}
    if preinstalled:
        installed["torchvision"] = preinstalled
    calls = []
    imports = []

    def install(command, *, check):
        assert check
        assert command[:5] == [sys.executable, "-m", "pip", "install", "--no-input"]
        calls.append(command[5:])
        if not leaves_mismatch:
            installed.update(spec.split("==") for spec in command[5:] if "==" in spec)

    monkeypatch.setitem(runner, "subprocess", SimpleNamespace(run=install))
    monkeypatch.setitem(runner, "version", installed.__getitem__)
    monkeypatch.setitem(runner, "importlib", SimpleNamespace(import_module=imports.append))
    if leaves_mismatch:
        with pytest.raises(RuntimeError) as error:
            runner["ensure_dependencies"]()
        assert str(error.value) == (
            "Incompatible CUDA builds for torch (2.6.0+cu124) and torchvision (0.21.0+cu118)"
        )
        assert imports == []
    else:
        assert runner["ensure_dependencies"]() == {**pins, "torch": "2.6.0+cu124", "torchvision": "0.21.0+cu124"}
        assert imports == ["torchvision"]
    assert calls == [[
        "--extra-index-url", "https://download.pytorch.org/whl/cu124",
        "torch==2.6.0+cu124", *plan.options["requirements"][1:], "torchvision==0.21.0+cu124",
    ]]


@pytest.mark.parametrize("torch_local, torchvision, import_error, expected_error", [
    ("+cu124", None, None, None),
    ("+cu124", "0.21.0+cu124", None, None),
    (
        "+cu118", "0.21.0+cu124", None,
        "Incompatible CUDA builds for torch (2.6.0+cu118) and torchvision (0.21.0+cu124)",
    ),
    (
        "+cu124", "0.21.0+cu124", "CUDA version mismatch",
        "torchvision failed to load alongside torch (2.6.0+cu124): CUDA version mismatch",
    ),
    ("+cu124", "0.26.0", None, "Whisper CUDA requires torchvision==0.21.0. Found 0.26.0"),
])
def test_offline_dependencies_check_torchvision_when_installed(
    abstract_bundle, monkeypatch, torch_local, torchvision, import_error, expected_error,
):
    plan = _compile(abstract_bundle)
    runner = _load_runner(plan)
    installed = dict(spec.split("==") for spec in plan.options["requirements"])
    installed["torch"] += torch_local
    if torchvision:
        installed["torchvision"] = torchvision
    imports = []

    def version(name):
        if name not in installed:
            raise runner["PackageNotFoundError"](name)
        return installed[name]

    def import_module(name):
        imports.append(name)
        if import_error:
            raise RuntimeError(import_error)
        return SimpleNamespace()

    monkeypatch.setitem(runner, "subprocess", SimpleNamespace(run=lambda *a, **kw: pytest.fail("Ran offline pip")))
    monkeypatch.setitem(runner, "version", version)
    monkeypatch.setitem(runner, "importlib", SimpleNamespace(import_module=import_module))
    if expected_error:
        with pytest.raises(RuntimeError) as error:
            runner["ensure_dependencies"]()
        assert str(error.value) == expected_error
        assert imports == (["torchvision"] if import_error else [])
    else:
        assert runner["ensure_dependencies"]() == installed
        assert imports == (["torchvision"] if torchvision else [])


def test_pro_config_overrides_are_applied_and_hash_bound(abstract_bundle):
    pro = ProTrainingConfig(
        lora_alpha=64, lora_dropout=0.1, target_modules=("k_proj", "out_proj"),
        gradient_accumulation_steps=8, gradient_checkpointing="standard", quantization_mode="8bit",
        warmup_ratio=0.1, seed=6, eval_split_ratio=0.2, eval_steps=10, early_stopping_patience=2,
    )
    plan = _compile(
        abstract_bundle, pro_config=pro, load_in_4bit=True, lora_alpha=16, task="translate", language="Ja",
    )
    config = _load_runner(plan)["CONFIG"]
    assert config["pro_config"] == pro.to_canonical_dict()
    assert config["lora_alpha"] == 64
    assert config["target_modules"] == ["k_proj", "out_proj"]
    assert config["load_in_8bit"] and not config["load_in_4bit"]
    assert "bitsandbytes==0.48.2" in config["requirements"]
    assert (config["language"], config["task"]) == ("ja", "translate")
    assert config["effective_settings_digest"] != _compile(abstract_bundle).options["effective_settings_digest"]
    preset = _compile(abstract_bundle, pro_config={"target_modules": "attention_mlp"})
    assert preset.options["target_modules"][-2:] == ["fc1", "fc2"]


@pytest.mark.parametrize("best_model_settings, eval_loss, checkpoint_weights, error", [
    ({"load_best_model_at_end": True}, 0.0, "adapter_model.safetensors", None),
    ({"early_stopping_patience": 2}, 0.0, "model.safetensors", None),
    ({"load_best_model_at_end": False}, 0.0, None, None),
    ({"load_best_model_at_end": True}, None, None, "requires a completed evaluation and best checkpoint"),
    ({"load_best_model_at_end": True}, float("nan"), "adapter_model.safetensors", "finite eval_loss"),
    ({"load_best_model_at_end": True}, 0.0, None, "missing non-empty safetensors adapter weights"),
    ({"load_best_model_at_end": True}, 0.0, "empty", "missing non-empty safetensors adapter weights"),
    ({"load_best_model_at_end": True}, 0.0, "incomplete", "missing required LoRA tensors"),
])
def test_one_update_forces_final_evaluation(
    mount_bundle, tmp_path, monkeypatch, best_model_settings, eval_loss, checkpoint_weights, error,
):
    root, bundle = mount_bundle()
    plan = _compile(bundle, bundle_root=root, pro_config={
        "eval_steps": 10, "eval_split_ratio": 0.2, **best_model_settings,
    })
    runner = _load_runner(plan)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAFORGE_BUNDLE_ROOT", str(root))
    monkeypatch.setitem(runner, "ensure_dependencies", dict)
    evaluations = []
    load_best = best_model_settings.get("load_best_model_at_end", True)
    key = "base_model.model.proj.lora_A.weight"
    model_weights = {key: 9.0}

    def safetensor(name, value):
        header = json.dumps({name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        return struct.pack("<Q", len(header)) + header + struct.pack("<f", value)

    def load_file(path, *, device):
        assert device == "cpu"
        raw = Path(path).read_bytes()
        (size,) = struct.unpack_from("<Q", raw)
        (name,) = json.loads(raw[8:8 + size])
        (weight,) = struct.unpack_from("<f", raw, 8 + size)
        return {name: weight}

    def set_weights(model, saved):
        assert saved == {key: 3.0}
        model_weights.update(saved)
        return SimpleNamespace(unexpected_keys=[])

    class TrainerCallback:
        def on_step_end(self, *args):
            pass

        def on_evaluate(self, *args):
            pass

    class EarlyStoppingCallback(TrainerCallback):
        def __init__(self, early_stopping_patience):
            assert early_stopping_patience == 2

    class OneUpdateTrainer:
        def __init__(self, args, train_dataset, eval_dataset, callbacks, **kwargs):
            assert args.load_best_model_at_end == load_best and args.eval_strategy == "steps"
            assert len(train_dataset) == len(eval_dataset) == 1
            self.args = args
            self.callbacks = callbacks
            self.state = SimpleNamespace(global_step=0, max_steps=1, best_metric=None, best_model_checkpoint=None)

        def train(self):
            self.state.global_step += 1
            assert self.state.global_step < self.args.eval_steps
            control = SimpleNamespace(should_evaluate=False, should_save=False)
            for callback in self.callbacks:
                callback.on_step_end(self.args, self.state, control)
            assert control.should_evaluate and control.should_save == load_best
            if eval_loss is not None:
                evaluations.append(self.state.global_step)
                for callback in self.callbacks:
                    callback.on_evaluate(self.args, self.state, control)
                if load_best:
                    checkpoint = Path(self.args.output_dir) / "checkpoint-1"
                    checkpoint.mkdir(parents=True)
                    self.state.best_metric = eval_loss
                    self.state.best_model_checkpoint = str(checkpoint)
                    (checkpoint / "adapter_config.json").write_text('{"peft_type":"LORA"}', encoding="utf-8")
                    if checkpoint_weights == "empty":
                        (checkpoint / "adapter_model.safetensors").touch()
                    elif checkpoint_weights == "incomplete":
                        (checkpoint / "adapter_model.safetensors").write_bytes(safetensor("other_tensor", 3.0))
                    elif checkpoint_weights:
                        (checkpoint / checkpoint_weights).write_bytes(safetensor(key, 3.0))
            return SimpleNamespace(training_loss=0.0)

    def save_adapter(path, *, safe_serialization):
        assert safe_serialization
        Path(path).mkdir()
        (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")
        (Path(path) / "adapter_model.safetensors").write_bytes(safetensor(key, model_weights[key]))

    model = SimpleNamespace(
        generation_config=SimpleNamespace(is_multilingual=False),
        config=SimpleNamespace(decoder_start_token_id=1, max_target_positions=448),
        save_pretrained=save_adapter,
    )
    processor = SimpleNamespace(save_pretrained=lambda path: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True, is_bf16_supported=lambda **kwargs: False,
    )))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=SimpleNamespace(from_list=list)))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        LoraConfig=SimpleNamespace, get_peft_model=lambda model, *args, **kwargs: model,
        prepare_model_for_kbit_training=None, get_peft_model_state_dict=lambda model, **kwargs: model_weights,
        set_peft_model_state_dict=set_weights,
    ))
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(load_file=load_file))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        BitsAndBytesConfig=None, EarlyStoppingCallback=EarlyStoppingCallback, Seq2SeqTrainer=OneUpdateTrainer,
        Seq2SeqTrainingArguments=SimpleNamespace, TrainerCallback=TrainerCallback, set_seed=lambda seed: None,
        WhisperForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *args, **kwargs: model),
        WhisperProcessor=SimpleNamespace(from_pretrained=lambda *args, **kwargs: processor),
    ))

    adapter = tmp_path / "dataforge_outputs" / _OPTIONS["output_name"] / "adapter"
    if error:
        with pytest.raises(RuntimeError, match=error):
            runner["main"]()
        assert not adapter.exists()
    else:
        runner["main"]()
        assert evaluations == [1]
        assert (adapter / "output_manifest.json").is_file()
        exported_weight = 3.0 if load_best else 9.0
        assert (adapter / "adapter_model.safetensors").read_bytes() == safetensor(key, exported_weight)


def test_runner_holdout_keeps_shared_lineage_together(abstract_bundle):
    runner = _load_runner(_compile(abstract_bundle))
    rows = [
        {"sample_id": "a", "identities": ["group:a", "id:a", "digest:a"]},
        {"sample_id": "b", "identities": ["group:b", "id:b", "digest:b", "digest:a"]},
        {"sample_id": "c", "identities": ["group:c", "id:c", "digest:c"]},
    ]
    train, val = runner["group_holdout"](rows, 0.2, 42)
    assert {frozenset(row["sample_id"] for row in split) for split in (train, val)} == {
        frozenset({"a", "b"}), frozenset({"c"}),
    }


@pytest.mark.parametrize("pro_config, message", [
    ({"packing": True}, "packing"),
    ({"gradient_checkpointing": "unsloth"}, "Unsloth"),
])
def test_rejects_unsupported_pro_config(abstract_bundle, pro_config, message):
    with pytest.raises(StudioError, match=message) as error:
        _compile(abstract_bundle, pro_config=pro_config)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("options, message", [
    ({"base_model": ""}, "base_model"),
    ({"output_name": "../outside"}, "output_name"),
    ({"output_name": "CON"}, "output_name"),
    ({"model_revision": "main"}, "model_revision"),
    ({"require_pinned_revision": True}, "revision is required"),
    ({"epochs": 21}, "epochs"),
    ({"lora_r": 12}, "lora_r"),
    ({"learning_rate": float("nan")}, "learning_rate"),
    ({"batch_size": True}, "batch_size"),
    ({"language": "ja\nvi"}, "language"),
    ({"whisper_task": "summarize"}, "transcribe or translate"),
    ({"load_in_4bit": True, "load_in_8bit": True}, "mutually exclusive"),
    ({"load_in_8bit": "yes"}, "load_in_8bit"),
    ({"max_duration_ms": None}, "max_duration_ms"),
])
def test_invalid_options_return_df618(abstract_bundle, options, message):
    with pytest.raises(StudioError, match=message) as error:
        _compile(abstract_bundle, **options)
    assert error.value.code == "DF618"


def test_output_manifest_round_trip_and_fail_closed(abstract_bundle, tmp_path):
    plan = _compile(abstract_bundle, model_revision=_REVISION)
    runner = _load_runner(plan)
    expected = {"expected_bundle_digest": plan.bundle_digest, "expected_plan_digest": plan.plan_digest}
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"test adapter bytes")

    with pytest.raises(StudioError, match="Missing required output manifest") as error:
        verify_whisper_output_manifest(tmp_path, **expected)
    assert error.value.code == "DF618"

    runner["write_output_manifest"](tmp_path, {"peft": "0.18.1"})
    result = verify_whisper_output_manifest(tmp_path, **expected)
    assert result == verify_output_manifest(tmp_path, plan.expected_outputs, **expected)
    assert result["verified"] and result["model_revision"] == _REVISION
    assert result["verified_files"][weights.name]["sha256"] == _digest(weights.read_bytes())
    for field in ("bundle_digest", "plan_digest"):
        with pytest.raises(StudioError, match=f"{field} mismatch") as error:
            verify_whisper_output_manifest(tmp_path, **{**expected, f"expected_{field}": _digest(b"wrong")})
        assert error.value.code == "DF618"

    weights.write_bytes(b"corrupt")
    with pytest.raises(StudioError, match="integrity mismatch") as error:
        verify_whisper_output_manifest(tmp_path, **expected)
    assert error.value.code == "DF618"
    weights.unlink()
    with pytest.raises(StudioError, match="missing file: adapter_model.safetensors") as error:
        verify_whisper_output_manifest(tmp_path, **expected)
    assert error.value.code == "DF618"

    manifest_path = tmp_path / "output_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"] = [item for item in manifest["files"] if item["rel_path"] != weights.name]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(StudioError, match="missing required output file: adapter_model.safetensors") as error:
        verify_whisper_output_manifest(tmp_path, **expected)
    assert error.value.code == "DF618"


def test_format_bundle_root_preserves_posix_remote_paths_on_windows() -> None:
    assert _format_bundle_root(PureWindowsPath("bundles\\mmb-1\\manifest.json"), "bundles/mmb-1", False) == "bundles/mmb-1"
    assert (
        _format_bundle_root(
            PureWindowsPath("\\workspace\\df\\bundles\\mmb-1\\manifest.json"),
            "/workspace/df/bundles/mmb-1",
            False,
        )
        == "/workspace/df/bundles/mmb-1"
    )
    assert _format_bundle_root(
        PureWindowsPath("C:\\Users\\dev\\bundle\\manifest.json"),
        "C:\\Users\\dev\\bundle",
        False,
    ) == "C:\\Users\\dev\\bundle"
    assert _format_bundle_root(
        PureWindowsPath("C:\\Users\\dev\\bundle\\manifest.json"),
        PureWindowsPath("C:\\Users\\dev\\bundle"),
        False,
    ) == "C:\\Users\\dev\\bundle"
    assert _format_bundle_root(
        PureWindowsPath("C:\\Users\\dev\\view\\manifest.json"),
        "/ignored",
        True,
    ) == "C:\\Users\\dev\\view"
