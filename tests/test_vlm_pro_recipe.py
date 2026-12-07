"""Compiler and generated-runtime coverage for the standalone VLM recipe."""

import ast
import json
import struct
import sys
import zlib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from dataforge_workbench.studio.bundles import (
    DecodeBudget,
    MultimodalBundleStore,
    MultimodalSample,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.recipes import (
    RecipeCapabilities,
    compute_plan_digest,
    verify_output_manifest,
)
from dataforge_workbench.studio.recipes_vlm import TrlVlmSftRecipe
from dataforge_workbench.studio.training_config import ProTrainingConfig


def _write_png(path, intensity):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", 16, 16, 8, 0, 0, 0, 0)
    scanlines = (b"\x00" + bytes([intensity]) * 16) * 16
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b"")
    )


@pytest.fixture
def bundle(tmp_path):
    with MultimodalBundleStore.for_workspace(tmp_path / "workspace") as store:
        images = []
        for name, intensity in (("sample", 0), ("val-a", 127), ("val-b", 255)):
            path = tmp_path / f"{name}.png"
            _write_png(path, intensity)
            asset = store.register_asset(path, media_type="image/png")
            images.append({"type": "image", "rel_path": f"images/{path.name}", "asset_digest": asset.asset_digest})
        samples = [
            MultimodalSample(
                sample_id=f"sample-{split}",
                split=split,
                split_group=f"group-{split}",
                messages=(
                    {"role": "user", "content": parts + [{"type": "text", "text": "Describe the images."}]},
                    {"role": "assistant", "content": "Grayscale squares."},
                ),
            )
            for split, parts in (("train", images[:1]), ("val", images[1:]))
        ]
        manifest = store.build_bundle(samples, modality="vlm")
        return manifest, store.materialize_readonly_view(manifest.bundle_id, tmp_path / "view")


@pytest.fixture
def compile_plan(bundle):
    manifest, root = bundle

    def compile_recipe(*, capabilities=None, notebook_destination=None, **options):
        return TrlVlmSftRecipe().compile(
            bundle=manifest,
            capabilities=capabilities or RecipeCapabilities(execution_mode="local"),
            options={
                "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
                "model_revision": "a" * 40,
                "output_name": "vlm",
                "readonly_view_dir": root,
                **options,
            },
            notebook_destination=notebook_destination,
        )

    return compile_recipe


def _script_namespace(plan):
    namespace = {"__name__": "generated_vlm_test"}
    exec(compile(ast.parse(plan.script_text), "<generated VLM script>", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("mode", ["local", "colab_api", "notebook_fallback", "ssh_remote"])
@pytest.mark.parametrize("family", ["vlm", "qwen_vl", "llama_vision", "gemma_vlm"])
def test_legacy_contract(compile_plan, bundle, tmp_path, mode, family):
    assert TrlVlmSftRecipe().supports("vlm_sft", family, mode)
    capabilities = RecipeCapabilities(execution_mode=mode, packages={"unsloth": "2026.1"})
    notebook = tmp_path / "notebooks" / "train.ipynb"
    plan = compile_plan(
        capabilities=capabilities, model_family=family, pro_config=None, notebook_destination=notebook,
    )
    previous_call = compile_plan(capabilities=capabilities, model_family=family)
    assert plan.recipe_id == "vlm.trl_sft.v1"
    assert plan.recipe_version == "1.0.0"
    assert plan.model_family == family
    assert plan.bundle_digest == bundle[0].bundle_digest
    assert plan.readonly_mount_dirs == (bundle[1],)
    assert plan.plan_digest == previous_call.plan_digest == compute_plan_digest(
        dataset_digest=plan.bundle_digest,
        model_revision=plan.model_revision,
        recipe_id=plan.recipe_id,
        recipe_version=plan.recipe_version,
        options=plan.options,
    )
    assert json.loads(notebook.read_text(encoding="utf-8")) == plan.notebook_dict
    assert plan.expected_outputs.required_files == ("adapter_config.json", "adapter_model.safetensors")
    assert plan.expected_outputs.optional_files == ("preprocessor_config.json", "tokenizer_config.json")
    assert plan.options["lora_alpha"] == plan.options["lora_r"] == 16
    assert not plan.allow_network
    script = _script_namespace(plan)
    assert script["CONFIG"] == plan.options
    assert script["CONFIG"]["use_unsloth"] is False
    assert script["CONFIG"]["trust_remote_code"] is False
    assert script["PLAN_DIGEST"] == plan.plan_digest


def test_reject_local_mlx(compile_plan):
    assert not TrlVlmSftRecipe().supports("vlm_sft", "vlm", "local_mlx")
    with pytest.raises(StudioError, match="Preview-only") as error:
        compile_plan(capabilities=RecipeCapabilities(execution_mode="local_mlx"))
    assert error.value.code == "DF618"


def test_config_round_trips_and_dependency_check_uses_pil(compile_plan, monkeypatch):
    plan = compile_plan(base_model="owner/find_spec(mod)")
    script = _script_namespace(plan)
    assert script["CONFIG"] == plan.options
    imports = []

    def find_spec(name):
        imports.append(name)
        return object()

    monkeypatch.setattr(script["importlib"].util, "find_spec", find_spec)
    script["ensure_dependencies"]()
    assert "PIL" in imports
    assert "pillow" not in imports


@pytest.mark.parametrize("bounds", [
    {"min_pixels": 255}, {"min_pixels": 2048, "max_pixels": 1024},
    {"max_pixels": DecodeBudget().max_image_pixels + 1}, {"max_pixels": "invalid"},
    {"min_pixels": 256.5},
])
def test_invalid_pixel_bounds(compile_plan, bounds):
    with pytest.raises(StudioError, match="pixels") as error:
        compile_plan(**bounds)
    assert error.value.code == "DF618"


@pytest.fixture
def model_stubs(monkeypatch):
    model = SimpleNamespace(config=SimpleNamespace())
    processor = SimpleNamespace(image_processor=SimpleNamespace(size={"shortest_edge": 1, "longest_edge": 2}))
    calls = {}

    def load_model(name, **kwargs):
        calls["transformers"] = (name, kwargs)
        return model

    def load_processor(name, **kwargs):
        calls["processor"] = (name, kwargs)
        return processor

    def load_unsloth(name, **kwargs):
        calls["unsloth"] = (name, kwargs)
        return model, processor

    transformers = ModuleType("transformers")
    transformers.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=load_model)
    transformers.AutoProcessor = SimpleNamespace(from_pretrained=load_processor)
    transformers.BitsAndBytesConfig = dict
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        bfloat16=object(),
        float16=object(),
    )
    fast_vision = SimpleNamespace(from_pretrained=load_unsloth)
    return SimpleNamespace(model=model, processor=processor, calls=calls, torch=torch, fast_vision=fast_vision)


@pytest.mark.parametrize("use_unsloth", [False, True])
def test_model_loading_enforces_safetensors_and_pixel_bounds(compile_plan, model_stubs, use_unsloth):
    capabilities = RecipeCapabilities(
        execution_mode="local", allow_unsloth_lgpl=use_unsloth, packages={"unsloth": "2026.1"},
    )
    plan = compile_plan(
        capabilities=capabilities, min_pixels=512, max_pixels=4096, trust_remote_code=True, use_safetensors=False,
        pro_config={"quantization_mode": "8bit"},
    )
    script = _script_namespace(plan)
    assert script["CONFIG"]["use_safetensors"] is True
    assert script["CONFIG"]["use_unsloth"] is use_unsloth
    stubs = model_stubs
    model, processor = script["_load_model_and_processor"](stubs.torch, stubs.fast_vision if use_unsloth else None)
    assert model is stubs.model
    assert processor is stubs.processor
    name, kwargs = stubs.calls["unsloth" if use_unsloth else "transformers"]
    assert name == plan.options["base_model"]
    assert kwargs["revision"] == plan.model_revision
    assert kwargs["use_safetensors"] is True
    assert kwargs["trust_remote_code"] is False
    assert processor.image_processor.min_pixels == 512
    assert processor.image_processor.max_pixels == 4096
    assert processor.image_processor.size == {"shortest_edge": 512, "longest_edge": 4096}
    if use_unsloth:
        assert kwargs["load_in_8bit"] is True
        assert kwargs["load_in_4bit"] is False
    else:
        assert stubs.calls["processor"][1] == {
            "revision": plan.model_revision, "min_pixels": 512, "max_pixels": 4096,
            "trust_remote_code": False, "use_safetensors": True,
        }
        assert kwargs["quantization_config"] == {"load_in_4bit": False, "load_in_8bit": True}


def test_unsloth_loader_without_safetensors_fails_closed(compile_plan, model_stubs):
    def unsafe_loader(name, *, trust_remote_code):
        pytest.fail("Unsloth loader ran without a safetensors guarantee")

    script = _script_namespace(compile_plan())
    with pytest.raises(RuntimeError, match="cannot enforce use_safetensors"):
        script["_load_model_and_processor"](model_stubs.torch, SimpleNamespace(from_pretrained=unsafe_loader))


@pytest.mark.parametrize("use_unsloth", [False, True])
def test_reject_local_peft_checkpoint_before_loading(compile_plan, model_stubs, tmp_path, use_unsloth):
    checkpoint = tmp_path / "adapter"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "adapter_model.bin").touch()
    script = _script_namespace(compile_plan(base_model=str(checkpoint)))
    with pytest.raises(ValueError, match="adapter_config.json"):
        script["_load_model_and_processor"](
            model_stubs.torch, model_stubs.fast_vision if use_unsloth else None,
        )
    assert model_stubs.calls == {}


@pytest.mark.parametrize("weights", ["missing", "invalid", "single", "sharded", "missing_shard"])
def test_local_bin_requires_valid_safetensors(compile_plan, model_stubs, tmp_path, weights):
    pytest.importorskip("safetensors")
    bin_dir = tmp_path / "weights" if weights == "missing" else tmp_path
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "pytorch_model.bin").touch()
    safe_file = tmp_path / "model.safetensors"
    if weights == "invalid":
        safe_file.write_bytes(b"not safetensors")
    if weights in {"sharded", "missing_shard"}:
        safe_file = tmp_path / "model-00001-of-00001.safetensors"
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": safe_file.name}}), encoding="utf-8",
        )
    if weights in {"single", "sharded"}:
        pytest.importorskip("numpy")
        header = b'{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
        header += b" " * (-len(header) % 8)
        safe_file.write_bytes(struct.pack("<Q", len(header)) + header + b"\x01")
    script = _script_namespace(compile_plan(base_model=str(tmp_path)))
    if weights in {"single", "sharded"}:
        script["_load_model_and_processor"](model_stubs.torch)
        assert model_stubs.calls["transformers"][1]["use_safetensors"] is True
    else:
        with pytest.raises(ValueError, match=r"\.bin files without valid \.safetensors"):
            script["_load_model_and_processor"](model_stubs.torch)
        assert model_stubs.calls == {}


def test_fixed_vision_tiles_keep_native_geometry(compile_plan):
    script = _script_namespace(compile_plan(min_pixels=256, max_pixels=4096))
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(size={"height": 64, "width": 64}, max_image_tiles=4, do_pan_and_scan=True),
    )
    script["_configure_pixels"](processor)
    assert processor.image_processor.size == {"height": 64, "width": 64}
    assert processor.image_processor.max_image_tiles == 4
    assert processor.image_processor.do_pan_and_scan is False
    script["CONFIG"]["max_pixels"] = 4095
    with pytest.raises(ValueError, match="fixed tile resolution"):
        script["_configure_pixels"](processor)


@pytest.mark.parametrize("consent,installed", [(False, False), (False, True), (True, False), (True, True)])
def test_unsloth_checkpointing_requires_consent_and_package(compile_plan, model_stubs, consent, installed):
    capabilities = RecipeCapabilities(
        execution_mode="local", allow_unsloth_lgpl=consent,
        packages={"unsloth": "2026.1" if installed else None},
    )
    baseline = compile_plan(capabilities=capabilities)
    assert baseline.options["use_unsloth"] is (consent and installed)
    config = ProTrainingConfig(gradient_checkpointing="unsloth")
    if consent and installed:
        script = _script_namespace(compile_plan(capabilities=capabilities, pro_config=config))
        script["_load_model_and_processor"](model_stubs.torch, model_stubs.fast_vision)
        assert model_stubs.calls["unsloth"][1]["use_gradient_checkpointing"] == "unsloth"
        assert script["_sft_kwargs"](Path("checkpoints"), False)["gradient_checkpointing"] is False
    else:
        with pytest.raises(StudioError, match="active Unsloth runtime") as error:
            compile_plan(capabilities=capabilities, pro_config=config)
        assert error.value.code == "DF618"


def test_vlm_rejects_packing(compile_plan):
    with pytest.raises(StudioError, match="packing") as error:
        compile_plan(pro_config={"packing": True})
    assert error.value.code == "DF618"


def test_pro_overrides_reach_lora_training_and_eval(compile_plan):
    training = {
        "gradient_accumulation_steps": 4, "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1, "weight_decay": 0.05, "max_grad_norm": 1.5,
        "seed": 11, "optim": "adamw_torch", "neftune_noise_alpha": 2.0,
    }
    config = ProTrainingConfig(
        lora_alpha=48, lora_dropout=0.1, target_modules=("q_proj", "v_proj"),
        quantization_mode="none", gradient_checkpointing="standard", packing=False,
        eval_split_ratio=0.25, eval_steps=5, early_stopping_patience=2, load_best_model_at_end=True,
        **training,
    )
    plan = compile_plan(pro_config=config, load_in_4bit=True)
    script = _script_namespace(plan)
    assert config.to_canonical_dict().items() <= script["CONFIG"].items()
    assert script["CONFIG"]["load_in_4bit"] is False
    assert script["_lora_kwargs"]() == {
        "r": 16, "lora_alpha": 48, "lora_dropout": 0.1, "target_modules": ["q_proj", "v_proj"],
    }
    args = script["_sft_kwargs"](Path("checkpoints"), True)
    assert training.items() <= args.items()
    assert args["gradient_checkpointing"] is True
    assert args["eval_strategy"] == args["save_strategy"] == "steps"
    assert args["eval_steps"] == args["save_steps"] == 5
    assert args["per_device_eval_batch_size"] == script["CONFIG"]["batch_size"] == 1
    assert args["load_best_model_at_end"] is True
    with_legacy = compile_plan(pro_config=config, lora_alpha=32)
    assert _script_namespace(with_legacy)["CONFIG"]["lora_alpha"] == with_legacy.options["lora_alpha"] == 48
    assert with_legacy.plan_digest == plan.plan_digest
    legacy = compile_plan(lora_alpha=32)
    assert _script_namespace(legacy)["CONFIG"]["lora_alpha"] == legacy.options["lora_alpha"] == 32
    assert legacy.plan_digest != compile_plan().plan_digest
    assert compile_plan(pro_config=config, lora_alpha=None).plan_digest == plan.plan_digest
    assert plan.plan_digest != compile_plan().plan_digest


@pytest.fixture
def tracked_pillow(monkeypatch):
    image_module = pytest.importorskip("PIL.Image")
    open_image = image_module.open
    tracked = SimpleNamespace(sources=[], converted=[], decode_attempts=0)

    def track_source(*args, **kwargs):
        image = open_image(*args, **kwargs)
        tracked.sources.append(image)
        convert = image.convert

        def track_convert(mode):
            tracked.decode_attempts += 1
            rgb = convert(mode)
            tracked.converted.append(rgb)
            return rgb

        monkeypatch.setattr(image, "convert", track_convert)
        return image

    monkeypatch.setattr(image_module, "open", track_source)
    return tracked


def _assert_images_closed(images):
    for image in images:
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))


@pytest.mark.parametrize("limit,match", [
    ({"max_pixels": 255}, "max_pixels"),
    ({"max_total_image_bytes": 1023}, "max_total_image_bytes"),
    ({"max_images_per_sample": 0}, "max_images_per_sample"),
])
def test_loader_rejects_oversized_samples_before_decode(compile_plan, bundle, tracked_pillow, limit, match):
    script = _script_namespace(compile_plan())
    script["CONFIG"].update(limit)
    with pytest.raises(ValueError, match=match):
        script["_load_bundle_splits"](bundle[1])
    assert tracked_pillow.decode_attempts == 0
    _assert_images_closed(tracked_pillow.sources)


@pytest.mark.parametrize("limit,match,opened", [
    ({"max_total_image_bytes": 2047}, "max_total_image_bytes", 2),
    ({"max_images_per_batch": 1}, "max_images_per_batch", 1),
])
def test_lazy_batch_enforces_aggregate_budget_and_closes_decoded_images(
    compile_plan, bundle, tracked_pillow, limit, match, opened,
):
    script = _script_namespace(compile_plan())
    _, train, val = script["_load_bundle_splits"](bundle[1])
    assert tracked_pillow.decode_attempts == 0
    _assert_images_closed(tracked_pillow.sources)
    tracked_pillow.sources.clear()
    rows = train + [{"messages": val[0]["messages"], "images": val[0]["images"][:1]}]
    bounded = script["_bounded_collator"](bundle[1], lambda _: pytest.fail("Batch exceeded its budget"))
    script["CONFIG"].update(limit)
    with pytest.raises(ValueError, match=match):
        bounded(rows)
    assert len(tracked_pillow.sources) == opened
    assert tracked_pillow.decode_attempts == len(tracked_pillow.converted) == 1
    _assert_images_closed(tracked_pillow.sources + tracked_pillow.converted)


def test_collator_closes_images_when_collation_raises(compile_plan, bundle, tracked_pillow):
    script = _script_namespace(compile_plan())
    rows = [{"messages": [], "images": ["images/val-a.png", "images/val-b.png"]}]

    def fail(batch):
        assert [image.mode for image in batch[0]["images"]] == ["RGB", "RGB"]
        _assert_images_closed(tracked_pillow.sources)
        raise RuntimeError("collation failed")

    with pytest.raises(RuntimeError, match="collation failed"):
        script["_bounded_collator"](bundle[1], fail)(rows)
    assert len(tracked_pillow.converted) == 2
    _assert_images_closed(tracked_pillow.converted)


def test_holdout_keeps_split_groups_and_shared_assets_together(compile_plan, tmp_path):
    pytest.importorskip("PIL.Image")
    script = _script_namespace(compile_plan(pro_config={"eval_split_ratio": 0.25, "seed": 12}))
    _write_png(tmp_path / "image.png", 0)
    rows = [
        {"sample_id": "reference", "split_group": "one", "asset_refs": [
            {"asset_digest": "child-one", "rel_path": "ref.png"},
            {"asset_digest": "extra", "rel_path": "extra.png"},
        ]},
        {"sample_id": "image", "split_group": "two", "messages": [
            {"role": "user", "content": [{"type": "image", "rel_path": "image.png", "asset_digest": "child-two"}]},
        ]},
        {"sample_id": "group-mate", "split_group": "two"},
        {"sample_id": "shared-ref", "split_group": "three", "asset_refs": [{"asset_digest": "extra"}]},
        {"sample_id": "independent", "split_group": "four"},
    ]
    (tmp_path / "manifest.json").write_text(json.dumps({
        "bundle_digest": script["CONFIG"]["bundle_digest"],
        "shards": [{"rel_path": "rows.jsonl"}],
        "assets": [
            {"rel_path": "ref.png", "asset_digest": "child-one", "parent_digest": "intermediate"},
            {"rel_path": "image.png", "asset_digest": "child-two", "parent_digest": "ancestor"},
        ],
        "asset_refs": [
            {"asset_digest": "intermediate", "parent_digest": "ancestor"},
            {"asset_digest": "ancestor"},
        ],
    }), encoding="utf-8")
    shard = tmp_path / "rows.jsonl"

    def write_rows(items):
        shard.write_text("\n".join(
            json.dumps({"messages": [{"role": "user", "content": "Describe."}], **row}) for row in items
        ), encoding="utf-8")

    write_rows(rows)
    manifest, train, val = script["_load_bundle_splits"](tmp_path)
    actual = {frozenset(row["sample_id"] for row in split) for split in (train, val)}
    assert actual == {
        frozenset({"reference", "image", "group-mate", "shared-ref"}), frozenset({"independent"}),
    }
    assert (manifest, train, val) == script["_load_bundle_splits"](tmp_path)
    write_rows(rows[:-1])
    with pytest.raises(ValueError, match="two independent training groups"):
        script["_load_bundle_splits"](tmp_path)


@pytest.mark.parametrize(("lineage_source", "independent"), [
    ("lineage_roots", False),
    ("lineage_roots", True),
    ("parent_lineage_roots", True),
    ("bundle_store", True),
    ("missing_store_ancestor", False),
    ("store_without_get_asset", False),
    ("workspace_dir", True),
    ("portable", False),
    ("unrelated_workspace", False),
])
def test_holdout_with_missing_manifest_ancestors(tmp_path, lineage_source, independent):
    image_module = pytest.importorskip("PIL.Image")
    workspace = tmp_path / "workspace"
    with MultimodalBundleStore.for_workspace(workspace) as store:
        def register(name, image, parent=None):
            path = tmp_path / f"{name}.png"
            image.save(path)
            return store.register_asset(
                path, media_type="image/png", parent_digest=parent.asset_digest if parent else None,
            )

        image = image_module.linear_gradient("L").resize((24, 32))
        original = register("original", image)
        crop = image.crop((0, 0, 16, 24))
        intermediate = register("crop", crop, original)
        rotated = register("rotated", crop.rotate(90, expand=True), intermediate)
        resized = register("resized", image.resize((8, 8)), original)
        sample_assets = {"rotated": rotated, "resized": resized}
        if independent:
            sample_assets["independent"] = register("independent", image_module.new("L", (16, 16), 255))
        samples = [
            MultimodalSample(
                sample_id=name,
                split="train",
                split_group=name,
                messages=(
                    {"role": "user", "content": [{
                        "type": "image", "rel_path": f"images/{name}.png", "asset_digest": asset.asset_digest,
                    }]},
                    {"role": "assistant", "content": "A grayscale image."},
                ),
            )
            for name, asset in sample_assets.items()
        ]
        bundle = store.build_bundle(samples, modality="vlm")
        view = store.materialize_readonly_view(bundle.bundle_id, tmp_path / "view")
        stored_assets = {asset.asset_digest: asset.parent_digest for asset in bundle.assets}
        assert stored_assets[rotated.asset_digest] == intermediate.asset_digest
        assert stored_assets[resized.asset_digest] == original.asset_digest
        assert not {original.asset_digest, intermediate.asset_digest} & stored_assets.keys()

        options = {
            "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "output_name": "vlm",
            "readonly_view_dir": view,
            "pro_config": {"eval_split_ratio": 0.25},
        }
        roots = {digest: store.resolve_root_lineage(digest) for digest in stored_assets}
        assert roots[rotated.asset_digest] == roots[resized.asset_digest] == original.asset_digest
        if lineage_source == "lineage_roots":
            options["lineage_roots"] = roots
        elif lineage_source == "parent_lineage_roots":
            roots = {intermediate.asset_digest: original.asset_digest, original.asset_digest: original.asset_digest}
            options["lineage_roots"] = roots
        elif lineage_source == "bundle_store":
            options["bundle_store"] = store
        elif lineage_source == "missing_store_ancestor":
            with store.state_repo.transaction() as connection:
                connection.execute(
                    "DELETE FROM multimodal_assets WHERE asset_digest = ?", (intermediate.asset_digest,),
                )
            assert store.get_asset(intermediate.asset_digest) is None
            assert store.resolve_root_lineage(rotated.asset_digest) == intermediate.asset_digest
            options["bundle_store"] = store
        elif lineage_source == "store_without_get_asset":
            options["bundle_store"] = SimpleNamespace(resolve_root_lineage=store.resolve_root_lineage)
        elif lineage_source == "workspace_dir":
            options["workspace_dir"] = workspace
        elif lineage_source == "unrelated_workspace":
            options["workspace_dir"] = tmp_path / "unrelated-workspace"
        plan = TrlVlmSftRecipe().compile(
            bundle=bundle, capabilities=RecipeCapabilities(execution_mode="local"), options=options,
        )

    script = _script_namespace(plan)
    if lineage_source in {
        "portable", "unrelated_workspace", "missing_store_ancestor", "store_without_get_asset",
    }:
        with pytest.raises(ValueError) as error:
            script["_load_bundle_splits"](view)
        assert str(error.value) == (
            "Cannot auto-split validation holdout safely: intermediate parent_digest lineage is absent from "
            "portable manifest; provide an explicit validation split or resolved lineage_roots"
        )
        if lineage_source == "missing_store_ancestor":
            assert script["CONFIG"]["lineage_roots"] == {resized.asset_digest: original.asset_digest}
        elif lineage_source == "store_without_get_asset":
            assert script["CONFIG"]["lineage_roots"] == {}
        return

    assert script["CONFIG"]["lineage_roots"] == roots
    if independent:
        _, train, val = script["_load_bundle_splits"](view)
        assert {frozenset(row["sample_id"] for row in split) for split in (train, val)} == {
            frozenset({"rotated", "resized"}), frozenset({"independent"}),
        }
    else:
        with pytest.raises(ValueError, match="at least two independent training groups"):
            script["_load_bundle_splits"](view)


def test_training_collates_multi_image_eval_and_masks_image_tokens(
    compile_plan, tracked_pillow, model_stubs, monkeypatch, tmp_path,
):
    plan = compile_plan(pro_config={"eval_split_ratio": 0.25, "eval_steps": 5, "early_stopping_patience": 2})
    script = _script_namespace(plan)
    script["ensure_dependencies"] = lambda: None
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", model_stubs.torch)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=dict))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=SimpleNamespace(from_list=tuple)))
    transformers = sys.modules["transformers"]
    transformers.EarlyStoppingCallback = dict
    transformers.set_seed = lambda _: None
    image_token = 128256
    model_stubs.model.config.image_token_index = image_token

    class Tokens:
        def __init__(self, values):
            self.values = values
            self.shape = (1, len(values))

        def __eq__(self, token):
            return [value == token for value in self.values]

        def masked_fill(self, mask, fill):
            return Tokens([fill if masked else value for value, masked in zip(self.values, mask)])

    def collate(batch):
        assert len(batch) == 1
        assert batch[0]["messages"][0]["content"][:2] == [{"type": "image"}, {"type": "image"}]
        images = batch[0]["images"]
        assert [image.mode for image in images] == ["RGB", "RGB"]
        assert [image.getpixel((0, 0)) for image in images] == [(127, 127, 127), (255, 255, 255)]
        _assert_images_closed(tracked_pillow.sources)
        tokens = Tokens([1, image_token, image_token, 9])
        return {"input_ids": tokens, "labels": tokens}

    def check_trainer(**kwargs):
        train, val = kwargs["train_dataset"], kwargs["eval_dataset"]
        assert isinstance(train, tuple) and isinstance(val, tuple)
        assert train[0]["sample_id"] == "sample-train"
        assert val[0]["sample_id"] == "sample-val"
        assert train[0]["images"] == ["images/sample.png"]
        assert val[0]["images"] == ["images/val-a.png", "images/val-b.png"]
        assert kwargs["callbacks"] == [{"early_stopping_patience": 2}]
        assert kwargs["args"]["load_best_model_at_end"] is True
        batch_size = kwargs["args"]["per_device_eval_batch_size"]
        assert batch_size == script["CONFIG"]["batch_size"] == 1
        assert tracked_pillow.decode_attempts == 0
        script["CONFIG"]["max_total_image_bytes"] = 2 * 16 * 16 * 4
        batch = kwargs["data_collator"](val[:batch_size])
        assert batch["input_ids"].values == [1, image_token, image_token, 9]
        assert batch["labels"].values == [1, -100, -100, 9]
        assert len(tracked_pillow.converted) == 2
        _assert_images_closed(tracked_pillow.converted)
        return SimpleNamespace(train=lambda: None, save_model=lambda _: None)

    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(SFTConfig=dict, SFTTrainer=check_trainer))
    monkeypatch.setitem(sys.modules, "trl.trainer.sft_trainer", SimpleNamespace(
        DataCollatorForVisionLanguageModeling=lambda **_: collate,
    ))
    model_stubs.processor.save_pretrained = lambda _: None
    script["main"]()


def test_generated_manifest_verifies_with_existing_contract(compile_plan, bundle, tmp_path):
    plan = compile_plan()
    for name in plan.expected_outputs.required_files:
        (tmp_path / name).write_bytes(name.encode())
    _script_namespace(plan)["_write_output_manifest"](tmp_path, bundle[0].to_dict(), plan.model_revision)
    assert verify_output_manifest(
        tmp_path, plan.expected_outputs, expected_bundle_digest=plan.bundle_digest,
        expected_plan_digest=plan.plan_digest,
    )["verified"]
