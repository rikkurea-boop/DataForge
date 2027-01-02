"""Offline regression gates for the v0.6 training and desktop contracts."""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib
import json
import re
import shlex
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.desktop import protocol
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.security import paths as security_paths
from dataforge_workbench.studio import recipe_io, recipes, recipes_vlm
from dataforge_workbench.studio.bundles import BUNDLE_SCHEMA_VERSION, MultimodalBundleManifest
from dataforge_workbench.studio.finetune import (
    FinetuneJobConfig,
    render_unsloth_training_script,
    write_unsloth_notebook,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.recipes import RecipeCapabilities
from dataforge_workbench.studio.recipes_whisper import WhisperLoraRecipe
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.training_config import (
    compute_effective_settings_digest,
    parse_pro_training_config,
    validate_pro_config_for_target,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/dataforge_workbench"
RUST = ROOT / "apps/desktop/src-tauri/src"

# Frozen from the v0.5.0 Live IPC catalog at 8aa34da. Run without Git history.
LEGACY_RPC = frozenset({
    "health.ping",
    "workspace.check", "workspace.init",
    "source.ingest_file", "source.url.inspect", "source.url.ingest", "profile.list",
    "job.submit", "job.list_recent", "job.status", "job.cancel", "job.resume", "job.retry",
    "dataset.list", "dataset.search_names", "dataset.get", "dataset.rename", "dataset.page",
    "review.list", "review.get", "review.accept", "review.reject", "review.edit",
    "search.query", "export.prepare", "export.run",
    "diagnostics.status", "diagnostics.doctor", "diagnostics.verify", "diagnostics.fix_safe",
    "plugin.list", "plugin.developer_mode.set", "plugin.invoke", "plugin.repository.inspect",
    "plugin.repository.install", "plugin.capability.install", "plugin.install.status",
    "capability.path.set", "plugin.trust_revision", "plugin.set_enabled", "plugin.remove",
    "studio.overview", "studio.colab.status", "studio.colab.configure", "studio.colab.login",
    "studio.colab.specs", "studio.colab.exec_cell", "studio.colab.disconnect", "studio.notebook.export",
    "studio.local.probe", "studio.dataset.import_pairs", "studio.pairs.list", "studio.pairs.add",
    "studio.pairs.delete", "studio.pairs.from_dataset", "studio.pairs.export_preference",
    "studio.eval.diff_runs", "studio.eval.run_rubric", "studio.eval.results.list",
    "studio.recipes.list", "studio.bundles.list", "studio.bundles.get",
    "studio.bundles.register_asset", "studio.bundles.build", "studio.vlm.finetune.launch",
    "studio.finetune.launch", "studio.steering.extract", "studio.steering.compare",
    "studio.adapter.compare", "studio.model.export", "studio.weights.inspect", "studio.weights.edit",
    "studio.weights.stream_bake", "studio.vector.inspect", "studio.vector.edit",
    "studio.runs.list", "studio.runs.cancel", "studio.hf.status", "studio.hf.auth", "studio.hf.search",
    "studio.hf.pull", "studio.hf.push", "studio.ssh.configure", "studio.ssh.probe",
    "secrets.status", "secrets.set", "secrets.delete",
})
NEW_RPC = frozenset({
    "studio.estimate_vram", "studio.export_training_preset",
    "studio.import_training_preset", "studio.whisper.finetune.launch",
    "studio.kaggle.configure", "studio.kaggle.probe",
    "studio.kaggle.poll_run", "studio.kaggle.reattach_run",
    "studio.colab.download_file",
    "benchmark.lora_merge", "benchmark.mlx_eval", "benchmark.moe_cache_eval",
    "benchmark.pareto_eval", "benchmark.quant_plan", "benchmark.settings_finder",
    "labs.invoke", "labs.list", "pro.multiworker.status", "pro.sandbox.audit_list",
    "pro.sandbox.exec", "pro.sandbox.policy_get",
})
MCP_TOOLS = [
    "dataforge_status", "dataforge_workspace", "dataforge_ui", "dataforge_source", "dataforge_job",
    "dataforge_dataset", "dataforge_review", "dataforge_search", "dataforge_export",
    "dataforge_diagnostics", "dataforge_studio", "dataforge_eval", "dataforge_hub",
    "dataforge_labs", "dataforge_pro", "dataforge_schema", "dataforge_rpc",
]


# These v0.5.0 imports are deferred until the optional worker runs.
LEGACY_WORKER_IMPORTS = {
    "documents/docling.py": {
        ("parse", "docling.datamodel.base_models", "InputFormat"),
        ("parse", "docling.datamodel.pipeline_options", "PdfPipelineOptions"),
        ("parse", "docling.document_converter", "DocumentConverter"),
        ("parse", "docling.document_converter", "PdfFormatOption"),
        ("parse", "docling.document_converter", "PowerpointFormatOption"),
        ("parse", "docling.document_converter", "WordFormatOption"),
    },
    "documents/unstructured.py": {("parse", "unstructured.partition.auto", "partition")},
    "media/asr.py": {("__init__", "faster_whisper", "WhisperModel")},
    "plugins/package_worker.py": {
        ("run", "<dynamic>", None),
        ("run", "pip._internal.cli.main", "main"),
    },
    "plugins/runtime.py": {("serve_python", "<dynamic>", None)},
    "teachers/nllb.py": {
        ("_load_runtime", "transformers", "AutoModelForSeq2SeqLM"),
        ("_load_runtime", "transformers", "AutoTokenizer"),
        ("_load_runtime", "torch", None),
    },
}

# The sidecar can use NumPy for weight streaming when the optional runtime has it.
OPTIONAL_LAZY_IMPORTS = {
    "desktop/labs_pro_handlers.py": {("_module_exports", "<dynamic>", None)},
    "studio/weights_streaming.py": {("_try_import_numpy", "numpy", None)},
    "converter/backends/dense_to_moe.py": {
        ("_execute_ffn_split", "safetensors.torch", "load_file"),
        ("_execute_ffn_split", "safetensors.torch", "save_file"),
        ("_execute_ffn_split", "torch", None),
        ("_partition_neurons", "torch", None),
    },
    "converter/backends/diffusion.py": {
        ("_execute_conversion", "diffusers", None),
        ("_execute_conversion", "safetensors", "safe_open"),
        ("_execute_conversion", "safetensors.torch", "save_file"),
        ("_execute_conversion", "torch", None),
    },
    "converter/backends/gpu_quant.py": {
        ("_build_torchao_spec", "torchao.quantization", None),
        ("convert", "bitsandbytes", None),
        ("convert", "torch", None),
        ("convert", "torchao", None),
        ("convert", "torchao.quantization", "quantize_"),
        ("convert", "transformers", None),
    },
    "converter/backends/lora_merge.py": {
        ("convert", "peft", "PeftModel"),
        ("convert", "torch", None),
        ("convert", "transformers", None),
    },
    "converter/backends/onnx_coreml.py": {
        ("_execute_coreml", "coremltools", None),
        ("_execute_coreml", "coremltools.optimize.coreml", None),
        ("_execute_coreml", "torch", None),
        ("_execute_coreml", "transformers", None),
        ("_execute_onnx", "onnxruntime.quantization", "QuantType"),
        ("_execute_onnx", "onnxruntime.quantization", "quantize_dynamic"),
    },
}


def _static_string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _static_string(node.left), _static_string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _imported_names(node, dynamic_loaders):
    if isinstance(node, ast.Import):
        return [(alias.name, None) for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0:
        return [(node.module, alias.name) for alias in node.names]
    if (
        isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
        and ast.unparse(node.func) in dynamic_loaders
    ):
        name = node.args[0] if node.args else next(
            (keyword.value for keyword in node.keywords if keyword.arg == "name"), None,
        )
        module = _static_string(name)
        if module and not module.startswith("."):
            return [(module, None)]
        return [("<dynamic>", None)]
    return []


def _imports(tree):
    nodes = list(ast.walk(tree))
    loader_names = {"importlib": "import_module", "builtins": "__import__"}
    dynamic_loaders = {"__import__", "importlib.import_module", "builtins.__import__"}
    for node in nodes:
        if isinstance(node, ast.Import):
            dynamic_loaders.update(
                f"{alias.asname or alias.name}.{loader_names[alias.name]}"
                for alias in node.names if alias.name in loader_names
            )
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in loader_names:
            dynamic_loaders.update(
                alias.asname or alias.name
                for alias in node.names if alias.name == loader_names[node.module]
            )
    for node in nodes:
        for module, symbol in _imported_names(node, dynamic_loaders):
            yield node, module, symbol


def test_dataforge_imports_only_stdlib():
    # Generated runners have their own dependency checks.
    files = sorted(SOURCE.rglob("*.py"))
    assert files
    violations = []
    for path in files:
        relative_path = path.relative_to(SOURCE).as_posix()
        tree = ast.parse(path.read_bytes(), filename=str(path))
        allowed = LEGACY_WORKER_IMPORTS.get(relative_path, set()) | OPTIONAL_LAZY_IMPORTS.get(relative_path, set())
        function_scopes = {
            node: function.name
            for function in ast.walk(tree)
            if allowed and isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
            for statement in function.body
            for node in ast.walk(statement)
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Call))
        }
        for node, module, symbol in _imports(tree):
            root = module.split(".", 1)[0]
            if root == "dataforge_workbench" or root in sys.stdlib_module_names:
                continue
            entry = (function_scopes.get(node), module, symbol)
            if entry in allowed and (symbol is not None or isinstance(node, ast.Call)):
                allowed.remove(entry)
            else:
                violations.append(f"{relative_path}:{node.lineno}: {module} {symbol or ''}".rstrip())
    assert not violations, "\n".join(sorted(violations))


def _rust_catalog(filename, name, entry_pattern):
    source = (RUST / filename).read_text(encoding="utf-8")
    catalog = re.search(rf"\bconst {name}\s*:[^\n]+?=\s*&\[(.*?)^\];", source, re.MULTILINE | re.DOTALL)
    assert catalog is not None, name
    return re.findall(entry_pattern, catalog[1], re.MULTILINE)


def test_live_ipc_preserves_all_legacy_methods_and_adds_studio_labs_pro_and_benchmarks():
    live = _rust_catalog("live_ipc.rs", "RPC_METHODS", r'^\s*spec\(\s*"([^"]+)"')
    assert len(LEGACY_RPC) == 87
    assert len(NEW_RPC) == 21
    assert set(live) == LEGACY_RPC | NEW_RPC
    assert len(live) == 108


def test_python_protocol_adds_only_shutdown_to_live_ipc():
    expected = LEGACY_RPC | NEW_RPC | {"shutdown"}
    assert protocol._REQUEST_METHODS == expected
    assert len(protocol._REQUEST_METHODS) == 109


def test_default_mcp_tool_names_locked_to_exact_seventeen():
    contract = json.loads((ROOT / "contracts/mcp/tools.json").read_text(encoding="utf-8"))
    names = [tool["name"] for tool in contract["tools"]]
    rust = _rust_catalog("mcp.rs", "TOOLS", r'^\s*ToolSpec\s*\{\s*name:\s*"([^"]+)"')
    assert contract["tool_count"] == len(MCP_TOOLS) == 17
    assert "dataforge_research" not in names
    assert "dataforge_research" not in rust
    assert names == rust == MCP_TOOLS


def test_compact_mcp_exposes_exact_tool_catalog():
    names = _rust_catalog("mcp.rs", "TOOLS", r'^\s*ToolSpec\s*\{\s*name:\s*"([^"]+)"')
    assert set(names) == set(MCP_TOOLS)
    assert len(names) == 17


PRESET = {"schema_version": "dataforge.training_preset.v1", "pro_config": {}}
PRESET_BYTES = 65_536
REQUEST_ID = "00000000-0000-4000-8000-000000000001"


def _preset_request(method, **payload):
    body = {
        "protocol": protocol.PROTOCOL_VERSION, "type": "request", "id": REQUEST_ID,
        "method": f"studio.{method}_training_preset", "payload": payload,
    }
    return protocol.parse_request(json.dumps(body, allow_nan=False).encode("utf-8"))


def _preset_json(**changes):
    return json.dumps({**PRESET, **changes}, ensure_ascii=False, allow_nan=False)


@pytest.fixture(params=["codec", "desktop"])
def preset_boundary(request):
    if request.param == "codec":
        return recipe_io.parse_training_preset_json, StudioError

    def import_preset(raw):
        return DesktopAdapter(start_workers=False).dispatch(_preset_request("import", preset_json=raw))

    return import_preset, ProtocolFault


@pytest.mark.parametrize("raw", [
    pytest.param(_preset_json().replace('"pro_config": {}', '"pro_config": {"seed": 1, "seed": 2}'),
                 id="duplicate-seed"),
    pytest.param(_preset_json().replace('"pro_config": {}', r'"pro_config": {"seed": 1, "se\u0065d": 2}'),
                 id="escaped-duplicate-seed"),
    pytest.param(_preset_json()[:-1] + ', "pro_config": {}}', id="duplicate-top-level"),
    pytest.param(_preset_json(schema_version="dataforge.training_preset.v99"), id="unsupported-version"),
    pytest.param(_preset_json(extra=True), id="unknown-top-level"),
    pytest.param(_preset_json(pro_config={"extra": True}), id="unknown-pro-field"),
    pytest.param(_preset_json(hyperparameters={"extra": "value"}), id="unknown-hyperparameter"),
    pytest.param(_preset_json(hyperparameters={"runtime_spec": ["gpu_t4"]}), id="nested-hyperparameter"),
    pytest.param("[" * 1024 + "0" + "]" * 1024, id="deep-nesting"),
    pytest.param('{"schema_version":', id="truncated-json"),
    pytest.param("[]", id="non-object"),
])
def test_preset_rejects_malformed_or_unknown_data(preset_boundary, raw):
    decode, fault = preset_boundary
    with pytest.raises(fault) as exc:
        decode(raw)
    assert exc.value.code == "DF618"


def test_preset_removes_control_and_format_characters_from_free_text(preset_boundary):
    decode, _ = preset_boundary
    preset = decode(_preset_json(name="  Vi\u200bet  ", notes="Line\u0000 one"))
    assert preset["name"] == "Viet"
    assert preset["notes"] == "Line one"


@pytest.mark.parametrize("hyperparameters", [
    {"runtime_\u200bspec": "gpu_t4"}, {"runtime_spec": "gpu_\u200bt4"},
])
def test_preset_rejects_format_characters_in_structured_data(preset_boundary, hyperparameters):
    decode, fault = preset_boundary
    with pytest.raises(fault) as exc:
        decode(_preset_json(hyperparameters=hyperparameters))
    assert exc.value.code == "DF618"
    if fault is StudioError:
        assert "control or format" in str(exc.value)


@pytest.mark.parametrize("field", ["base_model", "output_name"])
@pytest.mark.parametrize("value", ["../", "$(", ";"], ids=["parent-path", "shell-expansion", "shell-separator"])
@pytest.mark.parametrize("location", ["top-level", "hyperparameters"])
def test_preset_excludes_model_and_output_fields(preset_boundary, field, value, location):
    decode, fault = preset_boundary
    field_value = {field: value}
    raw = _preset_json(**field_value) if location == "top-level" else _preset_json(hyperparameters=field_value)
    with pytest.raises(fault) as exc:
        decode(raw)
    assert exc.value.code == "DF618"


@pytest.mark.parametrize("section,field", [
    ("pro_config", "seed"), ("pro_config", "warmup_ratio"),
    ("hyperparameters", "epochs"), ("hyperparameters", "learning_rate"),
])
@pytest.mark.parametrize("token", ["true", "false", "NaN", "Infinity", "-Infinity", "1e999"])
def test_preset_refuses_booleans_and_nonfinite_numbers(preset_boundary, section, field, token):
    decode, fault = preset_boundary
    raw = _preset_json(**{section: {field: "TOKEN"}}).replace('"TOKEN"', token)
    with pytest.raises(fault) as exc:
        decode(raw)
    assert exc.value.code == "DF618"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_preset_encoder_cannot_emit_nonfinite_numbers(value):
    with pytest.raises(StudioError) as exc:
        recipe_io.dumps_training_preset(
            parse_pro_training_config(None), hyperparameters={"learning_rate": value},
        )
    assert exc.value.code == "DF618"

    request = protocol.DesktopRequest(
        REQUEST_ID, "studio.import_training_preset",
        {"preset_json": {**PRESET, "hyperparameters": {"learning_rate": value}}},
    )
    with pytest.raises(ProtocolFault) as exc:
        DesktopAdapter(start_workers=False).dispatch(request)
    assert exc.value.code == "DF618"


@pytest.mark.parametrize("padding", [" ", "\u00e9"], ids=["ascii-limit", "utf8-byte-limit"])
def test_oversized_preset_fails_before_json_decode(monkeypatch, padding):
    raw = _preset_json()
    if padding == " ":
        raw = raw.ljust(PRESET_BYTES + 1, padding)
    else:
        raw = _preset_json(notes=padding * (PRESET_BYTES // 2))
        assert len(raw) < PRESET_BYTES
    assert PRESET_BYTES < len(raw.encode("utf-8")) < PRESET_BYTES + 256
    # The wire protocol has its own character limit. Exercise the adapter's byte limit directly.
    request = protocol.DesktopRequest(REQUEST_ID, "studio.import_training_preset", {"preset_json": raw})

    def unexpected_decode(*args, **kwargs):
        pytest.fail("Oversized preset reached the JSON decoder")

    monkeypatch.setattr(recipe_io.json, "loads", unexpected_decode)
    with pytest.raises(StudioError) as exc:
        recipe_io.parse_training_preset_json(raw, max_bytes=PRESET_BYTES * 2)
    assert exc.value.code == "DF618"
    assert "exceeds 65536 bytes" in str(exc.value)
    with pytest.raises(ProtocolFault) as exc:
        DesktopAdapter(start_workers=False).dispatch(request)
    assert exc.value.code == "DF618"


def test_preset_round_trips_between_codec_and_desktop():
    adapter = DesktopAdapter(start_workers=False)
    options = {"seed": 0, "target_modules": ["q_proj", "v_proj"], "packing": False}
    raw = _preset_json(name="  Tiếng Việt  ", pro_config=options, hyperparameters={"epochs": 1})
    at_limit = raw + " " * (PRESET_BYTES - len(raw.encode("utf-8")))
    imported = adapter.dispatch(_preset_request("import", preset_json=at_limit))
    assert imported["name"] == "Tiếng Việt"
    assert imported["pro_config"] == options
    assert imported["hyperparameters"] == {"epochs": 1}

    exported = adapter.dispatch(_preset_request(
        "export", name=imported["name"], pro_config=options, hyperparameters=imported["hyperparameters"],
    ))
    assert exported["preset"] == json.loads(exported["preset_json"]) == imported
    decoded = recipe_io.parse_training_preset_json(exported["preset_json"])
    assert decoded["pro_config"].to_canonical_dict() == options
    assert recipe_io.dumps_training_preset(
        decoded["pro_config"], name=decoded["name"], hyperparameters=decoded["hyperparameters"],
    ) == exported["preset_json"]


def _assignment(tree, name):
    return next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    )


def _notebook_code(notebook):
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def _notebook_script(notebook):
    scripts = [
        ast.literal_eval(node.args[0])
        for source in _notebook_code(notebook) if "write_text(" in source
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "write_text"
    ]
    assert len(scripts) == 1
    return scripts[0]


MODELS = {
    "sft": "Qwen/Qwen2.5-0.5B-Instruct",
    "dpo": "Qwen/Qwen2.5-0.5B-Instruct",
    "orpo": "Qwen/Qwen2.5-0.5B-Instruct",
    "seq2seq": "facebook/nllb-200-distilled-600M",
    "mlx": "mlx-community/example",
    "vlm": "Qwen/example-vl",
    "whisper": "openai/whisper-tiny",
}


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({
        "text": "sample", "source": "hello", "target": "xin chào",
        "prompt": "Translate hello", "chosen": "xin chào", "rejected": "tạm biệt",
    }) + "\n", encoding="utf-8")
    return path


def _text_config(family, dataset, base_model=None, pro_config=None):
    return FinetuneJobConfig(
        base_model=base_model or MODELS[family], sft_jsonl_path=str(dataset), output_name="contract",
        training_objective=family if family in {"dpo", "orpo"} else "sft", pro_config=pro_config,
    )


def _multimodal_plan(family, tmp_path, mode="local", capabilities=None, compile_recipe=None, **options):
    bundle = MultimodalBundleManifest(
        bundle_id="contract-bundle", schema_version=BUNDLE_SCHEMA_VERSION,
        modality="vlm" if family == "vlm" else "audio_stt",
        bundle_digest="sha256:" + hashlib.sha256(b"contract-bundle").hexdigest(),
        manifest_artifact_id="contract-manifest", shards=(), assets=(), split_counts={"train": 1},
        total_asset_bytes=0, created_at="2026-01-01T00:00:00Z",
    )
    if compile_recipe is None:
        recipe = recipes_vlm.TrlVlmSftRecipe() if family == "vlm" else WhisperLoraRecipe()
        compile_recipe = recipe.compile
    return compile_recipe(
        bundle=bundle, capabilities=capabilities or RecipeCapabilities(execution_mode=mode),
        options={
            "base_model": MODELS[family], "output_name": "contract", "bundle_root": tmp_path / "bundle",
            **options,
        },
    )


def _training_artifacts(family, mode, dataset, base_model=None, pro_config=None):
    if family in {"vlm", "whisper"}:
        plan = _multimodal_plan(
            family, dataset.parent, mode, base_model=base_model or MODELS[family], pro_config=pro_config,
            trust_remote_code=True, use_safetensors=False,
        )
        assert plan.options["trust_remote_code"] is False
        assert plan.options["use_safetensors"] is True
        assert _notebook_script(plan.notebook_dict) == plan.script_text
        return plan.script_text, plan.notebook_dict

    config = _text_config(family, dataset, base_model, pro_config)
    if mode == "notebook_fallback":
        path = write_unsloth_notebook(config, dataset.with_suffix(".ipynb"))
        notebook = json.loads(path.read_text(encoding="utf-8"))
        return _notebook_script(notebook), notebook
    return render_unsloth_training_script(config, execution_mode=mode), None


class _TrainingBoundaryReached(Exception):
    """Stop at trainer construction or before launching the MLX training process."""


EXPECTED_LOADERS = {
    "sft": {"AutoTokenizer", "AutoModelForCausalLM"},
    "dpo": {"AutoTokenizer", "AutoModelForCausalLM"},
    "orpo": {"AutoTokenizer", "AutoModelForCausalLM"},
    "seq2seq": {"AutoTokenizer", "AutoModelForSeq2SeqLM"},
    "vlm": {"AutoProcessor", "AutoModelForImageTextToText"},
    "whisper": {"WhisperForConditionalGeneration", "WhisperProcessor"},
    "mlx": {"mlx-lm"},
}
PROCESSOR_LOADERS = {"AutoTokenizer", "AutoProcessor", "WhisperProcessor"}


def _assert_safe_loads(calls, expected):
    assert len(calls) == len(expected), calls
    loads = dict(calls)
    assert loads.keys() == expected
    for loader, options in loads.items():
        assert options.get("trust_remote_code") is False, (loader, options)
        if loader not in PROCESSOR_LOADERS | {"mlx-lm"}:
            assert options.get("use_safetensors") is True, (loader, options)
    return loads


@pytest.fixture
def run_to_model(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def run(
        script, family, *, unsloth=False, quantized_cuda=False, reject_before_load=False, mlx_version="0.32.0",
    ):
        calls = []

        def record_load(loader, **kwargs):
            if reject_before_load:
                pytest.fail(f"Unexpected call to the {loader} loader")
            calls.append((loader, kwargs))

        def prepare_model(model, *args, **kwargs):
            return model

        def pretrained(loader):
            def load(*args, **kwargs):
                record_load(loader, **kwargs)
                if loader in PROCESSOR_LOADERS:
                    return processor
                model = SimpleNamespace(
                    config=SimpleNamespace(decoder_start_token_id=0, max_target_positions=32),
                    generation_config=SimpleNamespace(is_multilingual=True),
                    is_loaded_in_4bit=kwargs.get("quantization_config") is not None,
                    named_modules=list,
                )
                model.to = lambda device: model
                return (model, processor) if loader.startswith("Fast") else model

            return SimpleNamespace(from_pretrained=load, get_peft_model=prepare_model)

        def unexpected_safetensors(*args, **kwargs):
            pytest.fail("A .bin-only checkpoint has no safetensors file to open")

        processor = SimpleNamespace(
            image_processor=SimpleNamespace(),
            tokenizer=SimpleNamespace(set_prefix_tokens=lambda **kwargs: None),
        )

        class DummyCallback:
            pass

        class DummyDataset(list):
            @classmethod
            def from_dict(cls, columns):
                return cls(columns["text"])

            @classmethod
            def from_list(cls, rows):
                return cls(rows)

            def map(self, *args, **kwargs):
                return self

        class StopTrainer:
            def __init__(self, **kwargs):
                raise _TrainingBoundaryReached

        cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda **kwargs: False)
        torch = SimpleNamespace(cuda=cuda, float16=object(), float32=object())
        for name, module in {
            "torch": torch,
            "PIL": SimpleNamespace(Image=SimpleNamespace()),
            "PIL.Image": SimpleNamespace(),
            "datasets": SimpleNamespace(Dataset=DummyDataset),
            "peft": SimpleNamespace(
                LoraConfig=SimpleNamespace, TaskType=SimpleNamespace(CAUSAL_LM="causal", SEQ_2_SEQ_LM="seq2seq"),
                get_peft_model=prepare_model, prepare_model_for_kbit_training=prepare_model,
            ),
            "trl": SimpleNamespace(
                SFTConfig=SimpleNamespace, SFTTrainer=StopTrainer,
                DPOConfig=SimpleNamespace, DPOTrainer=StopTrainer,
                ORPOConfig=SimpleNamespace, ORPOTrainer=StopTrainer,
            ),
            "trl.trainer.sft_trainer": SimpleNamespace(DataCollatorForVisionLanguageModeling=SimpleNamespace),
            "transformers": SimpleNamespace(
                **{loader: pretrained(loader) for loader in {
                    *EXPECTED_LOADERS["sft"], *EXPECTED_LOADERS["seq2seq"], *EXPECTED_LOADERS["vlm"],
                    *EXPECTED_LOADERS["whisper"], "AutoModelForVision2Seq",
                }},
                BitsAndBytesConfig=SimpleNamespace, TrainingArguments=SimpleNamespace,
                DataCollatorForSeq2Seq=SimpleNamespace, Seq2SeqTrainer=StopTrainer,
                Seq2SeqTrainingArguments=SimpleNamespace,
                EarlyStoppingCallback=object(), TrainerCallback=DummyCallback, set_seed=lambda seed: None,
            ),
            "unsloth": SimpleNamespace(
                FastLanguageModel=pretrained("FastLanguageModel"), FastVisionModel=pretrained("FastVisionModel"),
                PatchDPOTrainer=lambda: None,
            ),
            "safetensors": SimpleNamespace(SafetensorError=RuntimeError, safe_open=unexpected_safetensors),
        }.items():
            monkeypatch.setitem(sys.modules, name, module)

        namespace = {"__name__": "generated_training_contract"}
        exec(compile(script, "<generated training script>", "exec"), namespace)  # noqa: S102
        namespace["ensure_dependencies"] = dict
        namespace["emit"] = lambda *args, **kwargs: None
        if family == "vlm":
            namespace["_resolve_bundle_root"] = lambda: tmp_path
            namespace["_load_bundle_splits"] = lambda root: ({}, [], [])
            invoke = namespace["main"]
        elif family == "whisper":
            namespace["load_bundle_splits"] = lambda root: ([], [])
            monkeypatch.setenv("HF_HUB_OFFLINE", "1")
            monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
            invoke = lambda: namespace["train_bundle"](tmp_path)
        else:
            if family == "mlx":
                monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(__version__=mlx_version))

                def launch(command, **kwargs):
                    assert command[:2] == ["lora", "-c"]
                    config = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                    record_load("mlx-lm", **config)
                    raise _TrainingBoundaryReached

                namespace.update({
                    "_sample_mac_hw": dict,
                    "_mlx_lm_cmd": lambda *args: list(args),
                    "subprocess": SimpleNamespace(Popen=launch, PIPE=-1, STDOUT=-2),
                })
            else:
                namespace["_select_device"] = lambda torch: "cuda" if unsloth or quantized_cuda else "cpu"
                installed = {
                    name: object()
                    for name, present in (("unsloth", unsloth), ("bitsandbytes", quantized_cuda)) if present
                }
                namespace["importlib"] = SimpleNamespace(
                    util=SimpleNamespace(find_spec=installed.get),
                )
            invoke = namespace["main"]
        return invoke, calls

    return run


TRAINING_SURFACES = [
    pytest.param(family, mode, id=f"{family}-{mode}")
    for family in ("sft", "dpo", "orpo", "seq2seq", "vlm", "whisper")
    for mode in ("local", "colab_api", "notebook_fallback")
] + [pytest.param("mlx", "local_mlx", id="mlx-local_mlx")]


@pytest.mark.parametrize("family,mode", TRAINING_SURFACES)
@pytest.mark.parametrize("pro_config", [None, {"seed": 11}], ids=["defaults", "with-pro"])
def test_generated_training_config_keeps_safe_loading_flags(family, mode, pro_config, dataset, run_to_model):
    script, _ = _training_artifacts(family, mode, dataset, pro_config=pro_config)
    tree = ast.parse(script)
    config = _runner_config(tree)
    if family == "mlx":
        invoke, calls = run_to_model(script, family)
        with pytest.raises(_TrainingBoundaryReached):
            invoke()
        _assert_safe_loads(calls, EXPECTED_LOADERS[family])
    else:
        assert config["trust_remote_code"] is False
        assert config.get("use_safetensors") is True or any(
            keyword.arg == "use_safetensors"
            and isinstance(keyword.value, ast.Constant) and keyword.value.value is True
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_pretrained"
            for keyword in node.keywords
        )
    if pro_config is not None:
        assert config.get("seed", config.get("pro_config", {}).get("seed")) == 11


def test_mlx_training_rejects_runtime_below_version_floor(dataset, run_to_model):
    script, _ = _training_artifacts("mlx", "local_mlx", dataset)
    invoke, calls = run_to_model(script, "mlx", mlx_version="0.31.9", reject_before_load=True)
    with pytest.raises(RuntimeError, match=r"^DF618: MLX training requires mlx-lm>=0\.32\.0\b"):
        invoke()
    assert calls == []


@pytest.mark.parametrize("family,mode", TRAINING_SURFACES)
def test_training_passes_safety_flags_at_the_actual_load_boundary(family, mode, dataset, run_to_model):
    script, _ = _training_artifacts(family, mode, dataset, pro_config={"seed": 11})
    invoke, calls = run_to_model(script, family)
    with pytest.raises(_TrainingBoundaryReached):
        invoke()
    _assert_safe_loads(calls, EXPECTED_LOADERS[family])


@pytest.mark.parametrize("family", ["sft", "dpo", "orpo", "vlm"])
def test_unsloth_loader_also_receives_safe_loading_flags(family, dataset, run_to_model):
    capabilities = RecipeCapabilities(
        execution_mode="local", allow_unsloth_lgpl=True, packages={"unsloth": "present"},
    )
    if family == "vlm":
        plan = _multimodal_plan(family, dataset.parent, capabilities=capabilities)
        assert plan.options["use_unsloth"] is True
    else:
        plan = recipes.TextCausalRecipe().compile(
            bundle=_text_config(family, dataset), capabilities=capabilities, options={},
        )
    invoke, calls = run_to_model(plan.script_text, family, unsloth=True)
    with pytest.raises(_TrainingBoundaryReached):
        invoke()
    _assert_safe_loads(calls, {"FastVisionModel" if family == "vlm" else "FastLanguageModel"})


@pytest.mark.parametrize("family", MODELS)
@pytest.mark.parametrize("field,value", [("trust_remote_code", True), ("use_safetensors", False)])
def test_pro_config_cannot_override_model_loading_policy(family, field, value, dataset):
    mode = "local_mlx" if family == "mlx" else "local"
    with pytest.raises(StudioError) as exc:
        _training_artifacts(family, mode, dataset, pro_config={field: value})
    assert exc.value.code == "DF618"


def _bin_only_checkpoint(tmp_path, *, name="checkpoint"):
    checkpoint = tmp_path / name
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "pytorch_model.bin").write_bytes(b"fixture")
    return checkpoint


def test_bin_only_base_checkpoint_fails_before_external_model_loading(dataset, run_to_model, tmp_path):
    checkpoint = _bin_only_checkpoint(tmp_path)
    script, _ = _training_artifacts("vlm", "local", dataset, base_model=str(checkpoint))
    invoke, calls = run_to_model(script, "vlm", reject_before_load=True)
    with pytest.raises(
        (RuntimeError, ValueError, SystemExit),
        match=r"^DF618: Local base_model contains \.bin files without valid \.safetensors weights",
    ):
        invoke()
    assert calls == []


@pytest.mark.parametrize("family,quantization_mode", [
    pytest.param(family, None, id=family) for family in ("sft", "dpo", "orpo", "seq2seq", "whisper")
] + [
    pytest.param(family, "4bit", id=f"{family}-4bit") for family in ("sft", "dpo", "orpo")
])
def test_bin_only_hf_checkpoint_reaches_loader_with_safe_flags(
    family, quantization_mode, dataset, run_to_model, tmp_path,
):
    # The model name selects the Seq2Seq runner even for a local path.
    name = "nllb-checkpoint" if family == "seq2seq" else "checkpoint"
    checkpoint = _bin_only_checkpoint(tmp_path, name=name)
    pro_config = {"quantization_mode": quantization_mode} if quantization_mode else None
    script, _ = _training_artifacts(family, "local", dataset, base_model=str(checkpoint), pro_config=pro_config)
    invoke, calls = run_to_model(script, family, quantized_cuda=quantization_mode is not None)
    with pytest.raises(_TrainingBoundaryReached):
        invoke()
    loads = _assert_safe_loads(calls, EXPECTED_LOADERS[family])
    if quantization_mode:
        assert "quantization_config" in loads["AutoModelForCausalLM"]


@pytest.mark.parametrize("filename,config", [
    pytest.param("config.json", {"quantization_config": {"quant_method": "bitsandbytes"}}, id="config"),
    pytest.param("hf_quant_config.json", {"quant_method": "bitsandbytes"}, id="sidecar"),
])
def test_mlx_rejects_quantized_hf_checkpoint_before_external_loading(
    filename, config, dataset, run_to_model, tmp_path,
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / filename).write_text(json.dumps(config), encoding="utf-8")
    script, _ = _training_artifacts(
        "mlx", "local_mlx", dataset, base_model=str(checkpoint), pro_config={"quantization_mode": "none"},
    )
    invoke, calls = run_to_model(script, "mlx", reject_before_load=True)
    with pytest.raises(RuntimeError, match=r"^DF618: quantization_mode='none'.*already-quantized MLX checkpoint"):
        invoke()
    assert calls == []


# Review additions to this direct-dependency list before allowing them in runners.
# Whisper validates runtime versions with packaging.requirements. Text's shared
# chat-template helper renders templates with jinja2.sandbox. Colab Python 3.13 +
# TRL pins tyro>=0.9.35 for compatibility.
APPROVED_PACKAGES = frozenset({
    "accelerate", "bitsandbytes", "datasets", "huggingface-hub", "jinja2", "mlx", "mlx-lm", "packaging", "peft", "pillow",
    "safetensors", "sentencepiece", "torch", "torchvision", "transformers", "trl", "tyro", "unsloth",
})


def _dependency_names(requirements):
    names = set()
    for requirement in requirements:
        name = re.match(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*", requirement)
        assert name is not None, requirement
        names.add(re.sub(r"[-_.]+", "-", name[0]).lower())
    return names


@pytest.mark.parametrize("module", [
    "finetune", "finetune_mlx", "finetune_templates", "recipes_vlm", "recipes_whisper",
])
def test_declared_training_packages_are_reviewed(module):
    imported = importlib.import_module(f"dataforge_workbench.studio.{module}")
    constants = {
        name: value for name, value in vars(imported).items()
        if name.isupper() and ("PACKAGES" in name or "REQUIREMENTS" in name)
    }
    assert constants, module
    for name, requirements in constants.items():
        unexpected = _dependency_names(requirements) - APPROVED_PACKAGES
        assert not unexpected, (module, name, sorted(unexpected))


@pytest.mark.parametrize("entry_point", ["direct", "registry"])
@pytest.mark.parametrize("consent,installed,expected", [
    (False, True, False),
    (True, False, False),
    (True, True, True),
    ("true", True, False),
    (1, True, False),
])
def test_vlm_unsloth_requires_exact_opt_in_and_installed_package(
    entry_point, consent, installed, expected, tmp_path,
):
    capabilities = RecipeCapabilities(
        execution_mode="local", allow_unsloth_lgpl=consent,
        packages={"unsloth": "present"} if installed else {},
    )
    compile_recipe = recipes_vlm.TrlVlmSftRecipe().compile
    if entry_point == "registry":
        compile_recipe = partial(
            recipes.build_default_recipe_registry().compile, task="vlm_sft", model_family="vlm",
        )
    plan = _multimodal_plan("vlm", tmp_path, capabilities=capabilities, compile_recipe=compile_recipe)
    assert plan.options["use_unsloth"] is expected
    assert _runner_config(ast.parse(plan.script_text))["use_unsloth"] is expected


@pytest.mark.parametrize("consent", [False, "true", 1])
def test_vlm_service_records_only_exact_boolean_opt_in(consent, tmp_path):
    workspace = tmp_path / "workspace"
    init_workspace(workspace)
    service = StudioService(workspace)
    image = tmp_path / "pixel.png"
    image.write_bytes(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jM1sAAAAASUVORK5CYII="
    ))
    digest = service.bundles_register_asset(source_path=image, media_type="image/png")["asset"]["asset_digest"]
    bundle = service.bundles_build(modality="vlm", samples=[{
        "sample_id": "row", "split": "train", "split_group": "group",
        "messages": [
            {"role": "user", "content": [
                {"type": "image", "rel_path": "images/pixel.png", "asset_digest": digest},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "Pixel"}]},
        ],
    }])["bundle"]

    # Notebook launch compiles the plan without synchronously probing the runtime.
    run = service.vlm_finetune_launch(
        bundle_id=bundle["bundle_id"], base_model=MODELS["vlm"],
        execution_mode="notebook_fallback", allow_unsloth_lgpl=consent,
    )["run"]
    assert run["config_summary"]["allow_unsloth_lgpl"] is False
    script = Path(run["artifacts"]["script_path"]).read_text(encoding="utf-8")
    assert _runner_config(ast.parse(script))["use_unsloth"] is False


def _runner_config(tree):
    return json.loads(ast.literal_eval(_assignment(tree, "CONFIG").args[0]))


def _runner_deps(tree):
    required = {
        entry.value for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in {"required", "requirements"} for target in node.targets
        )
        and isinstance(node.value, (ast.List, ast.Tuple))
        for entry in node.value.elts
        if isinstance(entry, ast.Constant) and isinstance(entry.value, str)
    }
    return _dependency_names(required | set(_runner_config(tree).get("requirements", [])))


def _import_packages(tree, *, ignore=None):
    roots = {
        module.split(".", 1)[0] for node, module, _ in _imports(tree) if node is not ignore
    } - sys.stdlib_module_names
    return _dependency_names("pillow" if root == "PIL" else root for root in roots)


def _notebook_pip_deps(notebook):
    requirements = []
    for source in _notebook_code(notebook):
        for line in source.splitlines():
            if line.lstrip().startswith(("%pip ", "!pip ")):
                command = shlex.split(line)
                if command[1:2] == ["install"]:
                    requirements.extend(token for token in command[2:] if not token.startswith("-"))
    return _dependency_names(requirements)


def _notebook_imports(notebook):
    return {
        package
        for source in _notebook_code(notebook)
        for package in _import_packages(ast.parse("\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))
        )))
    }


@pytest.mark.parametrize("family,mode", TRAINING_SURFACES)
def test_rendered_training_dependencies_are_reviewed(family, mode, dataset):
    script, notebook = _training_artifacts(family, mode, dataset)
    tree = ast.parse(script)
    dependencies = _runner_deps(tree) | _import_packages(tree)
    assert dependencies
    assert not (unapproved := dependencies - APPROVED_PACKAGES), sorted(unapproved)
    if notebook is not None:
        pip_deps = _notebook_pip_deps(notebook)
        assert not (unapproved := pip_deps - APPROVED_PACKAGES), sorted(unapproved)
        # Colab notebook upload cells intentionally import google.colab.files only inside .ipynb cells.
        notebook_imports = _notebook_imports(notebook)
        assert not (unapproved := notebook_imports - (APPROVED_PACKAGES | {"google"})), sorted(unapproved)


@pytest.mark.parametrize("family,mode", [
    pytest.param(family, mode, id=f"{family}-{mode}")
    for family in ("seq2seq", "vlm", "whisper")
    for mode in ("local", "colab_api", "notebook_fallback")
] + [pytest.param("mlx", "local_mlx", id="mlx-local_mlx")])
def test_recipes_do_not_select_unsloth_without_opt_in(family, mode, dataset, run_to_model):
    capabilities = RecipeCapabilities(
        execution_mode=mode, packages={"unsloth": "present"}, allow_unsloth_lgpl=False,
    )
    notebook = None
    if family in {"vlm", "whisper"}:
        plan = _multimodal_plan(family, dataset.parent, mode, capabilities=capabilities)
        notebook = plan.notebook_dict
    else:
        recipe = recipes.TextMlxRecipe() if family == "mlx" else recipes.TextSeq2SeqRecipe()
        notebook_path = dataset.with_suffix(".ipynb") if mode == "notebook_fallback" else None
        plan = recipe.compile(
            bundle=_text_config(family, dataset), capabilities=capabilities,
            options={}, notebook_destination=notebook_path,
        )
        if notebook_path is not None:
            notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

    tree = ast.parse(plan.script_text)
    dependencies = _runner_deps(tree)
    if notebook is not None:
        assert _notebook_script(notebook) == plan.script_text
        dependencies |= _notebook_pip_deps(notebook) | _notebook_imports(notebook)
    dormant_import = None
    if family == "vlm":
        assert plan.options["use_unsloth"] is _runner_config(tree)["use_unsloth"] is False
        # The VLM runner shares one template with its explicitly opted-in variant.
        dormant_import = next((
            statement for node in ast.walk(tree)
            if isinstance(node, ast.If) and ast.unparse(node.test) == "CONFIG['use_unsloth']"
            for statement in node.body
            if isinstance(statement, ast.ImportFrom) and ast.unparse(statement) == "from unsloth import FastVisionModel"
        ), None)
    dependencies |= _import_packages(tree, ignore=dormant_import)
    assert "unsloth" not in dependencies
    if family == "vlm":
        invoke, calls = run_to_model(plan.script_text, family)
        with pytest.raises(_TrainingBoundaryReached):
            invoke()
        _assert_safe_loads(calls, EXPECTED_LOADERS[family])


def test_digest_is_canonical_and_content_bound(dataset, tmp_path):
    pro = parse_pro_training_config({
        "target_modules": ["q_proj", "v_proj"], "seed": "7", "warmup_ratio": "-0.0",
    })
    equivalent = parse_pro_training_config({
        "warmup_ratio": 0.0, "seed": 7.0, "target_modules": ("q_proj", "v_proj"),
    })
    assert pro.to_canonical_dict() == equivalent.to_canonical_dict() == {
        "seed": 7, "warmup_ratio": 0.0, "target_modules": ["q_proj", "v_proj"],
    }
    base = {"seed": 99, "nested": {"a": 2.0, "z": [3, 4]}, "epochs": 1}
    reordered = {"epochs": 1.0, "nested": {"z": (3, 4), "a": 2}, "seed": 100}
    contents = dataset.read_bytes()
    moved = tmp_path / "moved.jsonl"
    moved.write_bytes(contents)
    digest = compute_effective_settings_digest(base, pro, dataset)
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    assert digest == compute_effective_settings_digest(reordered, equivalent, contents)
    assert digest == compute_effective_settings_digest(reordered, equivalent, moved)
    assert digest != compute_effective_settings_digest({**base, "epochs": 2}, pro, contents)
    assert digest != compute_effective_settings_digest(base, pro, contents + b"\n")
    reordered_modules = parse_pro_training_config({**pro.to_canonical_dict(), "target_modules": ["v_proj", "q_proj"]})
    assert digest != compute_effective_settings_digest(base, reordered_modules, contents)


@pytest.mark.parametrize("number", [float("nan"), float("inf"), -float("inf")])
def test_digest_refuses_nested_nonfinite_numbers(number):
    with pytest.raises(StudioError) as exc:
        compute_effective_settings_digest({"nested": {"values": (1, number)}}, parse_pro_training_config(None), b"x")
    assert exc.value.code == "DF618"


@pytest.mark.parametrize("raw", [
    {"seed": -1}, {"seed": 2**31}, {"seed": 1.5}, {"seed": True}, {"lora_alpha": 0},
    {"lora_dropout": 0.51}, {"gradient_accumulation_steps": 129}, {"warmup_ratio": -0.1},
    {"weight_decay": 0.31}, {"max_grad_norm": float("inf")}, {"neftune_noise_alpha": float("nan")},
    {"lr_scheduler_type": "unknown"}, {"optim": "unknown"}, {"quantization_mode": "16bit"},
    {"gradient_checkpointing": "unknown"}, {"target_modules": []}, {"target_modules": ["../"]},
    {"target_modules": ["q_proj"] * 17}, {"eval_split_ratio": 0.01}, {"eval_steps": 10001},
    {"packing": 1}, {"load_best_model_at_end": True}, {"early_stopping_patience": 2},
    {"early_stopping_patience": 2, "eval_split_ratio": 0.1, "eval_steps": 10, "load_best_model_at_end": False},
])
def test_invalid_pro_hyperparameters_fail_closed(raw):
    with pytest.raises(StudioError) as exc:
        parse_pro_training_config(raw)
    assert exc.value.code == "DF618"


@pytest.mark.parametrize("raw,target", [
    ({"packing": True}, {"target_family": "text_causal", "execution_mode": "local", "objective": "dpo"}),
    ({"packing": True}, {"target_family": "text_seq2seq", "execution_mode": "local"}),
    ({"neftune_noise_alpha": 1}, {"target_family": "text_mlx", "execution_mode": "local_mlx"}),
    ({"quantization_mode": "4bit"}, {"target_family": "text_mlx", "execution_mode": "local_mlx"}),
    ({"optim": "adamw_8bit"}, {"target_family": "text_mlx", "execution_mode": "local_mlx"}),
    ({"gradient_checkpointing": "unsloth"}, {"target_family": "text_causal", "execution_mode": "local"}),
    ({"gradient_checkpointing": "unsloth"}, {
        "target_family": "whisper", "execution_mode": "local", "unsloth_active": True,
    }),
    ({}, {"target_family": "vlm", "execution_mode": "local", "min_pixels": 1024, "max_pixels": 512}),
])
def test_pro_hyperparameters_must_fit_the_target(raw, target):
    config = parse_pro_training_config(raw)
    with pytest.raises(StudioError) as exc:
        validate_pro_config_for_target(config, **target)
    assert exc.value.code == "DF618"


def test_windows_artifact_pinning_shares_ancestors_and_retries_error_32(tmp_path: Path, monkeypatch) -> None:
    sample = tmp_path / "bundle" / "sample.bin"
    sample.parent.mkdir()
    sample.write_bytes(b"ok")

    calls: list[tuple[str, int]] = []
    remaining_err32 = [2]  # Two transient ERROR_SHARING_VIOLATION before succeeding.
    next_handle = [100]
    handle_is_dir: dict[int, bool] = {}

    invalid_handle = security_paths.ctypes.c_void_p(-1).value

    def create_file_w(path_str, _access, share_mode, _sa, _disp, _flags, _tmpl):
        calls.append((path_str, share_mode))
        if path_str == str(sample.absolute()) and remaining_err32[0] > 0:
            remaining_err32[0] -= 1
            return invalid_handle
        next_handle[0] += 1
        handle_is_dir[next_handle[0]] = path_str != str(sample.absolute())
        return next_handle[0]

    def get_info(handle, metadata):
        metadata[0] = 0x10 if handle_is_dir[handle] else 0x80
        return 1

    fake_kernel32 = SimpleNamespace(
        CreateFileW=create_file_w,
        GetFileInformationByHandle=get_info,
        GetFileType=lambda _h: 1,
        ReadFile=lambda *_a: 1,
        CloseHandle=lambda _h: 1,
    )
    monkeypatch.setattr(security_paths.ctypes, "WinDLL", lambda *_a, **_kw: fake_kernel32, raising=False)
    monkeypatch.setattr(security_paths.ctypes, "get_last_error", lambda: 32, raising=False)
    monkeypatch.setattr(security_paths.time, "sleep", lambda _s: None)
    monkeypatch.setattr(security_paths, "_is_windows", lambda: True)

    with security_paths.open_artifact_file(sample) as stream:
        assert stream.read() == b"ok"

    assert calls
    assert all((mode & 0x4) == 0 for _, mode in calls)
    ancestor_modes = [mode for p, mode in calls if p != str(sample.absolute())]
    assert ancestor_modes and all(mode == 3 for mode in ancestor_modes)
    file_modes = [mode for p, mode in calls if p == str(sample.absolute())]
    assert len(file_modes) == 3 and all(mode == 3 for mode in file_modes)


def test_windows_artifact_pinning_forbids_delete_share_and_raises_persistent_err32(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "locked.bin"
    target.write_bytes(b"locked")

    invalid_handle = security_paths.ctypes.c_void_p(-1).value
    fake_kernel32 = SimpleNamespace(
        CreateFileW=lambda *_a: invalid_handle,
        GetFileInformationByHandle=lambda *_a: 0,
        GetFileType=lambda *_a: 1,
        ReadFile=lambda *_a: 0,
        CloseHandle=lambda *_a: 1,
    )
    monkeypatch.setattr(security_paths.ctypes, "WinDLL", lambda *_a, **_kw: fake_kernel32, raising=False)
    monkeypatch.setattr(security_paths.ctypes, "get_last_error", lambda: 32, raising=False)
    monkeypatch.setattr(security_paths.time, "sleep", lambda _s: None)

    with pytest.raises(OSError, match="Win32 error 32"):
        with security_paths._windows_artifact_handles(share_mode=3) as (pin, _read):
            with pin(target):
                pass

    with pytest.raises(ValueError, match="FILE_SHARE_DELETE"):
        with security_paths._windows_artifact_handles(share_mode=5) as (pin, _read):
            with pin(target):
                pass
