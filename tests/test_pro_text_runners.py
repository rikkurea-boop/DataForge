"""Pro text settings reach each generated runtime without changing legacy defaults."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from dataforge_workbench.studio import finetune
from dataforge_workbench.studio.finetune import (
    FinetuneJobConfig,
    normalize_text_training_settings,
    render_unsloth_training_script,
    write_unsloth_notebook,
)
from dataforge_workbench.studio.finetune_mlx import render_mlx_training_script
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.training_config import (
    ProTrainingConfig,
    compute_effective_settings_digest,
)

CAUSAL = "Qwen/Qwen3-0.6B"
SEQ2SEQ = "facebook/nllb-200-distilled-600M"
TORCH_PRO = ProTrainingConfig(
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules="attention_only",
    gradient_accumulation_steps=4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    weight_decay=0.02,
    max_grad_norm=2,
    seed=17,
    optim="adamw_8bit",
    quantization_mode="8bit",
    gradient_checkpointing="standard",
    neftune_noise_alpha=3,
    packing=True,
    eval_split_ratio=0.25,
    eval_steps=2,
    early_stopping_patience=3,
    load_best_model_at_end=True,
)
MLX_PRO = ProTrainingConfig(
    lora_alpha=32, lora_dropout=0.1, target_modules=("self_attn.q_proj",),
    gradient_accumulation_steps=3, lr_scheduler_type="cosine", warmup_ratio=0.25,
    weight_decay=0.02, seed=17, optim="sgd", quantization_mode="none", gradient_checkpointing="standard",
    eval_split_ratio=0.25, eval_steps=2,
)


@pytest.fixture
def dataset(tmp_path) -> Path:
    path = tmp_path / "training.jsonl"
    path.write_text(
        "".join(
            json.dumps({"text": f"Sample {i}", "source": f"Source {i}", "target": f"Target {i}"}) + "\n"
            for i in range(8)
        ),
        encoding="utf-8",
    )
    return path


def _payload(source: str) -> dict:
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in node.targets):
            assert isinstance(node.value, ast.Call)
            assert ast.unparse(node.value.func) == "json.loads"
            return json.loads(ast.literal_eval(node.value.args[0]))
    raise AssertionError("Generated script has no CONFIG")


def _notebook_source(path: Path) -> tuple[str, str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    assert len(notebook["cells"]) == 5
    run_cell = ast.parse("".join(notebook["cells"][3]["source"]))
    for node in ast.walk(run_cell):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "write_text":
            return ast.literal_eval(node.args[0]), "".join(notebook["cells"][1]["source"])
    raise AssertionError("Notebook does not write the training script")


@pytest.mark.parametrize(("model", "mode", "objective"), [
    (CAUSAL, "colab_api", "sft"), (CAUSAL, "local", "sft"), (CAUSAL, "colab_api", "dpo"),
    (CAUSAL, "colab_api", "orpo"), (SEQ2SEQ, "local", "sft"), (CAUSAL, "local_mlx", "sft"),
])
def test_legacy_scripts_require_no_dataset_at_render_time(tmp_path, model, mode, objective):
    config = FinetuneJobConfig(model, str(tmp_path / "absent.jsonl"), "legacy", training_objective=objective)
    script = render_unsloth_training_script(config, execution_mode=mode)
    assert script == render_unsloth_training_script(replace(config, pro_config=None), execution_mode=mode)
    assert script == render_unsloth_training_script(replace(config, pro_config={}), execution_mode=mode)
    payload = _payload(script)
    assert payload["lora_alpha"] == 16
    assert payload["batch_size"] == (4 if model == SEQ2SEQ else 2)
    assert "dataset_sha256" not in payload
    assert "effective_settings_digest" not in payload
    assert "gradient_accumulation_steps" not in payload
    assert "quantization_mode" not in payload
    if mode != "local_mlx":
        assert payload["training_objective"] == objective


@pytest.mark.parametrize("objective", ["sft", "dpo", "orpo"])
def test_legacy_notebook_wraps_existing_script(tmp_path, objective):
    config = FinetuneJobConfig(CAUSAL, "absent.jsonl", "legacy", training_objective=objective, pro_config=None)
    source, _ = _notebook_source(write_unsloth_notebook(config, tmp_path / "legacy.ipynb"))
    assert source == render_unsloth_training_script(config)
    assert "effective_settings_digest" not in _payload(source)


@pytest.mark.parametrize(("model", "mode", "pro"), [
    (CAUSAL, "colab_api", TORCH_PRO),
    (SEQ2SEQ, "local", replace(TORCH_PRO, packing=False, target_modules=("q_proj", "out_proj"))),
    (CAUSAL, "local_mlx", MLX_PRO),
])
def test_pro_overrides_are_json_config_data(dataset, model, mode, pro):
    config = FinetuneJobConfig(model, str(dataset), "pro", pro_config=pro)
    payload = _payload(render_unsloth_training_script(config, execution_mode=mode))
    assert payload == normalize_text_training_settings(config, execution_mode=mode)
    assert {key: payload[key] for key in pro.to_canonical_dict()} == pro.to_canonical_dict()
    assert payload["use_safetensors"] is True
    assert payload["trust_remote_code"] is False
    assert payload["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert payload["effective_settings_digest"].startswith("sha256:")
    assert config.lora_alpha == 16


@pytest.mark.parametrize("model", [CAUSAL, SEQ2SEQ])
def test_colab_export_config_and_package_setup(dataset, tmp_path, model):
    pro = replace(TORCH_PRO, packing=model == CAUSAL, early_stopping_patience=None)
    config = FinetuneJobConfig(model, str(dataset), "pro", pro_config=pro)
    source, setup = _notebook_source(write_unsloth_notebook(config, tmp_path / "pro.ipynb"))
    assert _payload(source) == _payload(render_unsloth_training_script(config, execution_mode="notebook_fallback"))
    assert "bitsandbytes" in setup
    if model == SEQ2SEQ:
        plain = replace(config, pro_config={"quantization_mode": "none", "optim": "sgd"})
        _, plain_setup = _notebook_source(write_unsloth_notebook(plain, tmp_path / "plain.ipynb"))
        assert "bitsandbytes" not in plain_setup


@pytest.mark.parametrize(("model", "mode", "objective", "overrides", "message"), [
    (CAUSAL, "local", "dpo", {"packing": True}, "packing"),
    (CAUSAL, "colab_api", "orpo", {"packing": True}, "packing"),
    (SEQ2SEQ, "local", "sft", {"packing": True}, "packing"),
    (CAUSAL, "local_mlx", "sft", {"packing": True}, "packing"),
    (CAUSAL, "local_mlx", "sft", {"gradient_checkpointing": "unsloth"}, "Unsloth"),
    (SEQ2SEQ, "colab_api", "sft", {"gradient_checkpointing": "unsloth"}, "Unsloth"),
    (SEQ2SEQ, "colab_api", "dpo", {"seed": 0}, "Seq2Seq"),
    (SEQ2SEQ, "colab_api", "orpo", {"seed": 0}, "Seq2Seq"),
    (CAUSAL, "local_mlx", "sft", {"optim": "adamw_8bit"}, "optim"),
    (CAUSAL, "local_mlx", "sft", {"quantization_mode": "4bit"}, "quantization"),
    (CAUSAL, "local_mlx", "sft", {"neftune_noise_alpha": 1}, "neftune"),
    (CAUSAL, "local_mlx", "sft", {"max_grad_norm": 1}, "max_grad_norm"),
    (CAUSAL, "local_mlx", "sft", {"lr_scheduler_type": "polynomial"}, "lr_scheduler_type"),
    (CAUSAL, "local_mlx", "sft", {"target_modules": "all_linear"}, "all_linear"),
    (CAUSAL, "local_mlx", "sft", {
        "early_stopping_patience": 2, "eval_steps": 1, "eval_split_ratio": 0.25,
    }, "early_stopping_patience"),
])
def test_unavailable_settings_fail_before_reading_dataset(model, mode, objective, overrides, message):
    config = FinetuneJobConfig(model, "absent.jsonl", "pro", training_objective=objective, pro_config=overrides)
    with pytest.raises(StudioError, match=message) as error:
        render_unsloth_training_script(config, execution_mode=mode)
    assert error.value.code == "DF618"


def test_unsloth_checkpointing_honors_probe_and_defers_unknown_local_runtime(dataset, monkeypatch, tmp_path):
    config = FinetuneJobConfig(CAUSAL, str(dataset), "pro", pro_config={"gradient_checkpointing": "unsloth"})
    for active in (None, True):
        script = render_unsloth_training_script(config, execution_mode="local", unsloth_active=active)
        assert _payload(script)["gradient_checkpointing"] == "unsloth"
    with pytest.raises(StudioError, match="Unsloth") as error:
        render_unsloth_training_script(config, execution_mode="local", unsloth_active=False)
    assert error.value.code == "DF618"

    renderer = Mock(wraps=render_unsloth_training_script)
    monkeypatch.setattr(finetune, "render_unsloth_training_script", renderer)
    path = tmp_path / "pro.ipynb"
    write_unsloth_notebook(config, path)
    assert renderer.call_args.kwargs["execution_mode"] == "notebook_fallback"
    write_unsloth_notebook(config, path, execution_mode="local", unsloth_active=True)
    assert renderer.call_args.kwargs["execution_mode"] == "local"
    with pytest.raises(StudioError, match="Unsloth"):
        write_unsloth_notebook(config, path, unsloth_active=False)


def test_digest_tracks_dataset_bytes_and_effective_settings(dataset, tmp_path):
    config = FinetuneJobConfig(CAUSAL, str(dataset), "pro", pro_config={
        "seed": "17", "target_modules": ["q_proj", "k_proj"], "lora_alpha": 32,
    })

    def digest(job):
        script = render_unsloth_training_script(job, remote_dataset_path="remote/input.jsonl")
        return _payload(script)["effective_settings_digest"]

    original = digest(config)
    source, _ = _notebook_source(write_unsloth_notebook(config, tmp_path / "pro.ipynb"))
    assert _payload(source)["effective_settings_digest"] == original
    copy = tmp_path / "copy.jsonl"
    copy.write_bytes(dataset.read_bytes())
    equivalent = replace(config, sft_jsonl_path=str(copy), output_name="alternate", pro_config=ProTrainingConfig(
        lora_alpha=32, target_modules=("q_proj", "k_proj"), seed=17,
    ))
    assert digest(equivalent) == original
    assert digest(replace(equivalent, lora_alpha=8)) == original  # Overridden by Pro.
    assert digest(replace(equivalent, learning_rate=1e-4)) != original
    assert digest(replace(equivalent, pro_config=replace(equivalent.pro_config, seed=18))) != original
    copy.write_bytes(copy.read_bytes() + b"\n")
    assert digest(equivalent) != original


@pytest.mark.parametrize(("model", "mode", "family"), [
    (CAUSAL, "colab_api", "text_causal"), (SEQ2SEQ, "colab_api", "text_seq2seq"),
    (CAUSAL, "local_mlx", "text_mlx"),
])
def test_staged_dataset_name_uses_original_source_for_digest(dataset, tmp_path, model, mode, family):
    config = FinetuneJobConfig(model, str(dataset), "pro", pro_config={"seed": 17})
    launch = _payload(render_unsloth_training_script(config, execution_mode=mode))
    staged = replace(config, sft_jsonl_path="dataset.jsonl")
    if mode == "local_mlx":
        source = render_unsloth_training_script(staged, execution_mode=mode, dataset_source_path=dataset)
    else:
        source, _ = _notebook_source(write_unsloth_notebook(
            staged, tmp_path / "pro.ipynb", dataset_source_path=dataset,
        ))
    exported = _payload(source)
    assert exported == {**launch, "dataset_path": "dataset.jsonl"}
    settings = {key: value for key, value in launch.items() if key not in {
        "dataset_path", "output_name", "colab_gpu_fallback_order", "preference_source",
        "pair_trait_filter", "effective_settings_digest", "dataset_sha256",
    }}
    assert exported["effective_settings_digest"] == compute_effective_settings_digest(
        {"target_family": family, "target_modules": "auto", **settings}, config.pro_config, dataset,
    )


@pytest.mark.parametrize(("model", "mode"), [
    (CAUSAL, "colab_api"), (SEQ2SEQ, "local"), (CAUSAL, "local_mlx"),
])
def test_replaced_dataset_is_rejected_before_model_load(dataset, monkeypatch, tmp_path, model, mode):
    config = FinetuneJobConfig(model, str(dataset), "pro", pro_config={"seed": 17})
    runtime = {}
    exec(render_unsloth_training_script(config, execution_mode=mode), runtime)  # noqa: S102
    monkeypatch.chdir(tmp_path)
    runtime["_verify_training_dataset"]()
    dataset.write_text('{"text": "Different bytes"}\n', encoding="utf-8")
    runtime["ensure_dependencies"] = Mock(side_effect=AssertionError("Training must not start"))
    with pytest.raises(RuntimeError, match="DF618.*SHA-256 mismatch"):
        runtime["main"]()
    runtime["ensure_dependencies"].assert_not_called()


def test_pro_requires_readable_source_for_digest():
    config = FinetuneJobConfig(CAUSAL, "absent.jsonl", "pro", pro_config={"seed": 0})
    with pytest.raises(StudioError, match="Dataset must be readable") as error:
        render_unsloth_training_script(config)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("overrides", [
    {"epochs": float("nan")}, {"lora_alpha": float("nan")}, {"max_seq_length": float("inf")},
    {"batch_size": float("-inf")}, {"lisa_layers": float("nan")}, {"learning_rate": float("inf")},
    {"pro_config": {"warmup_ratio": float("nan")}}, {"pro_config": {"lora_alpha": float("inf")}},
])
def test_nonfinite_job_values_raise_studio_error(overrides):
    with pytest.raises(StudioError) as error:
        FinetuneJobConfig(CAUSAL, "dataset.jsonl", "pro", **overrides)
    assert error.value.code == "DF618"


@pytest.mark.parametrize(("model", "objective"), [(CAUSAL, "sft"), (CAUSAL, "dpo"), (CAUSAL, "orpo"), (SEQ2SEQ, "sft")])
def test_torch_runtime_applies_trainer_and_quantization_settings(dataset, monkeypatch, model, objective):
    pro = replace(TORCH_PRO, packing=model == CAUSAL and objective == "sft", load_best_model_at_end=None)
    config = FinetuneJobConfig(model, str(dataset), "pro", training_objective=objective, pro_config=pro)
    runtime = {}
    exec(render_unsloth_training_script(config), runtime)  # noqa: S102 - exercise generated runtime helpers
    splits = {"train": ["train"], "test": ["val"]}

    class Dataset(list):
        def train_test_split(self, *, test_size, seed):
            assert (test_size, seed) == (pro.eval_split_ratio, pro.seed)
            return splits

    assert runtime["_split_training_dataset"](Dataset(range(8))) == (splits["train"], splits["test"])
    args = {"warmup_steps": 5, "save_strategy": "no"}
    runtime["_apply_pro_trainer_args"](args, {"evaluation_strategy": None, "warmup_ratio": None}, splits["test"])
    assert args == {
        "evaluation_strategy": "steps", "save_strategy": "steps", "save_steps": 2,
        "metric_for_best_model": "eval_loss", "load_best_model_at_end": True, "eval_steps": 2,
        "warmup_ratio": 0.1, "weight_decay": 0.02, "max_grad_norm": 2, "seed": 17,
        "optim": "adamw_8bit", "neftune_noise_alpha": 3, "gradient_checkpointing": True,
        "gradient_accumulation_steps": 4, "lr_scheduler_type": "cosine",
    }
    with pytest.raises(RuntimeError, match="DF618.*CUDA"):
        runtime["_check_training_runtime"]("cpu")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        BitsAndBytesConfig=dict, TrainerCallback=object, EarlyStoppingCallback=dict,
    ))
    training_args = SimpleNamespace(evaluation_strategy="steps")
    assert runtime["_step_eval_callbacks"](training_args)[1:] == [{"early_stopping_patience": 3}]
    assert runtime["_bnb_model_kwargs"](None, "cuda", "8bit") == {
        "quantization_config": {"load_in_8bit": True}, "device_map": "auto",
    }


@pytest.fixture
def torch_runtime(dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def render(model, pro, *, cuda=False):
        runtime = {}
        config = FinetuneJobConfig(model, str(dataset), "torch", pro_config=pro)
        exec(render_unsloth_training_script(config, execution_mode="local"), runtime)  # noqa: S102
        runtime["ensure_dependencies"] = lambda: None
        runtime["_select_device"] = lambda torch: "cuda" if cuda else "cpu"
        runtime["_select_torch_dtype"] = lambda torch, device: None
        transformers = SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock()),
            AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=Mock()),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace()),
            TrainerCallback=object, EarlyStoppingCallback=dict,
            DataCollatorForSeq2Seq=dict, Seq2SeqTrainer=None, Seq2SeqTrainingArguments=None,
            set_seed=lambda seed: None,
        )
        fast_model = SimpleNamespace(from_pretrained=Mock())
        modules = {
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda), nn=SimpleNamespace(Linear=object)),
            "datasets": SimpleNamespace(Dataset=None),
            "peft": SimpleNamespace(
                LoraConfig=dict, TaskType=SimpleNamespace(CAUSAL_LM="causal", SEQ_2_SEQ_LM="seq2seq"),
                get_peft_model=lambda model, config: model,
            ),
            "transformers": transformers,
            "unsloth": SimpleNamespace(__spec__=object(), FastLanguageModel=fast_model),
            "trl": SimpleNamespace(),
        }
        for name, module in modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        return runtime, modules

    return render


@pytest.mark.parametrize("pro", [None, {"seed": 17}])
@pytest.mark.parametrize(("model", "cuda", "module", "loader"), [
    (CAUSAL, True, "unsloth", "FastLanguageModel"),
    (CAUSAL, False, "transformers", "AutoModelForCausalLM"),
    (SEQ2SEQ, False, "transformers", "AutoModelForSeq2SeqLM"),
])
def test_model_loaders_always_require_safetensors(torch_runtime, pro, model, cuda, module, loader):
    runtime, modules = torch_runtime(model, pro, cuda=cuda)

    class ModelLoadReached(Exception):
        pass

    load = getattr(modules[module], loader).from_pretrained
    load.side_effect = ModelLoadReached
    with pytest.raises(ModelLoadReached):
        runtime["main"]()
    assert load.call_args.kwargs["use_safetensors"] is True
    assert load.call_args.kwargs["trust_remote_code"] is False


@pytest.mark.parametrize(("model", "best_model"), [
    (CAUSAL, {"load_best_model_at_end": True}), (SEQ2SEQ, {"early_stopping_patience": 2}),
    (CAUSAL, {"load_best_model_at_end": False, "early_stopping_patience": None}),
    (SEQ2SEQ, {"load_best_model_at_end": False, "early_stopping_patience": None}),
])
@pytest.mark.parametrize("metric", [{"eval_loss": 0.25}, {}], ids=["eval-loss", "missing-eval-loss"])
def test_one_step_training_evaluates_on_final_step(torch_runtime, model, best_model, metric):
    pro = {"eval_split_ratio": 0.5, "eval_steps": 5, **best_model}
    runtime, modules = torch_runtime(model, pro)
    requires_best = best_model.get("load_best_model_at_end") or best_model.get("early_stopping_patience") is not None
    transformer = modules["transformers"]
    model_stub = SimpleNamespace(
        named_modules=list, to=lambda device: model_stub,
        save_pretrained=lambda path: Path(path).mkdir(parents=True),
    )
    for loader in (transformer.AutoModelForCausalLM, transformer.AutoModelForSeq2SeqLM):
        loader.from_pretrained.return_value = model_stub
    transformer.AutoTokenizer.from_pretrained = lambda *args, **kwargs: SimpleNamespace(
        save_pretrained=lambda path: None,
    )

    class Dataset(list):
        @classmethod
        def from_list(cls, rows):
            return cls(rows)

        @classmethod
        def from_dict(cls, columns):
            return cls(columns["text"])

        def map(self, *args, **kwargs):
            return self

        def train_test_split(self, **kwargs):
            return {"train": self[:1], "test": self[1:2]}

    modules["datasets"].Dataset = Dataset
    events = []

    class Trainer:
        def __init__(self, *, args, model, callbacks, train_dataset, eval_dataset, **kwargs):
            self.args = args
            self.callbacks = callbacks
            self.state = SimpleNamespace(max_steps=1, global_step=0, log_history=[], best_model_checkpoint=None)
            assert len(train_dataset) == len(eval_dataset) == 1

        def dispatch(self, event, control, **kwargs):
            for callback in self.callbacks:
                handler = getattr(callback, event, None)
                if handler is not None:
                    handler(self.args, self.state, control, **kwargs)

        def evaluate(self):
            events.append(("evaluate", self.state.global_step))
            return metric

        def train(self):
            assert self.args.eval_strategy == "steps"
            assert self.args.eval_steps == 5
            assert self.args.load_best_model_at_end is requires_best
            if requires_best:
                assert self.args.save_strategy == "steps"
                assert self.args.save_steps == 5
            control = SimpleNamespace(should_evaluate=False, should_save=False)
            self.dispatch("on_train_begin", control)
            self.state.global_step += 1
            self.dispatch("on_step_end", control)
            if control.should_evaluate:
                self.dispatch("on_evaluate", control, metrics=self.evaluate())
            if control.should_save:
                checkpoint = Path(self.args.output_dir) / "checkpoint-1"
                checkpoint.mkdir(parents=True)
                self.state.best_model_checkpoint = str(checkpoint)
                events.append(("save", self.state.global_step))
            self.dispatch("on_train_end", control)
            return SimpleNamespace(training_loss=0.5)

    transformer.TrainingArguments = transformer.Seq2SeqTrainingArguments = SimpleNamespace
    transformer.Seq2SeqTrainer = modules["trl"].SFTTrainer = Trainer
    if requires_best and not metric:
        with pytest.raises(RuntimeError, match="DF618.*eval_loss"):
            runtime["main"]()
    else:
        runtime["main"]()
    expected = [("evaluate", 1)]
    if requires_best and metric:
        expected.append(("save", 1))
    assert events == expected


class HubEntryNotFoundError(Exception):
    pass


class HubLocalEntryNotFoundError(FileNotFoundError, HubEntryNotFoundError):
    pass


@pytest.fixture
def mlx_runtime(dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(__version__="0.32.2"))
    hub_checkpoint = tmp_path / "hub_checkpoint"
    hub_checkpoint.mkdir()
    (hub_checkpoint / "config.json").write_text("{}", encoding="utf-8")

    def download(*, repo_id, filename, revision=None):
        path = hub_checkpoint / filename
        if not path.is_file():
            raise HubEntryNotFoundError(f"{repo_id} has no {filename}")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=Mock(side_effect=download),
        snapshot_download=Mock(return_value=str(hub_checkpoint)),
    ))
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", SimpleNamespace(
        EntryNotFoundError=HubEntryNotFoundError,
        LocalEntryNotFoundError=HubLocalEntryNotFoundError,
    ))

    def render(pro, *, model=CAUSAL, revision=""):
        config = FinetuneJobConfig(model, str(dataset), "mlx", pro_config=pro, model_revision=revision)
        runtime = {}
        exec(render_mlx_training_script(config), runtime)  # noqa: S102
        runtime["ensure_dependencies"] = lambda: None
        runtime["_sample_mac_hw"] = dict
        runtime["_mlx_lm_cmd"] = lambda *args: list(args)
        runtime["subprocess"] = SimpleNamespace(
            PIPE=-1, STDOUT=-2, Popen=Mock(return_value=SimpleNamespace(stdout=[], wait=lambda: 0)),
        )
        return runtime

    return render


@pytest.mark.parametrize("row", [
    "Iter 1: Train loss 2.345, Learning Rate 2e-4, It/sec 1.2, Peak mem 2.0 GB",
    "     1    2.345 ▼      850      1.2k",
    "| 1 | 2.345 | 2.500 | 2e-4 | 1.2 | 850 | 2.0 GB |",
    "│ 1 │ 2.345 │ 2.500 │ 2e-4 │ 1.2 │ 850 │ 2.0 GB │",
    "\x1b[90m1\x1b[0m  2.345  2.500  2e-4  1.2  850  2.0 GB",
], ids=["legacy", "mlx-0.32", "ascii-pipe", "unicode-pipe", "whitespace-with-ansi"])
def test_mlx_training_stdout_reports_real_loss(mlx_runtime, tmp_path, row):
    runtime = mlx_runtime(None)
    runtime["emit"] = Mock()
    runtime["subprocess"].Popen.return_value.stdout = [
        "  iter   train_loss     tok/s     tokens\n", row + "\n", "     1    val 2.500    0.05s\n",
    ]
    runtime["main"]()
    events = [call.kwargs for call in runtime["emit"].call_args_list if call.args == ("train_step",)]
    assert [(event["step"], event["loss"]) for event in events] == [(1, 2.345)]
    summary = json.loads((tmp_path / "dataforge_out" / "training_summary.json").read_text())
    assert summary["train_loss"] == 2.345
    assert summary["loss_history"] == [{"step": 1, "loss": 2.345}]
    assert runtime["emit"].call_args.kwargs["train_loss"] == 2.345


@pytest.mark.parametrize("tag", [
    "-4bit", "-8bit", "-2bit", "-3bit", "-6bit", "_4bit", "_8bit-v2",
    "-5bit", "-mxfp4", "-nvfp4", "-MXFP4",
])
def test_mlx_explicit_no_quantization_rejects_quantized_model_ref(tag):
    config = FinetuneJobConfig(f"mlx-community/Model{tag}", "absent.jsonl", "mlx", pro_config={
        "quantization_mode": "none",
    })
    with pytest.raises(StudioError, match="quantization_mode='none'.*already-quantized") as error:
        render_mlx_training_script(config)
    assert error.value.code == "DF618"


@pytest.mark.parametrize("model_config", [
    {"quantization": {"bits": 4}},
    {"quantization": {}},
    {"quantization_config": {"bits": 4}},
    {"quantization_config": {}},
    {"text_config": {"quantization_config": {"quant_method": "mxfp4"}}},
    {"text_config": {"quantization_config": {}}},
    {"submodels": [{"quantization": {}}]},
], ids=[
    "quantization", "empty-quantization", "quantization_config", "empty-config", "nested-mxfp4",
    "nested-empty", "nested-list",
])
def test_mlx_explicit_no_quantization_rejects_quantized_checkpoint(mlx_runtime, tmp_path, model_config):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    runtime = mlx_runtime({"quantization_mode": "none"}, model=str(checkpoint))
    with pytest.raises(RuntimeError, match="^DF618: quantization_mode='none'.*already-quantized MLX checkpoint$") as error:
        runtime["main"]()
    assert isinstance(error.value.args[0], str)
    runtime["subprocess"].Popen.assert_not_called()
    assert not (tmp_path / "dataforge_out").exists()


def test_mlx_explicit_no_quantization_checks_hub_config_before_launch(mlx_runtime, tmp_path):
    (tmp_path / "hub_checkpoint" / "config.json").write_text('{"quantization": {"bits": 4}}', encoding="utf-8")
    runtime = mlx_runtime({"quantization_mode": "none"})
    with pytest.raises(RuntimeError, match="DF618: quantization_mode='none'.*already-quantized MLX checkpoint"):
        runtime["main"]()
    sys.modules["huggingface_hub"].hf_hub_download.assert_called_once_with(repo_id=CAUSAL, filename="config.json")
    runtime["subprocess"].Popen.assert_not_called()


@pytest.mark.parametrize("source", ["local", "local-sidecar-only", "hub", "pinned-hub"])
@pytest.mark.parametrize("metadata", [
    {"quant_method": "modelopt", "quantization": {"quant_algo": "NVFP4", "group_size": 16}},
    {"config_groups": {"group_0": {"weights": {"num_bits": 4}}}},
], ids=["nvfp4", "config-groups"])
def test_mlx_explicit_no_quantization_rejects_sidecar_metadata(mlx_runtime, tmp_path, source, metadata):
    checkpoint = tmp_path / "hub_checkpoint"
    revision = "a" * 40 if source == "pinned-hub" else ""
    model = str(checkpoint) if source.startswith("local") else CAUSAL
    if source == "local-sidecar-only":
        (checkpoint / "config.json").unlink()
    (checkpoint / "hf_quant_config.json").write_text(json.dumps(metadata), encoding="utf-8")
    runtime = mlx_runtime({"quantization_mode": "none"}, model=model, revision=revision)

    with pytest.raises(RuntimeError, match="^DF618: quantization_mode='none'.*already-quantized MLX checkpoint$") as error:
        runtime["main"]()

    assert isinstance(error.value.args[0], str)
    runtime["subprocess"].Popen.assert_not_called()
    hub = sys.modules["huggingface_hub"]
    if source in {"hub", "pinned-hub"}:
        revision_kw = {"revision": revision} if revision else {}
        assert hub.hf_hub_download.call_args_list == [
            call(repo_id=CAUSAL, filename="config.json", **revision_kw),
            call(repo_id=CAUSAL, filename="hf_quant_config.json", **revision_kw),
        ]
    else:
        hub.hf_hub_download.assert_not_called()
    hub.snapshot_download.assert_not_called()


@pytest.mark.parametrize("revision", ["", "a" * 40], ids=["unpinned", "pinned"])
def test_mlx_explicit_no_quantization_uses_local_checkpoint_without_hub(mlx_runtime, tmp_path, monkeypatch, revision):
    checkpoint = tmp_path / "hub_checkpoint"
    config_path = checkpoint / "config.json"
    config_path.write_text('{"quantization": null, "text_config": {}}', encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    runtime = mlx_runtime({"quantization_mode": "none"}, model=str(checkpoint), revision=revision)

    runtime["main"]()

    lora_config = json.loads((tmp_path / "dataforge_out" / "lora_config.json").read_text())
    assert lora_config["model"] == str(checkpoint)
    runtime["subprocess"].Popen.assert_called_once()


def test_mlx_explicit_no_quantization_pins_unpinned_hub_checkpoint(mlx_runtime, tmp_path):
    revision = "a1" * 20
    checkpoint = tmp_path / f"models--{CAUSAL.replace('/', '--')}" / "snapshots" / revision
    checkpoint.mkdir(parents=True)
    config_path = checkpoint / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    hub = sys.modules["huggingface_hub"]
    hub.hf_hub_download.side_effect = [str(config_path), HubEntryNotFoundError("No quantization sidecar")]
    hub.snapshot_download.return_value = str(checkpoint)
    runtime = mlx_runtime({"quantization_mode": "none"})

    runtime["main"]()

    assert hub.hf_hub_download.call_args_list == [
        call(repo_id=CAUSAL, filename="config.json"),
        call(repo_id=CAUSAL, filename="hf_quant_config.json", revision=revision),
    ]
    hub.snapshot_download.assert_called_once_with(repo_id=CAUSAL, revision=revision)
    lora_config = json.loads((tmp_path / "dataforge_out" / "lora_config.json").read_text())
    assert lora_config["model"] == str(checkpoint)
    runtime["subprocess"].Popen.assert_called_once()


@pytest.mark.parametrize("revision", ["", "a" * 40], ids=["unpinned", "pinned"])
@pytest.mark.parametrize("download_error", [PermissionError, FileNotFoundError, HubLocalEntryNotFoundError])
def test_mlx_explicit_no_quantization_propagates_sidecar_download_failure(mlx_runtime, tmp_path, download_error, revision):
    runtime = mlx_runtime({"quantization_mode": "none"}, revision=revision)
    hub = sys.modules["huggingface_hub"]
    hub.hf_hub_download.side_effect = [
        str(tmp_path / "hub_checkpoint" / "config.json"), download_error("Hub config lookup failed"),
    ]

    with pytest.raises(download_error, match="Hub config lookup failed"):
        runtime["main"]()

    revision_kw = {"revision": revision} if revision else {}
    assert hub.hf_hub_download.call_args_list == [
        call(repo_id=CAUSAL, filename="config.json", **revision_kw),
        call(repo_id=CAUSAL, filename="hf_quant_config.json", **revision_kw),
    ]
    hub.snapshot_download.assert_not_called()
    runtime["subprocess"].Popen.assert_not_called()


@pytest.mark.parametrize(("filename", "metadata"), [
    ("config.json", {"quantization": {}}),
    ("hf_quant_config.json", {"config_groups": {"group_0": {}}}),
])
def test_mlx_explicit_no_quantization_rechecks_materialized_snapshot(mlx_runtime, tmp_path, filename, metadata):
    checkpoint = tmp_path / "materialized_checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / filename).write_text(json.dumps(metadata), encoding="utf-8")
    hub = sys.modules["huggingface_hub"]
    hub.snapshot_download.return_value = str(checkpoint)
    runtime = mlx_runtime({"quantization_mode": "none"})

    with pytest.raises(RuntimeError, match="^DF618: .*already-quantized MLX checkpoint$"):
        runtime["main"]()

    hub.snapshot_download.assert_called_once_with(repo_id=CAUSAL)
    runtime["subprocess"].Popen.assert_not_called()


def test_mlx_pro_json_written_for_native_trainer(dataset, tmp_path, mlx_runtime):
    runtime = mlx_runtime(MLX_PRO)
    runtime["main"]()
    mlx_config = json.loads((tmp_path / "dataforge_out" / "lora_config.json").read_text())
    assert mlx_config["model"] == str(tmp_path / "hub_checkpoint")
    assert mlx_config["lora_parameters"] == {
        "rank": 16, "scale": 2.0, "dropout": 0.1, "keys": ["self_attn.q_proj"],
    }
    assert runtime["CONFIG"]["lora_alpha"] == 32
    metadata = json.loads((tmp_path / "dataforge_out" / "adapter" / "dataforge_adapter_meta.json").read_text())
    assert metadata["lora_alpha"] == 32
    assert (mlx_config["seed"], mlx_config["grad_accumulation_steps"], mlx_config["steps_per_eval"]) == (17, 3, 2)
    assert mlx_config["trust_remote_code"] is False
    assert mlx_config["grad_checkpoint"] is True
    assert mlx_config["optimizer"] == "sgd"
    assert mlx_config["optimizer_config"] == {"sgd": {"weight_decay": 0.02}}
    assert mlx_config["lr_schedule"] == {"name": "cosine_decay", "arguments": [0.0002, 1], "warmup": 1}
    data_dir = Path(mlx_config["data"])
    train = set((data_dir / "train.jsonl").read_text().splitlines())
    valid = set((data_dir / "valid.jsonl").read_text().splitlines())
    assert len(train) == 6 and len(valid) == 2 and train.isdisjoint(valid)
    assert mlx_config["iters"] % mlx_config["grad_accumulation_steps"] == 0
    runtime["CONFIG"]["eval_split_ratio"] = 0
    assert runtime["_prepare_mlx_dataset"](runtime["load_sft_records"](str(dataset)), data_dir) == (8, 0)
    assert not (data_dir / "valid.jsonl").exists()


@pytest.mark.parametrize(("pro", "batch_size"), [(None, 2), ({}, 2), ({"seed": 17}, 1)])
def test_mlx_default_split_batch_size_and_trust_setting(tmp_path, mlx_runtime, pro, batch_size):
    runtime = mlx_runtime(pro)
    runtime["main"]()
    config = json.loads((tmp_path / "dataforge_out" / "lora_config.json").read_text())
    assert config["model"] == CAUSAL
    hub = sys.modules["huggingface_hub"]
    hub.hf_hub_download.assert_not_called()
    hub.snapshot_download.assert_not_called()
    assert len((Path(config["data"]) / "valid.jsonl").read_text().splitlines()) == 1
    assert config["batch_size"] == batch_size
    assert config["trust_remote_code"] is False
    assert "alpha" not in config["lora_parameters"]


@pytest.mark.parametrize("version", ["0.31.3", None])
@pytest.mark.parametrize("pro", [None, {"seed": 17}])
def test_mlx_rejects_unsupported_version_before_resolve_or_launch(mlx_runtime, monkeypatch, version, pro):
    runtime = mlx_runtime(pro)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(**({"__version__": version} if version else {})))
    runtime["_resolve_and_check_model_ref"] = Mock(side_effect=AssertionError("Model must not resolve"))
    with pytest.raises(RuntimeError, match=r"DF618.*mlx-lm>=0\.32\.0") as error:
        runtime["main"]()
    assert (version or "unknown") in str(error.value)
    runtime["_resolve_and_check_model_ref"].assert_not_called()
    runtime["subprocess"].Popen.assert_not_called()
