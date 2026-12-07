"""Tests for preference-training scripts and Colab notebook export."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.studio.finetune import (
    FinetuneJobConfig,
    render_unsloth_training_script,
    write_unsloth_notebook,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.service import StudioService


def _config(**overrides) -> FinetuneJobConfig:
    return FinetuneJobConfig(**{
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "sft_jsonl_path": "training.jsonl",
        "output_name": "preference-run",
        **overrides,
    })


def _config_assignment(tree: ast.Module) -> ast.Assign:
    return next(
        node for node in tree.body
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "CONFIG" for target in node.targets
        )
    )


def _script_config(tree: ast.Module) -> dict:
    call = _config_assignment(tree).value
    assert isinstance(call, ast.Call)
    assert ast.unparse(call.func) == "json.loads"
    assert len(call.args) == 1 and not call.keywords
    assert isinstance(call.args[0], ast.Constant)
    return json.loads(ast.literal_eval(call.args[0]))


@pytest.mark.parametrize("objective", ["sft", "dpo", "orpo"])
@pytest.mark.parametrize("execution_mode", ["colab_api", "local"])
def test_causal_training_script_parses(objective, execution_mode):
    config = _config(training_objective=objective, beta=0.35, preference_source="dataset")
    script = render_unsloth_training_script(config, execution_mode=execution_mode)
    payload = _script_config(ast.parse(script))
    assert payload["training_objective"] == objective
    assert payload["beta"] == 0.35
    assert payload["preference_source"] == "dataset"
    assert payload["pair_trait_filter"] is None
    assert payload["resume_from_checkpoint"] is None
    assert payload["colab_gpu_fallback_order"] == list(config.colab_gpu_fallback_order)
    assert f"AUTO_INSTALL = {execution_mode == 'colab_api'}" in script
    assert f"{objective.upper()}Trainer" in script
    assert f"{objective.upper()}Config" in script
    if objective != "sft":
        assert 'beta=CONFIG["beta"]' in script
        assert "def load_preference_records(path: str)" in script
    if objective == "dpo":
        assert "from unsloth import PatchDPOTrainer" in script
        assert "PatchDPOTrainer()" in script


def test_user_strings_are_config_data():
    checkpoint = "checkpoints/checkpoint-50 'quoted'; \"double quoted\""
    trait = "friendly'\";\n..\\literal"
    config = _config(training_objective="dpo", resume_from_checkpoint=checkpoint, pair_trait_filter=trait)
    tree = ast.parse(render_unsloth_training_script(config))
    empty_tree = ast.parse(render_unsloth_training_script(_config(training_objective="dpo")))
    payload = _script_config(tree)
    assert payload["resume_from_checkpoint"] == checkpoint
    assert payload["pair_trait_filter"] == trait
    _config_assignment(tree).value = _config_assignment(empty_tree).value
    assert ast.dump(tree) == ast.dump(empty_tree)


@pytest.mark.parametrize("path", [
    "../checkpoint-50", r"good\..\checkpoint-50", "bad\0dir", "bad\npath", "\t", "bad\x7fpath",
    "~/checkpoint", r"\\server\share\checkpoint", "//server/share/checkpoint", "C:checkpoint", "a/.SeCrEtS/c",
])
def test_rejects_unsafe_checkpoint_in_config_and_generated_script(path):
    with pytest.raises(StudioError, match="resume_from_checkpoint") as error:
        _config(training_objective="dpo", resume_from_checkpoint=path)
    assert error.value.code == "DF618"

    namespace = {}
    exec(render_unsloth_training_script(_config(training_objective="dpo")), namespace)
    namespace["CONFIG"]["resume_from_checkpoint"] = path
    with pytest.raises(ValueError, match="without traversal"):
        namespace["resolve_resume_checkpoint"]()


@pytest.mark.parametrize("name", ["../escape", r"folder\name", "dir/model", "model/", "..", "C:relative", "NUL.txt"])
def test_rejects_unsafe_output_names(name):
    with pytest.raises(StudioError, match="output_name"):
        _config(output_name=name)


def test_normalizes_trait_filter():
    assert _config(pair_trait_filter="  translation\t").pair_trait_filter == "translation"
    assert _config(pair_trait_filter="  \t").pair_trait_filter is None


def test_resume_checkpoint_rejects_links_and_distinguishes_missing_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint = tmp_path / "checkpoint" / "1"
    checkpoint.mkdir(parents=True)
    try:
        (tmp_path / "linked-parent").symlink_to(checkpoint.parent, target_is_directory=True)
        (tmp_path / "linked-checkpoint").symlink_to(checkpoint, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks requires privileges on some Windows hosts")
    namespace = {}
    exec(render_unsloth_training_script(_config()), namespace)
    config = namespace["CONFIG"]
    resolve = namespace["resolve_resume_checkpoint"]
    config["fallback_resume_checkpoint"] = "previous-vm/checkpoint"
    assert resolve() is None
    config["fallback_resume_checkpoint"] = "checkpoint/1"
    assert resolve() == str(checkpoint.resolve())
    config["resume_from_checkpoint"] = "previous-vm/checkpoint"
    with pytest.raises(ValueError, match="existing checkpoint directory"):
        resolve()
    for link in ("linked-checkpoint", "linked-parent/1"):
        config["resume_from_checkpoint"] = link
        with pytest.raises(ValueError, match="symlink or reparse points"):
            resolve()


@pytest.mark.parametrize("objective", ["dpo", "orpo"])
@pytest.mark.parametrize("execution_mode", ["colab_api", "local", "local_mlx"])
def test_rejects_preference_objective_for_seq2seq(objective, execution_mode):
    config = _config(base_model="facebook/nllb-200-distilled-600M", training_objective=objective)
    message = "DPO and ORPO training are only supported for causal language models, not Seq2Seq translation models"
    with pytest.raises(StudioError, match=message) as error:
        render_unsloth_training_script(config, execution_mode=execution_mode)
    assert error.value.code == "DF618"


def test_preference_records_normalize_legacy_and_chat_rows(tmp_path):
    source = tmp_path / "preferences.jsonl"
    source.write_text("\n".join(map(json.dumps, [
        {"prompt": " Question ", "chosen": " ", "positive_response": " Preferred ", "negative_response": " Other "},
        {
            "prompt": [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Question"}],
            "chosen": [{"role": "assistant", "content": "Yes"}],
            "rejected": "No",
        },
        {"prompt": "Question", "chosen": "same", "rejected": " same "},
        {"prompt": "Question", "chosen": {"content": "not a string or list"}, "rejected": "No"},
    ])), encoding="utf-8")
    namespace = {}
    exec(render_unsloth_training_script(_config(training_objective="dpo")), namespace)
    records = namespace["load_preference_records"](str(source))
    assert len(records) == 2
    assert records[0] == {
        "prompt": [{"role": "user", "content": "Question"}],
        "chosen": [{"role": "assistant", "content": "Preferred"}],
        "rejected": [{"role": "assistant", "content": "Other"}],
    }
    assert namespace["_format_preference_record"](None, records[1]) == {
        "prompt": "system: Be brief\nuser: Question\n", "chosen": "assistant: Yes", "rejected": "assistant: No",
    }
    tokenizer = SimpleNamespace(chat_template=True)

    def chat_template(messages, *, tokenize, add_generation_prompt, enable_thinking):
        rendered = "".join(f"<{message['role']}>{message['content']}\n" for message in messages)
        return rendered + ("<assistant>" if add_generation_prompt else "")

    tokenizer.apply_chat_template = chat_template
    assert namespace["_format_preference_record"](tokenizer, records[1]) == {
        "prompt": "<system>Be brief\n<user>Question\n<assistant>", "chosen": "Yes", "rejected": "No",
    }


@pytest.mark.parametrize("objective", ["dpo", "orpo"])
def test_generated_training_uses_checkpoint_and_trainer_compatibility(tmp_path, monkeypatch, capsys, objective):
    monkeypatch.chdir(tmp_path)
    existing_checkpoint = tmp_path / "existing" / "checkpoint-50"
    existing_checkpoint.mkdir(parents=True)
    Path("training.jsonl").write_text('{"prompt":"Question","chosen":"Yes","rejected":"No"}\n', encoding="utf-8")
    calls = []
    model = SimpleNamespace(
        named_modules=lambda: [], to=lambda device: model,
        save_pretrained=lambda path: Path(path).mkdir(parents=True, exist_ok=True),
    )
    tokenizer = SimpleNamespace(save_pretrained=lambda path: None)

    def load_pretrained(*args, **kwargs):
        return model, tokenizer

    class TrainingArguments:
        def __init__(self, *, output_dir, max_length=None, max_prompt_length=512, **kwargs):
            self.output_dir = output_dir
            self.should_save = True
            assert max_prompt_length == max_length // 2 == 128
            assert kwargs["beta"] == 0.25
            assert (kwargs["save_strategy"], kwargs["save_steps"], kwargs["save_total_limit"]) == ("steps", 50, 2)

    class Trainer:
        def __init__(self, *, args, callbacks, model, train_dataset):
            self.args = args
            self.callback = callbacks[0]
            self.state = SimpleNamespace(global_step=51, max_steps=51, log_history=[])
            assert len(train_dataset) == 1

        def train(self, **kwargs):
            calls.append(kwargs)
            control = SimpleNamespace(should_save=False)
            self.callback.on_step_end(self.args, self.state, control)
            assert control.should_save
            self.callback.on_save(self.args, self.state, control)
            Path(self.args.output_dir, "checkpoint-51").mkdir(parents=True)
            self.callback.on_save(self.args, self.state, control)
            return SimpleNamespace(training_loss=0.0)

    class DPOTrainer(Trainer):
        def __init__(self, *, processing_class, callbacks, **kwargs):
            assert processing_class is tokenizer
            super().__init__(callbacks=callbacks, **kwargs)

    class ORPOTrainer(Trainer):
        def __init__(self, *, tokenizer, callbacks, **kwargs):
            assert tokenizer is loaded_tokenizer
            super().__init__(callbacks=callbacks, **kwargs)

    loaded_tokenizer = tokenizer
    for name, module in {
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: False)),
        "datasets": SimpleNamespace(Dataset=SimpleNamespace(from_list=list)),
        "peft": SimpleNamespace(LoraConfig=lambda **kwargs: None, TaskType=SimpleNamespace(CAUSAL_LM="causal"),
                                get_peft_model=lambda model, config: model),
        "transformers": SimpleNamespace(
            TrainingArguments=TrainingArguments, TrainerCallback=object,
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args, **kwargs: model),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer),
        ),
        "unsloth": SimpleNamespace(
            __spec__=object(), PatchDPOTrainer=lambda: calls.append("patched"),
            FastLanguageModel=SimpleNamespace(from_pretrained=load_pretrained, get_peft_model=lambda model, **kwargs: model),
        ),
        "trl": SimpleNamespace(DPOTrainer=DPOTrainer, DPOConfig=TrainingArguments),
        "trl.experimental.orpo": SimpleNamespace(ORPOTrainer=ORPOTrainer, ORPOConfig=TrainingArguments),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    resume = str(existing_checkpoint.relative_to(tmp_path)) if objective == "dpo" else ""
    config = _config(training_objective=objective, beta=0.25, resume_from_checkpoint=resume, max_seq_length=256)
    namespace = {}
    exec(render_unsloth_training_script(config, execution_mode="local"), namespace)
    monkeypatch.setitem(namespace, "ensure_dependencies", lambda: None)
    monkeypatch.setitem(namespace, "_select_device", lambda torch: "cuda" if objective == "dpo" else "cpu")
    monkeypatch.setitem(namespace, "_select_torch_dtype", lambda torch, device: None)
    namespace["main"]()
    if objective == "dpo":
        assert calls == ["patched", {"resume_from_checkpoint": str(existing_checkpoint.resolve())}]
    else:
        assert calls == [{}]
    lines = capsys.readouterr().out.splitlines()
    checkpoints = [json.loads(line.removeprefix("DATAFORGE_EVENT:")) for line in lines if '"checkpoint"' in line]
    saved = tmp_path / "dataforge_outputs" / config.output_name / "checkpoints" / "checkpoint-51"
    assert checkpoints == [{"stage": "checkpoint", "step": 51, "path": str(saved.resolve())}]
    resume_events = [json.loads(line.removeprefix("DATAFORGE_EVENT:")) for line in lines if '"checkpoint_resumed"' in line]
    assert resume_events == ([{"stage": "checkpoint_resumed", "path": str(existing_checkpoint.resolve())}]
                             if objective == "dpo" else [])


@pytest.mark.parametrize("count", [1, 40])
def test_service_notebook_uploads_large_preference_dataset(tmp_path, monkeypatch, count):
    service = StudioService(tmp_path)
    for index in range(count):
        service.pairs_add(trait="translation", prompt=f"Question {index}",
                          positive_response="a" * 4000, negative_response="b" * 4000)
    result = service.export_colab_notebook(base_model="test-model", training_objective="dpo", pair_trait_filter="  ")
    dataset = Path(result["preference_dataset_path"])
    inline = dataset.stat().st_size <= 256 * 1024
    assert result["dataset_inlined"] is inline is (count == 1)
    assert len(json.dumps(result).encode()) < 1024 * 1024
    cells = json.loads(result["notebook_json"])["cells"]
    dataset_cell, script = ("".join(cell["source"]) for cell in cells[2:4])
    dataset_name = _script_config(ast.parse(script))["dataset_path"]
    if inline:
        monkeypatch.chdir(tmp_path)
        exec(dataset_cell, {})
        assert Path(dataset_name).read_bytes() == dataset.read_bytes()
    else:
        assert "files.upload()" in dataset_cell
        assert dataset_name == dataset.name and dataset_name in dataset_cell
        assert "a" * 100 not in result["notebook_json"]


@pytest.mark.parametrize("location", ["external", "secrets", "symlink"])
def test_finetune_rejects_unsafe_vaccine_paths(tmp_path, monkeypatch, location):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    external_vector = tmp_path / "external-vector.json"
    external_vector.write_text("{}", encoding="utf-8")
    if location == "external":
        path = external_vector
    elif location == "secrets":
        path = workspace / ".secrets" / "vector.json"
    else:
        path = workspace / "linked-vector.json"
        try:
            path.symlink_to(external_vector)
        except OSError:
            pytest.skip("Creating symlinks requires privileges on some Windows hosts")
    service = StudioService(workspace)
    monkeypatch.setattr(service, "_load_vector", lambda _: SimpleNamespace(vector_path=str(path)))
    with pytest.raises(StudioError, match="safely read the vaccine vector"):
        service.finetune_launch(base_model="test-model", vaccine_vector_id="test-vector",
                                execution_mode="notebook_fallback", records=[{"input": "Q", "output": "A"}])


@pytest.mark.parametrize("objective", ["dpo", "orpo"])
def test_preference_notebook_schema_and_embedded_script(tmp_path, objective):
    checkpoint = "dataforge_outputs/preference-run/checkpoints/checkpoint-50"
    config = _config(training_objective=objective, beta=0.25, resume_from_checkpoint=checkpoint)
    path = write_unsloth_notebook(config, tmp_path / f"{objective}.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    assert objective.upper() in notebook["metadata"]["colab"]["name"]
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    cells = notebook["cells"]
    assert [cell["cell_type"] for cell in cells] == ["markdown", "code", "code", "code", "code"]
    assert len({cell["id"] for cell in cells}) == len(cells)
    for cell in cells:
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cell["id"])
        assert isinstance(cell["metadata"], dict)
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []

    metadata = "".join(cells[0]["source"])
    for value in (objective.upper(), "Preference dataset", "beta", "0.25", "resume_from_checkpoint", checkpoint):
        assert value in metadata
    assert "files.upload()" in "".join(cells[2]["source"])
    ast.parse("".join(cells[2]["source"]))
    runner = "".join(cells[3]["source"])
    assert "training_script.py" in runner
    runner_tree = ast.parse(runner)
    write_call = next(
        node for node in ast.walk(runner_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "write_text"
    )
    script = ast.literal_eval(write_call.args[0])
    assert _script_config(ast.parse(script))["training_objective"] == objective
    ast.parse("".join(cells[4]["source"]))
