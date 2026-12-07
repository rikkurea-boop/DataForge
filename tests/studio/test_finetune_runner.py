"""Tests for Unsloth LoRA script & 1-click Colab notebook generation."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from dataforge_workbench.studio.finetune import (
    FinetuneJobConfig,
    default_local_run_hint,
    is_seq2seq_translation_model,
    render_adapter_compare_script,
    render_model_export_script,
    render_unsloth_training_script,
    write_adapter_compare_notebook,
    write_model_export_notebook,
    write_unsloth_notebook,
)
from dataforge_workbench.studio.models import StudioError


def test_unsloth_script_parses_cleanly_and_excludes_agpl(tmp_path: Path) -> None:
    cfg = FinetuneJobConfig(
        base_model="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        sft_jsonl_path=str(tmp_path / "sft_train.jsonl"),
        output_name="qwen3b_v2",
        epochs=2,
        lora_r=16,
        learning_rate=2e-4,
        vaccine_vector_path=str(tmp_path / "persona_vaccine.json"),
    )
    script = render_unsloth_training_script(cfg)
    ast.parse(script)
    assert "FastLanguageModel" in script
    assert "SFTTrainer" in script
    assert "vaccine_attached" in script
    assert "unsloth-studio" not in script.lower()
    assert "agpl" not in script.lower()


def test_write_unsloth_notebook_produces_valid_ipynb(tmp_path: Path) -> None:
    cfg = FinetuneJobConfig(
        base_model="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        sft_jsonl_path=str(tmp_path / "sft_train.jsonl"),
        output_name="qwen3b_nb",
    )
    nb_path = write_unsloth_notebook(cfg, tmp_path / "run_unsloth.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 5
    code_joined = "".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )
    assert "unsloth-studio" not in code_joined.lower()
    assert "agpl" not in code_joined.lower()
    ast.parse("".join(nb["cells"][3]["source"]))


def test_unsloth_script_includes_bootstrap_trl_compat_and_zip_archive(tmp_path: Path) -> None:
    cfg = FinetuneJobConfig(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        sft_jsonl_path=str(tmp_path / "sft_train.jsonl"),
        output_name="qwen06b_jpvi",
        epochs=3,
        lora_r=16,
        learning_rate=3e-4,
    )
    script = render_unsloth_training_script(cfg)
    ast.parse(script)
    assert "ensure_dependencies" in script
    assert "importlib.util.find_spec" in script
    assert "importlib.invalidate_caches()" in script
    assert script.index("from unsloth import FastLanguageModel") < script.index("from transformers import TrainingArguments")
    assert "SFTConfig" in script
    assert "processing_class" in script
    assert "enable_thinking=False" in script
    assert "shutil.make_archive" in script
    assert "adapter_zip_path" in script
    assert "unsloth-studio" not in script.lower()
    assert "agpl" not in script.lower()


def test_adapter_compare_script_and_notebook_are_valid_and_license_clean(tmp_path: Path) -> None:
    tricky_prompt = 'Dịch sang tiếng Việt:\n\t"xin chào"\n\\backslash\\\n"""triple"""'
    script = render_adapter_compare_script(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        adapter_zip_path=str(tmp_path / "ft_adapter.zip"),
        prompt=tricky_prompt,
    )
    tree = ast.parse(script)
    cfg_node = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CONFIG"
    )
    assert isinstance(cfg_node, ast.Call)
    cfg_parsed = json.loads(ast.literal_eval(cfg_node.args[0]))
    assert cfg_parsed["prompt"] == tricky_prompt
    assert "if tokenizer.pad_token_id is not None" in script
    assert "is_relative_to" in script
    assert "PeftModel.from_pretrained" in script
    assert "adapter_comparison_completed" in script
    assert "unsloth-studio" not in script.lower()
    assert "agpl" not in script.lower()

    train_script = render_unsloth_training_script(
        FinetuneJobConfig(
            base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
            sft_jsonl_path=str(tmp_path / 'sft\n"quote".jsonl'),
            output_name="run_cfg_test",
        )
    )
    train_tree = ast.parse(train_script)
    train_cfg_node = next(
        n.value
        for n in train_tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CONFIG"
    )
    assert isinstance(train_cfg_node, ast.Call)
    assert json.loads(ast.literal_eval(train_cfg_node.args[0]))["output_name"] == "run_cfg_test"

    nb_path = write_adapter_compare_notebook(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        adapter_zip_path=str(tmp_path / "ft_adapter.zip"),
        prompt=tricky_prompt,
        destination=tmp_path / "adapter_eval.ipynb",
    )
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4
    ast.parse("".join(nb["cells"][3]["source"]))
    code_joined = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "unsloth-studio" not in code_joined.lower()
    assert "agpl" not in code_joined.lower()


def test_nllb_seq2seq_training_and_compare_scripts_render_cleanly(tmp_path: Path) -> None:
    assert is_seq2seq_translation_model("facebook/nllb-200-distilled-600M") is True
    assert is_seq2seq_translation_model("unsloth/Qwen3-0.6B-unsloth-bnb-4bit") is False

    cfg = FinetuneJobConfig(
        base_model="facebook/nllb-200-distilled-600M",
        sft_jsonl_path=str(tmp_path / "jp_vi.jsonl"),
        output_name="nllb600m_jpvi",
        epochs=3,
        lora_r=16,
        learning_rate=3e-4,
    )
    train_script = render_unsloth_training_script(cfg)
    train_tree = ast.parse(train_script)
    train_cfg = next(
        n.value
        for n in train_tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CONFIG"
    )
    assert isinstance(train_cfg, ast.Call)
    parsed_train_cfg = json.loads(ast.literal_eval(train_cfg.args[0]))
    assert parsed_train_cfg["src_lang"] == "jpn_Jpan"
    assert parsed_train_cfg["tgt_lang"] == "vie_Latn"
    assert "AutoModelForSeq2SeqLM" in train_script
    assert "Seq2SeqTrainer" in train_script
    assert "TaskType.SEQ_2_SEQ_LM" in train_script
    assert "unsloth" not in train_script.lower()

    compare_prompt = 'Instruction:\nDịch câu tiếng Nhật sau sang tiếng Việt tự nhiên:\nわたしがいなくて淋しいと思った？\n\nResponse:'
    compare_script = render_adapter_compare_script(
        base_model="facebook/nllb-200-distilled-600M",
        adapter_zip_path=str(tmp_path / "nllb_adapter.zip"),
        prompt=compare_prompt,
    )
    compare_tree = ast.parse(compare_script)
    cmp_cfg = next(
        n.value
        for n in compare_tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CONFIG"
    )
    assert isinstance(cmp_cfg, ast.Call)
    assert json.loads(ast.literal_eval(cmp_cfg.args[0]))["prompt"] == compare_prompt
    assert "forced_bos_token_id" in compare_script
    assert "extract_source_text" in compare_script
    assert "_prune_incompatible_torchao" in train_script
    assert "_prune_incompatible_torchao" in compare_script
    assert "unsloth" not in compare_script.lower()

    nb_path = write_unsloth_notebook(cfg, tmp_path / "run_nllb.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    ast.parse("".join(nb["cells"][3]["source"]))
    assert "unsloth" not in "".join(nb["cells"][1]["source"]).lower()


def test_telemetry_callback_batch_compare_and_model_export_scripts(tmp_path: Path) -> None:
    cfg = FinetuneJobConfig(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        sft_jsonl_path=str(tmp_path / "train.jsonl"),
        output_name="qwen_tele",
    )
    train_script = render_unsloth_training_script(cfg)
    ast.parse(train_script)
    assert "_build_telemetry_callback" in train_script
    assert '"train_step"' in train_script

    batch_prompts = ["Question 1", "Question 2"]
    cmp_causal = render_adapter_compare_script(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        adapter_zip_path=str(tmp_path / "adp.zip"),
        prompt=batch_prompts[0],
        prompts=batch_prompts,
    )
    ast.parse(cmp_causal)
    assert '"batch_results"' in cmp_causal
    assert "Question 2" in cmp_causal

    cmp_nllb = render_adapter_compare_script(
        base_model="facebook/nllb-200-distilled-600M",
        adapter_zip_path=str(tmp_path / "nllb.zip"),
        prompt=batch_prompts[0],
        prompts=batch_prompts,
    )
    ast.parse(cmp_nllb)
    assert '"batch_results"' in cmp_nllb

    gguf_script = render_model_export_script(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        export_format="gguf_q4_k_m",
        adapter_zip_name="adp.zip",
        vector_json_name="vec.json",
        bake_mode="bias_shift",
        alpha=10.0,
        output_name="qwen-vi-bullets",
    )
    ast.parse(gguf_script)
    assert "save_pretrained_gguf" in gguf_script
    assert "Modelfile" in gguf_script
    assert "bias_shift" in gguf_script
    assert "ollama create qwen-vi-bullets" in default_local_run_hint(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        export_format="gguf_q4_k_m",
        output_name="qwen-vi-bullets",
    )

    nllb_export_script = render_model_export_script(
        base_model="facebook/nllb-200-distilled-600M",
        export_format="hf_merged",
        adapter_zip_name="nllb.zip",
        output_name="nllb-vi",
    )
    ast.parse(nllb_export_script)
    assert "AutoModelForSeq2SeqLM" in nllb_export_script
    assert "ct2-transformers-converter" in nllb_export_script
    assert "DATAFORGE_LOCAL_MODE" in nllb_export_script
    assert "ZIP_STORED" in nllb_export_script
    assert "allowZip64=True" in nllb_export_script
    assert "shutil.make_archive" not in nllb_export_script

    with pytest.raises(StudioError, match="hf_merged"):
        render_model_export_script(
            base_model="facebook/nllb-200-distilled-600M",
            export_format="gguf_q4_k_m",
            adapter_zip_name="nllb.zip",
        )
    with pytest.raises(StudioError, match="CausalLM"):
        render_model_export_script(
            base_model="facebook/nllb-200-distilled-600M",
            export_format="hf_merged",
            adapter_zip_name="nllb.zip",
            vector_json_name="vec.json",
            bake_mode="bias_shift",
        )

    exp_nb = write_model_export_notebook(
        base_model="unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
        destination=tmp_path / "export.ipynb",
        export_format="gguf_q4_k_m",
        adapter_zip_name="adp.zip",
        output_name="qwen-vi",
    )
    parsed_nb = json.loads(exp_nb.read_text(encoding="utf-8"))
    assert parsed_nb["nbformat"] == 4
    ast.parse("".join(parsed_nb["cells"][3]["source"]))


def test_telemetry_callback_includes_hardware_and_progress_fields(tmp_path: Path) -> None:
    from dataforge_workbench.studio.finetune import _render_train_telemetry_callback

    helper = _render_train_telemetry_callback()
    ast.parse(helper)
    assert "train_begin" in helper
    assert "vram_used_gb" in helper
    assert "ram_used_gb" in helper
    assert "disk_free_gb" in helper
    assert "eta_s" in helper
    assert "learning_rate" in helper


def test_model_export_script_resolves_unsloth_gguf_dict_and_fails_fast_non_cuda(tmp_path: Path) -> None:
    gguf_script = render_model_export_script(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        export_format="gguf_q4_k_m",
        adapter_zip_name="adp.zip",
        output_name="qwen-gguf",
    )
    ast.parse(gguf_script)
    assert 'save_res.get("gguf_files")' in gguf_script
    assert 'save_res.get("gguf_directory")' in gguf_script
    assert '.unsloth-intermediate' in gguf_script
    assert gguf_script.index('CONFIG["export_format"] != "hf_merged"') < gguf_script.index("AutoModelForCausalLM.from_pretrained")


def test_mlx_training_compare_and_export_scripts_valid_ast_and_guards(tmp_path: Path) -> None:
    cfg = FinetuneJobConfig(
        base_model="Qwen/Qwen2.5-3B-Instruct",
        sft_jsonl_path=str(tmp_path / "train.jsonl"),
        output_name="qwen_mlx",
        epochs=2,
        lora_r=16,
        learning_rate=1e-4,
        lisa_layers=6,
    )
    train_mlx = render_unsloth_training_script(cfg, execution_mode="local_mlx")
    ast.parse(train_mlx)
    assert "AUTO_INSTALL = False" in train_mlx
    assert "unsloth" not in train_mlx.lower()
    assert "mlx_lm" in train_mlx
    assert '"fine_tune_type": "lora"' in train_mlx
    assert "DATAFORGE_EVENT:" in train_mlx

    cmp_mlx = render_adapter_compare_script(
        base_model="Qwen/Qwen2.5-3B-Instruct",
        adapter_zip_path="adp.zip",
        prompt="Explain MLX",
        prompts=["Explain MLX", "Compare MPS"],
        execution_mode="local_mlx",
    )
    ast.parse(cmp_mlx)
    assert "AUTO_INSTALL = False" in cmp_mlx
    assert "unsloth" not in cmp_mlx.lower()
    assert "mlx_lm.load" in cmp_mlx
    assert "adapter_comparison_completed" in cmp_mlx

    for fmt in ("mlx_4bit", "mlx_8bit", "hf_merged"):
        exp_mlx = render_model_export_script(
            base_model="Qwen/Qwen2.5-3B-Instruct",
            export_format=fmt,
            adapter_zip_name="adp.zip",
            output_name="qwen_mlx_out",
            execution_mode="local_mlx",
        )
        ast.parse(exp_mlx)
        assert "AUTO_INSTALL = False" in exp_mlx
        assert "model_exported" in exp_mlx

    # Reject invalid combinations for MLX
    nllb_cfg = FinetuneJobConfig(
        base_model="facebook/nllb-200-distilled-600M",
        sft_jsonl_path=str(tmp_path / "nllb.jsonl"),
        output_name="nllb_mlx",
    )
    with pytest.raises(StudioError, match="CausalLM"):
        render_unsloth_training_script(nllb_cfg, execution_mode="local_mlx")

    with pytest.raises(StudioError, match="GGUF"):
        render_model_export_script(
            base_model="Qwen/Qwen2.5-3B-Instruct",
            export_format="gguf_q4_k_m",
            adapter_zip_name="adp.zip",
            execution_mode="local_mlx",
        )

    with pytest.raises(StudioError, match="Apple Silicon"):
        render_model_export_script(
            base_model="Qwen/Qwen2.5-3B-Instruct",
            export_format="mlx_4bit",
            adapter_zip_name="adp.zip",
            execution_mode="colab_api",
        )

    with pytest.raises(StudioError, match="baking"):
        render_model_export_script(
            base_model="Qwen/Qwen2.5-3B-Instruct",
            export_format="mlx_4bit",
            adapter_zip_name="adp.zip",
            vector_json_name="vec.json",
            bake_mode="orthogonalize",
            execution_mode="local_mlx",
        )




