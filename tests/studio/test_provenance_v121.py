"""Regression tests for v1.2.1 Track 3 training, resume, export, and acceptance provenance."""

from __future__ import annotations

import ast
import hashlib
import json
import struct
import zipfile
from pathlib import Path

import pytest

from dataforge_workbench.studio.checkpoint_manifest import (
    CHECKPOINT_MANIFEST_FILENAME,
    build_checkpoint_manifest,
    write_checkpoint_manifest,
)
from dataforge_workbench.studio.finetune import (
    FinetuneJobConfig,
    render_unsloth_training_script,
)
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.recipes import RecipeCapabilities, TextCausalRecipe
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.training_acceptance import run_training_acceptance_gate


def _valid_safetensors_bytes() -> bytes:
    header = json.dumps(
        {"lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0)


def test_text_recipe_hashes_dataset_bytes_and_fails_closed_when_missing(tmp_path: Path) -> None:
    ds_a = tmp_path / "dir_a" / "train.jsonl"
    ds_b = tmp_path / "dir_b" / "train.jsonl"
    ds_a.parent.mkdir(parents=True)
    ds_b.parent.mkdir(parents=True)
    payload = b'{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]}\n'
    ds_a.write_bytes(payload)
    ds_b.write_bytes(payload)
    expected_digest = f"sha256:{hashlib.sha256(payload).hexdigest()}"

    caps = RecipeCapabilities(execution_mode="local")
    plan_a = TextCausalRecipe().compile(
        bundle=FinetuneJobConfig("Qwen/Qwen2.5-0.5B-Instruct", str(ds_a), "run-a"),
        capabilities=caps,
        options={},
    )
    plan_b = TextCausalRecipe().compile(
        bundle=FinetuneJobConfig("Qwen/Qwen2.5-0.5B-Instruct", str(ds_b), "run-b"),
        capabilities=caps,
        options={},
    )
    # Identical content at different paths produces identical bundle_digest.
    assert plan_a.bundle_digest == expected_digest
    assert plan_b.bundle_digest == expected_digest

    # Changing 1 byte in dataset changes bundle_digest and plan_digest.
    ds_b.write_bytes(payload + b'{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]}\n')
    plan_changed = TextCausalRecipe().compile(
        bundle=FinetuneJobConfig("Qwen/Qwen2.5-0.5B-Instruct", str(ds_b), "run-b"),
        capabilities=caps,
        options={},
    )
    assert plan_changed.bundle_digest != expected_digest
    assert plan_changed.plan_digest != plan_a.plan_digest

    # Missing or unreadable dataset fails closed instead of hashing the path string.
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(StudioError, match="missing or unreadable"):
        TextCausalRecipe().compile(
            bundle=FinetuneJobConfig("Qwen/Qwen2.5-0.5B-Instruct", str(missing), "run-missing"),
            capabilities=caps,
            options={},
        )


def test_generated_resume_helper_fails_closed_on_missing_manifest_and_empty_actual_fields(tmp_path: Path) -> None:
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
    rev = "7ae557604adf67be50417f59c2c2f167def9a775"
    script = render_unsloth_training_script(
        FinetuneJobConfig(
            "Qwen/Qwen2.5-0.5B-Instruct",
            str(dataset),
            "resume-hardening",
            model_revision=rev,
            pro_config={"optim": "adamw_torch", "seed": 42},
        ),
        execution_mode="local",
    )
    ns: dict[str, object] = {"__name__": "test_resume_v121"}
    exec(compile(ast.parse(script), "<resume-v121>", "exec"), ns)  # noqa: S102
    config = ns["CONFIG"]  # type: ignore[assignment]
    resolve = ns["resolve_resume_checkpoint"]  # type: ignore[assignment]

    # 1. Missing checkpoint_manifest.json fails closed even when directory exists.
    no_manifest = tmp_path / "ckpt_no_manifest"
    no_manifest.mkdir()
    config["resume_from_checkpoint"] = str(no_manifest)  # type: ignore[index]
    with pytest.raises(ValueError, match="Missing required checkpoint_manifest.json"):
        resolve()  # type: ignore[operator]

    # 2. Valid manifest matching CONFIG succeeds.
    good_ckpt = tmp_path / "ckpt_good"
    good_ckpt.mkdir()
    (good_ckpt / "adapter_model.safetensors").write_bytes(_valid_safetensors_bytes())
    manifest = build_checkpoint_manifest(
        good_ckpt,
        step=5,
        recipe_id="text.causal.v1",
        dataset_digest=f"sha256:{config['dataset_sha256']}",  # type: ignore[index]
        effective_settings_digest=str(config["effective_settings_digest"]),  # type: ignore[index]
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        model_revision=rev,
    )
    write_checkpoint_manifest(good_ckpt, manifest)
    config["resume_from_checkpoint"] = str(good_ckpt)  # type: ignore[index]
    assert Path(resolve()).resolve() == good_ckpt.resolve()  # type: ignore[operator,arg-type]

    # 3. Populated expected field in CONFIG with empty/missing field in manifest MUST fail closed.
    bad_rev_manifest = build_checkpoint_manifest(
        good_ckpt,
        step=5,
        recipe_id="text.causal.v1",
        dataset_digest=f"sha256:{config['dataset_sha256']}",  # type: ignore[index]
        effective_settings_digest=str(config["effective_settings_digest"]),  # type: ignore[index]
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        model_revision="",
    )
    write_checkpoint_manifest(good_ckpt, bad_rev_manifest)
    with pytest.raises(ValueError, match="model_revision mismatch"):
        resolve()  # type: ignore[operator]

    # 4. Tampered checkpoint file fails SHA-256 verification.
    write_checkpoint_manifest(good_ckpt, manifest)
    (good_ckpt / "adapter_model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="integrity mismatch"):
        resolve()  # type: ignore[operator]


def test_service_propagates_pinned_revision_to_compare_and_export_scripts(tmp_path: Path) -> None:
    rev = "7ae557604adf67be50417f59c2c2f167def9a775"
    svc = StudioService(tmp_path / "ws")

    ft_res = svc.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        records=[{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}],
        model_revision=rev,
        execution_mode="notebook_fallback",
    )
    run_id = ft_res["run"]["run_id"]
    assert ft_res["run"]["config_summary"]["model_revision"] == rev
    # Verify SFT launch hashed dataset bytes rather than path string:
    # compiling with the same records produces the exact same plan_digest.
    ft_res_repeat = svc.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        records=[{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}],
        model_revision=rev,
        execution_mode="notebook_fallback",
    )
    assert ft_res_repeat["run"]["config_summary"]["plan_digest"] == ft_res["run"]["config_summary"]["plan_digest"]
    ft_res_diff = svc.finetune_launch(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        records=[{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "changed"}]}],
        model_revision=rev,
        execution_mode="notebook_fallback",
    )
    assert ft_res_diff["run"]["config_summary"]["plan_digest"] != ft_res["run"]["config_summary"]["plan_digest"]

    # Attach an adapter zip artifact to the finetune run.
    adapter_zip = tmp_path / "ws" / "studio" / "adapters" / run_id / "adapter.zip"
    adapter_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(adapter_zip, "w") as zf:
        zf.writestr("adapter_config.json", '{"peft_type":"LORA"}')
        zf.writestr("adapter_model.safetensors", _valid_safetensors_bytes())
    run_rec = svc._load_run(run_id)
    from dataclasses import replace
    svc._save_run(replace(run_rec, artifacts={**run_rec.artifacts, "adapter_zip_path": str(adapter_zip)}))

    cmp_res = svc.adapter_compare(run_id=run_id, prompt="Hello", execution_mode="notebook_fallback")
    cmp_script = Path(cmp_res["comparison"]["script_path"]).read_text(encoding="utf-8")
    assert f'"model_revision": "{rev}"' in cmp_script

    exp_res = svc.model_export(
        run_id=run_id,
        export_format="hf_merged",
        execution_mode="notebook_fallback",
    )
    exp_script = Path(exp_res["run"]["artifacts"]["script_path"]).read_text(encoding="utf-8")
    assert f'"model_revision": "{rev}"' in exp_script
    assert exp_res["run"]["config_summary"]["model_revision"] == rev


def test_training_acceptance_gate_rejects_non_safetensors_garbage_and_truncated_tensors(tmp_path: Path) -> None:
    out_dir = tmp_path / "adapter_out"
    out_dir.mkdir()
    (out_dir / "adapter_config.json").write_text('{"peft_type": "LORA", "r": 8}', encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen2TokenizerFast"}', encoding="utf-8")

    # Non-empty garbage bytes MUST NOT pass reload acceptance.
    weights = out_dir / "adapter_model.safetensors"
    weights.write_bytes(b"SAFETENSORS_WEIGHTS_NOT_REAL")
    bad = run_training_acceptance_gate(out_dir)
    assert bad.passed is False
    assert bad.adapter_reload_ok is False

    # Valid safetensors header whose tensor data is truncated MUST fail.
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
    weights.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00\x00")
    truncated = run_training_acceptance_gate(out_dir)
    assert truncated.passed is False
    assert truncated.adapter_reload_ok is False

    # Valid safetensors header + full tensor payload passes structural check,
    # while reload/inference remain honestly "not_checked" when no loaders run.
    weights.write_bytes(_valid_safetensors_bytes())
    good = run_training_acceptance_gate(out_dir)
    assert good.passed is True
    assert good.structure_ok is True
    assert good.structure_status == "verified"
    assert good.adapter_reload_ok is False
    assert good.adapter_reload_status == "not_checked"
    assert good.processor_reload_ok is False
    assert good.processor_reload_status == "not_checked"
    assert good.reload_status == "not_checked"
    assert good.inference_status == "not_checked"
    assert good.verification_level == "structure_only"

    verified = run_training_acceptance_gate(
        out_dir,
        adapter_loader=lambda p: {"adapter": p.name},
        processor_loader=lambda p: {"processor": p.name},
    )
    assert verified.passed is True
    assert verified.adapter_reload_ok is True
    assert verified.processor_reload_ok is True
    assert verified.reload_status == "verified"
    assert verified.inference_status == "not_checked"
    assert verified.verification_level == "reload_verified"
