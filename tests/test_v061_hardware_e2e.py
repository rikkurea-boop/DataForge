"""Verification tests for DataForge v0.6.1 Gói 2: Hardware E2E P0 remediation (HW-01..18)."""

from __future__ import annotations

import ast
import hashlib
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.studio.bundles import MultimodalBundleStore, MultimodalSample
from dataforge_workbench.studio.checkpoint_manifest import (
    CHECKPOINT_MANIFEST_FILENAME,
    build_checkpoint_manifest,
    verify_checkpoint_manifest,
    write_checkpoint_manifest,
)
from dataforge_workbench.studio.checkpoint_store import CheckpointStore
from dataforge_workbench.studio.compute import ColabComputeBackend, ComputeLaunchRequest
from dataforge_workbench.studio.finetune import (
    FinetuneJobConfig,
    render_unsloth_training_script,
)
from dataforge_workbench.studio.finetune_mlx import render_mlx_training_script
from dataforge_workbench.studio.models import ColabConfig, StudioError
from dataforge_workbench.studio.preflight import estimate_training_vram
from dataforge_workbench.studio.recipes import (
    OutputManifestSpec,
    RecipeCapabilities,
    verify_output_manifest,
)
from dataforge_workbench.studio.recipes_vlm import TrlVlmSftRecipe
from dataforge_workbench.studio.recipes_whisper import WhisperLoraRecipe
from dataforge_workbench.studio.resume_contract import (
    ResumeExpectation,
    resolve_resume_decision,
    verify_colab_fallback_resume,
)
from dataforge_workbench.studio.runtime_settings import (
    TRUST_LOCAL_VERIFIED,
    TRUST_REMOTE_SELF_REPORTED,
    compute_runtime_effective_settings,
    reconcile_runtime_digest,
)
from dataforge_workbench.studio.split_guard import (
    assert_disjoint_splits,
    guard_mlx_train_val_split,
)
from dataforge_workbench.studio.training_acceptance import run_training_acceptance_gate


def _write_png(path: Path, intensity: int = 128) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", 16, 16, 8, 0, 0, 0, 0)
    scanlines = (b"\x00" + bytes([intensity]) * 16) * 16
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b"")
    )


def _write_wav(path: Path, frames: int = 1600) -> None:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<h", 42) * frames)
    path.write_bytes(buf.getvalue())


def _create_sample_checkpoint(
    directory: Path,
    *,
    step: int = 10,
    recipe_id: str = "text.causal.v1",
    plan_digest: str = "sha256:" + "a" * 64,
    dataset_digest: str = "sha256:" + "b" * 64,
    effective_settings_digest: str = "sha256:" + "c" * 64,
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    provenance_trust: str = "local_verified",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16}),
        encoding="utf-8",
    )
    (directory / "adapter_model.safetensors").write_bytes(b"SAFETENSORS_HEADER_BYTES" + bytes([step]))
    manifest = build_checkpoint_manifest(
        directory,
        step=step,
        recipe_id=recipe_id,
        plan_digest=plan_digest,
        dataset_digest=dataset_digest,
        effective_settings_digest=effective_settings_digest,
        base_model=base_model,
        provenance_trust=provenance_trust,
    )
    write_checkpoint_manifest(directory, manifest)
    return directory


def test_checkpoint_manifest_and_store_verify_tamper_and_isolate_inodes(tmp_path: Path) -> None:
    ckpt_src = _create_sample_checkpoint(
        tmp_path / "ckpt_10",
        step=10,
        provenance_trust="remote_self_reported",
    )
    manifest = verify_checkpoint_manifest(ckpt_src, require_local_verification=False)
    assert manifest.provenance_trust == "remote_self_reported"

    # Local re-verification upgrades remote_self_reported trust to remote_digest_verified after SHA-256 re-hash.
    locally_verified = verify_checkpoint_manifest(ckpt_src, require_local_verification=True)
    assert locally_verified.provenance_trust == "remote_digest_verified"

    store = CheckpointStore(tmp_path / "ckpt_store")
    stored_dir = store.put(ckpt_src, manifest)
    assert (stored_dir / CHECKPOINT_MANIFEST_FILENAME).is_file()
    # Red-Team 2/3 #3: Never use hardlinks in CheckpointStore.
    assert (stored_dir / "adapter_model.safetensors").stat().st_ino != (
        ckpt_src / "adapter_model.safetensors"
    ).stat().st_ino

    # Second checkpoint at higher step is selected by latest_compatible.
    ckpt_20 = _create_sample_checkpoint(tmp_path / "ckpt_20", step=20)
    manifest_20 = verify_checkpoint_manifest(ckpt_20)
    store.put(ckpt_20, manifest_20)

    latest = store.latest_compatible(
        plan_digest=manifest_20.plan_digest,
        dataset_digest=manifest_20.dataset_digest,
        base_model=manifest_20.base_model,
    )
    assert latest is not None
    assert latest[1].step == 20

    # Binding mismatch fails closed.
    with pytest.raises(StudioError, match="plan_digest mismatch"):
        verify_checkpoint_manifest(stored_dir, expected_plan_digest="sha256:" + "f" * 64)

    # Tampered file byte fails closed.
    (ckpt_src / "adapter_model.safetensors").write_bytes(b"TAMPERED")
    with pytest.raises(StudioError, match="integrity mismatch"):
        verify_checkpoint_manifest(ckpt_src)

    # Extra unexpected file in checkpoint fails closed.
    (stored_dir / "sneaky.bin").write_bytes(b"extra")
    with pytest.raises(StudioError, match="Unexpected extra file"):
        verify_checkpoint_manifest(stored_dir)


def test_resume_contract_and_colab_strict_fallback_fail_closed(tmp_path: Path) -> None:
    ckpt = _create_sample_checkpoint(tmp_path / "checkpoint-12")
    expectation = ResumeExpectation(
        recipe_id="text.causal.v1",
        plan_digest="sha256:" + "a" * 64,
        dataset_digest="sha256:" + "b" * 64,
        effective_settings_digest="sha256:" + "c" * 64,
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
    )
    ok = resolve_resume_decision(str(ckpt), expectation=expectation)
    assert ok.mode == "resume" and ok.manifest is not None and ok.manifest.step == 10

    # HW-01: Missing explicit OR strict fallback fails closed (no silent restart from scratch).
    missing = str(tmp_path / "missing-ckpt")
    with pytest.raises(StudioError, match="refusing silent restart"):
        resolve_resume_decision(missing, expectation=expectation)
    with pytest.raises(StudioError, match="Fallback resume checkpoint is missing"):
        resolve_resume_decision(None, fallback_checkpoint=missing, expectation=expectation)

    # HW-02: Mismatched dataset_digest fails closed.
    bad_expectation = ResumeExpectation(dataset_digest="sha256:" + "9" * 64)
    with pytest.raises(StudioError, match="dataset_digest mismatch"):
        resolve_resume_decision(str(ckpt), expectation=bad_expectation)

    # Rendered training resume helper obeys strict_resume + checkpoint_manifest.json bindings.
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"hello"}\n', encoding="utf-8")
    script = render_unsloth_training_script(
        FinetuneJobConfig("Qwen/Qwen2.5-0.5B-Instruct", str(dataset), "run-resume"),
        execution_mode="local",
    )
    ns: dict[str, object] = {"__name__": "test_resume_helper"}
    exec(compile(ast.parse(script), "<unsloth-test>", "exec"), ns)  # noqa: S102
    ns["CONFIG"]["strict_resume"] = True  # type: ignore[index]
    ns["CONFIG"]["fallback_resume_checkpoint"] = missing  # type: ignore[index]
    with pytest.raises(ValueError, match="existing checkpoint directory"):
        ns["resolve_resume_checkpoint"]()  # type: ignore[operator]

    # Verify manifest mismatch rejects inside generated script helper too.
    ns["CONFIG"]["resume_from_checkpoint"] = str(ckpt)  # type: ignore[index]
    ns["CONFIG"]["dataset_sha256"] = "9" * 64  # type: ignore[index]
    with pytest.raises(ValueError, match="dataset_digest mismatch"):
        ns["resolve_resume_checkpoint"]()  # type: ignore[operator]

    # ColabComputeBackend strict_resume_on_fallback=True blocks silent fallback completion.
    class _SilentRestartClient:
        def create_runtime(self, key, *, fallback_specs=None):
            gpu = key["accelerator"]
            return {"name": gpu, "connectionInfo": {"url": "https://runtime.test", "gpu": gpu}}

        def execute_code_on_jupyter(self, info, _script, *, job_tag, on_event):
            if info["gpu"] == "A100":
                on_event({"stage": "checkpoint", "checkpoint_path": "/content/drive/checkpoint-12"})
                raise StudioError("DF099", "Runtime preempted and disconnected")
            return {"events": [{"stage": "training_completed"}], "stdout": "ok"}

        def delete_runtime(self, _name: str) -> None:
            return None

    with pytest.raises(StudioError, match="Colab fallback did not confirm checkpoint resume"):
        verify_colab_fallback_resume(
            {"fallback_triggered": True, "last_checkpoint": "/content/ckpt-12", "resumed_checkpoint": None},
        )

    backend = ColabComputeBackend(
        get_config=lambda: ColabConfig(colab_gpu_fallback_order=("A100", "T4")),
        token_store=SimpleNamespace(),
        client_factory_getter=lambda: lambda _tok: _SilentRestartClient(),
    )
    with pytest.raises(StudioError, match="Colab fallback did not confirm checkpoint resume"):
        backend.launch(
            ComputeLaunchRequest(
                script=script,
                runtime_spec="gpu_a100",
                allow_gpu_fallback=True,
                strict_resume_on_fallback=True,
                extra={"token": "oauth-fixture"},
            )
        )


def test_runtime_settings_digest_and_mlx_split_guard(tmp_path: Path) -> None:
    dataset_sha = "a" * 64
    planned = {"batch_size": 4, "max_seq_length": 2048, "epochs": 2}
    local = reconcile_runtime_digest(
        planned,
        reported_overrides={"batch_size": 1, "max_seq_length": 1024},
        dataset_sha256=dataset_sha,
        planned_digest="sha256:" + "0" * 64,
        execution_mode="local_mlx",
    )
    assert local.trust_level == TRUST_LOCAL_VERIFIED
    assert local.drifted is True
    assert local.clamped_fields["batch_size"]["planned"] == 4
    assert local.clamped_fields["batch_size"]["effective"] == 1
    assert local.runtime_digest.startswith("sha256:")

    remote = reconcile_runtime_digest(
        planned,
        reported_overrides={"batch_size": 2},
        dataset_sha256=dataset_sha,
        execution_mode="colab_api",
    )
    assert remote.trust_level == TRUST_REMOTE_SELF_REPORTED
    unchanged = compute_runtime_effective_settings(
        planned_settings=planned,
        actual_overrides={},
        dataset_sha256=dataset_sha,
    )
    assert unchanged.drifted is False
    assert unchanged.runtime_digest != local.runtime_digest

    # HW-09: 1-row MLX dataset must NOT duplicate row into valid.jsonl.
    train_one, valid_one = guard_mlx_train_val_split(['{"text": "only-row"}'])
    assert len(train_one) == 1 and valid_one == []

    # Duplicate rows stay in the same group; disjoint splits enforced.
    dup_rows = ['{"text": "dup"}', '{"text": "dup"}', '{"text": "unique"}']
    t_split, v_split = guard_mlx_train_val_split(dup_rows)
    assert_disjoint_splits(t_split, v_split)

    with pytest.raises(StudioError, match="split leakage detected"):
        assert_disjoint_splits(['{"text": "same"}'], ['{"text": "same"}'])

    # Verify rendered MLX runner enforces empty valid.jsonl for 1-row dataset.
    ds = tmp_path / "one.jsonl"
    ds.write_text('{"text": "single"}\n', encoding="utf-8")
    mlx_script = render_mlx_training_script(
        FinetuneJobConfig("Qwen/Qwen2.5-0.5B-Instruct", str(ds), "mlx-one"),
    )
    ns: dict[str, object] = {"__name__": "test_mlx_split"}
    exec(compile(ast.parse(mlx_script), "<mlx-test>", "exec"), ns)  # noqa: S102
    data_dir = tmp_path / "mlx_data"
    t_cnt, v_cnt = ns["_prepare_mlx_dataset"]([{"text": "single"}], data_dir)  # type: ignore[operator]
    assert (t_cnt, v_cnt) == (1, 0)
    assert not (data_dir / "valid.jsonl").exists()


def test_training_acceptance_gate_decouples_oom_smoke_from_reload_pass(tmp_path: Path) -> None:
    out_dir = tmp_path / "adapter"
    out_dir.mkdir()
    config_bytes = json.dumps({"peft_type": "LORA", "r": 8}).encode("utf-8")
    st_header = json.dumps({"lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode("utf-8")
    weights_bytes = struct.pack("<Q", len(st_header)) + st_header + struct.pack("<f", 1.0)
    tok_bytes = json.dumps({"tokenizer_class": "Qwen2TokenizerFast"}).encode("utf-8")
    (out_dir / "adapter_config.json").write_bytes(config_bytes)
    (out_dir / "adapter_model.safetensors").write_bytes(weights_bytes)
    (out_dir / "tokenizer_config.json").write_bytes(tok_bytes)

    def _sha(data: bytes) -> str:
        return f"sha256:{hashlib.sha256(data).hexdigest()}"

    manifest = {
        "bundle_digest": "sha256:" + "1" * 64,
        "plan_digest": "sha256:" + "2" * 64,
        "files": [
            {"rel_path": "adapter_config.json", "sha256": _sha(config_bytes), "byte_size": len(config_bytes)},
            {"rel_path": "adapter_model.safetensors", "sha256": _sha(weights_bytes), "byte_size": len(weights_bytes)},
            {"rel_path": "tokenizer_config.json", "sha256": _sha(tok_bytes), "byte_size": len(tok_bytes)},
        ],
    }
    (out_dir / "output_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Red-Team 2/3 #2: CUDA OOM during smoke inference MUST NOT fail reload gate or touch adapter!
    def _oom_smoke(_adapter, _proc):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    result = run_training_acceptance_gate(
        out_dir,
        adapter_loader=lambda p: {"loaded": p.name},
        processor_loader=lambda p: {"tok": p.name},
        smoke_runner=_oom_smoke,
    )
    assert result.passed is True
    assert result.adapter_reload_ok is True
    assert result.processor_reload_ok is True
    assert result.smoke_inference_status == "oom_skipped"
    assert result.smoke_inference_warning is not None
    assert (out_dir / "adapter_model.safetensors").read_bytes() == weights_bytes

    # verify_output_manifest(require_acceptance_reload=True) passes & records acceptance.
    verified = verify_output_manifest(
        out_dir,
        OutputManifestSpec(required_files=("adapter_config.json", "adapter_model.safetensors")),
        expected_bundle_digest=manifest["bundle_digest"],
        expected_plan_digest=manifest["plan_digest"],
        require_acceptance_reload=True,
    )
    assert verified["verified"] is True
    assert verified["acceptance"]["passed"] is True

    # Missing adapter weights fails reload gate closed.
    (out_dir / "adapter_model.safetensors").unlink()
    failed = run_training_acceptance_gate(out_dir)
    assert failed.passed is False and failed.adapter_reload_ok is False


def test_preflight_covers_multi_image_vlm_dpo_orpo_and_whisper_duration() -> None:
    single_img = estimate_training_vram(
        base_model="Qwen/Qwen2.5-VL-7B-Instruct",
        target_family="vlm",
        quantization_mode="4bit",
        gradient_checkpointing="standard",
        max_pixels=500_000,
        images_per_sample=1,
        available_vram_gb=24.0,
    )
    multi_img = estimate_training_vram(
        base_model="Qwen/Qwen2.5-VL-7B-Instruct",
        target_family="vlm",
        quantization_mode="4bit",
        gradient_checkpointing="standard",
        max_pixels=500_000,
        images_per_sample=4,
        available_vram_gb=24.0,
    )
    assert multi_img["max_gb"] > single_img["max_gb"]
    assert any("4 images" in note for note in multi_img["assumptions"])

    sft = estimate_training_vram(
        base_model="Qwen/Qwen2.5-7B-Instruct",
        target_family="text_causal",
        quantization_mode="4bit",
        gradient_checkpointing="standard",
        objective="sft",
    )
    orpo = estimate_training_vram(
        base_model="Qwen/Qwen2.5-7B-Instruct",
        target_family="text_causal",
        quantization_mode="4bit",
        gradient_checkpointing="standard",
        objective="orpo",
    )
    dpo = estimate_training_vram(
        base_model="Qwen/Qwen2.5-7B-Instruct",
        target_family="text_causal",
        quantization_mode="4bit",
        gradient_checkpointing="standard",
        objective="dpo",
    )
    assert dpo["max_gb"] > orpo["max_gb"] > sft["max_gb"]

    short_whisper = estimate_training_vram(
        base_model="openai/whisper-large-v3",
        target_family="whisper",
        quantization_mode="none",
        gradient_checkpointing="standard",
        audio_duration_s=20.0,
    )
    long_whisper = estimate_training_vram(
        base_model="openai/whisper-large-v3",
        target_family="whisper",
        quantization_mode="none",
        gradient_checkpointing="standard",
        audio_duration_s=90.0,
    )
    assert long_whisper["max_gb"] > short_whisper["max_gb"]

    bad_obj = estimate_training_vram(
        base_model="Qwen/Qwen2.5-7B-Instruct",
        quantization_mode="4bit",
        gradient_checkpointing="standard",
        objective="rlhf_unknown",
    )
    assert bad_obj["status"] == "unknown"


def test_whisper_and_vlm_recipes_enforce_durable_checkpoints_resume_and_digests(tmp_path: Path) -> None:
    # 1. Whisper turbo + translate rejected at compile time (HW-16).
    with MultimodalBundleStore.for_workspace(tmp_path / "ws_audio") as store:
        wav = tmp_path / "sample.wav"
        _write_wav(wav)
        asset = store.register_asset(wav, media_type="audio/wav")
        audio_manifest = store.build_bundle(
            [
                MultimodalSample(
                    sample_id="a-1",
                    split="train",
                    split_group="g-1",
                    messages=(
                        {"role": "user", "content": [{"type": "audio", "rel_path": "audio/sample.wav", "asset_digest": asset.asset_digest}]},
                        {"role": "assistant", "content": [{"type": "text", "text": "Xin chào"}]},
                    ),
                )
            ],
            modality="audio_stt",
        )

    whisper_opts = {
        "base_model": "openai/whisper-large-v3-turbo",
        "model_revision": "a" * 40,
        "output_name": "whisper-out",
        "language": "vi",
        "whisper_task": "translate",
    }
    with pytest.raises(StudioError, match="Whisper turbo checkpoints do not support translate"):
        WhisperLoraRecipe().compile(
            bundle=audio_manifest,
            capabilities=RecipeCapabilities(execution_mode="local"),
            options=whisper_opts,
        )

    # Whisper transcribe + resume_from_checkpoint compiles and enforces durable checkpoints dir.
    ckpt_path = tmp_path / "whisper_ckpt"
    whisper_plan = WhisperLoraRecipe().compile(
        bundle=audio_manifest,
        capabilities=RecipeCapabilities(execution_mode="local"),
        options={
            "base_model": "openai/whisper-large-v3",
            "model_revision": "a" * 40,
            "output_name": "whisper-out",
            "language": "vi",
            "whisper_task": "transcribe",
            "resume_from_checkpoint": str(ckpt_path),
        },
    )
    _create_sample_checkpoint(
        ckpt_path,
        base_model="openai/whisper-large-v3",
        dataset_digest=audio_manifest.bundle_digest,
        effective_settings_digest=str(whisper_plan.options["effective_settings_digest"]),
    )
    assert 'output_root / "checkpoints"' in whisper_plan.script_text
    whisper_ns: dict[str, object] = {"__name__": "test_whisper_resume"}
    exec(compile(ast.parse(whisper_plan.script_text), "<whisper-test>", "exec"), whisper_ns)  # noqa: S102
    assert whisper_ns["_resolve_whisper_resume_checkpoint"]() == str(ckpt_path.resolve())  # type: ignore[operator]
    whisper_ns["CONFIG"]["effective_settings_digest"] = "sha256:" + "f" * 64  # type: ignore[index]
    with pytest.raises(ValueError, match="effective_settings_digest mismatch"):
        whisper_ns["_resolve_whisper_resume_checkpoint"]()  # type: ignore[operator]
    whisper_ns["CONFIG"]["resume_from_checkpoint"] = str(tmp_path / "nonexistent-whisper-ckpt")  # type: ignore[index]
    with pytest.raises(ValueError, match="refusing silent restart"):
        whisper_ns["_resolve_whisper_resume_checkpoint"]()  # type: ignore[operator]

    # 2. VLM effective_settings_digest + fail-closed resume_from_checkpoint (HW-04, HW-12/18).
    with MultimodalBundleStore.for_workspace(tmp_path / "ws_vlm") as vlm_store:
        png = tmp_path / "img.png"
        _write_png(png)
        img_asset = vlm_store.register_asset(png, media_type="image/png")
        vlm_manifest = vlm_store.build_bundle(
            [
                MultimodalSample(
                    sample_id="v-1",
                    split="train",
                    split_group="vg-1",
                    messages=(
                        {"role": "user", "content": [{"type": "image", "rel_path": "images/img.png", "asset_digest": img_asset.asset_digest}]},
                        {"role": "assistant", "content": "OK"},
                    ),
                )
            ],
            modality="vlm",
        )

    vlm_ckpt = tmp_path / "vlm_ckpt"
    vlm_plan = TrlVlmSftRecipe().compile(
        bundle=vlm_manifest,
        capabilities=RecipeCapabilities(execution_mode="local"),
        options={
            "base_model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "model_revision": "b" * 40,
            "output_name": "vlm-out",
            "resume_from_checkpoint": str(vlm_ckpt),
        },
    )
    _create_sample_checkpoint(
        vlm_ckpt,
        base_model="Qwen/Qwen2.5-VL-3B-Instruct",
        dataset_digest=vlm_manifest.bundle_digest,
        effective_settings_digest=str(vlm_plan.options["effective_settings_digest"]),
    )
    assert str(vlm_plan.options["effective_settings_digest"]).startswith("sha256:")
    vlm_ns: dict[str, object] = {"__name__": "test_vlm_resume"}
    exec(compile(ast.parse(vlm_plan.script_text), "<vlm-test>", "exec"), vlm_ns)  # noqa: S102
    assert vlm_ns["_resolve_vlm_resume_checkpoint"]() == str(vlm_ckpt.resolve())  # type: ignore[operator]
    vlm_ns["CONFIG"]["bundle_digest"] = "sha256:" + "0" * 64  # type: ignore[index]
    with pytest.raises(ValueError, match="dataset_digest mismatch"):
        vlm_ns["_resolve_vlm_resume_checkpoint"]()  # type: ignore[operator]


def test_downloaded_checkpoint_ingestion_checks_binding_before_resume(tmp_path: Path) -> None:
    import zipfile

    from dataforge_workbench.studio.models import StudioRunRecord
    from dataforge_workbench.studio.service import StudioService

    source = _create_sample_checkpoint(tmp_path / "source", provenance_trust="remote_self_reported")
    archive = tmp_path / "checkpoint.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for member in source.iterdir():
            zf.write(member, member.name)
    service = StudioService(tmp_path)
    service.runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = "2026-12-28T00:00:00Z"
    service._save_run(StudioRunRecord(
        "ft-1", "finetune", "interrupted", "kaggle", "Qwen/Qwen2.5-0.5B-Instruct", "gpu", stamp, stamp,
    ))
    with pytest.raises(StudioError, match="dataset_digest mismatch"):
        service._ingest_downloaded_checkpoint(
            run_id="ft-1", checkpoint_zip_path=archive, expected_dataset_digest="sha256:" + "d" * 64,
        )
    assert "resumable" not in service._load_run("ft-1").config_summary
    assert not list(service.studio_dir.glob("df_ckpt_ingest_*"))
    result = service._ingest_downloaded_checkpoint(
        run_id="ft-1", checkpoint_zip_path=archive, expected_dataset_digest="sha256:" + "b" * 64,
        events=[{"stage": "training_paused"}],
    )
    assert result["status"] == "paused_checkpoint"
    assert result["provenance_trust"] == "remote_digest_verified"
    assert service._load_run("ft-1").config_summary["resumable"] is True
    assert Path(result["checkpoint_path"]).is_dir()
    assert not list(service.studio_dir.glob("df_ckpt_ingest_*"))
