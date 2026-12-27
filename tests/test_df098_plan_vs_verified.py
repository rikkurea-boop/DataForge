"""DF-098 regression tests: separate training plans from verified training/reload/inference outcomes."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.studio.capability_registry import (
    CapabilityEntry,
    CapabilityRegistry,
    HardwareProfile,
    build_default_capability_registry,
)
from dataforge_workbench.studio.local import StudioRunCancelled, run_local_script
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.recipes import (
    OutputManifestSpec,
    RecipeCapabilities,
    build_default_recipe_registry,
    verify_output_manifest,
)
from dataforge_workbench.studio.runner_protocol import decode_jsonl_frame
from dataforge_workbench.studio.runner_sandbox import build_sandbox_launch_spec
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.training_acceptance import (
    normalize_acceptance_report,
    run_training_acceptance_gate,
)

_PLAN_ONLY_CASES: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    ("llm.sft_dora_rslora.v1", "text_dora_rslora", "text_llm", {"compute_capability": (7, 5), "vram_mb": 8192}),
    ("llm.pref_kto_simpo.v1", "text_kto_simpo", "text_llm", {"compute_capability": (7, 5), "vram_mb": 8192}),
    ("llm.cpt.v1", "text_cpt", "text_llm", {"compute_capability": (7, 5), "vram_mb": 8192}),
    ("llm.rl_grpo.v1", "text_grpo", "text_llm", {"compute_capability": (7, 5), "vram_mb": 8192}),
    ("embedding.contrastive.v1", "embedding_contrastive", "embedding", {"vram_mb": 8192, "grad_cache": True}),
    (
        "audio.tts_style_adapt.v1",
        "audio_tts_style_adapt",
        "tts",
        {"vram_mb": 8192, "asr_evaluator_sha": "sha256:" + "b" * 64},
    ),
    ("image.diffusers_lora.v1", "image_diffusion_lora", "image_diffusion", {"allow_experimental": True, "vram_mb": 8192}),
    (
        "video.vlm_sft_lora.v1",
        "video_qa_lora",
        "video_vlm",
        {"allow_experimental": True, "num_frames": 4, "max_duration_sec": 15, "vram_mb": 8192},
    ),
    (
        "video.diffusers_motion_lora.v1",
        "video_motion_lora",
        "video_diffusion",
        {"allow_experimental": True, "num_frames": 8, "resolution": 256, "vram_mb": 8192},
    ),
)

_PLAN_ONLY_RECIPE_IDS = {row[0] for row in _PLAN_ONLY_CASES}


def _sha256_bytes(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _valid_safetensors_bytes() -> bytes:
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8


def _write_adapter_fixture(root: Path, *, with_processor: bool = True, steps_completed: int | None = None) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    cfg_bytes = b'{"peft_type": "LORA", "r": 8}'
    wt_bytes = _valid_safetensors_bytes()
    (root / "adapter_config.json").write_bytes(cfg_bytes)
    (root / "adapter_model.safetensors").write_bytes(wt_bytes)
    files = [
        {"rel_path": "adapter_config.json", "sha256": _sha256_bytes(cfg_bytes), "byte_size": len(cfg_bytes)},
        {"rel_path": "adapter_model.safetensors", "sha256": _sha256_bytes(wt_bytes), "byte_size": len(wt_bytes)},
    ]
    if with_processor:
        tok_bytes = b'{"tokenizer_class": "Qwen2TokenizerFast"}'
        (root / "tokenizer_config.json").write_bytes(tok_bytes)
        files.append(
            {"rel_path": "tokenizer_config.json", "sha256": _sha256_bytes(tok_bytes), "byte_size": len(tok_bytes)}
        )
    manifest: dict[str, Any] = {
        "bundle_digest": "sha256:" + "1" * 64,
        "plan_digest": "sha256:" + "2" * 64,
        "files": files,
    }
    if steps_completed is not None:
        manifest["steps_completed"] = steps_completed
    (root / "output_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.mark.parametrize(("expected_id", "task", "family", "opts"), _PLAN_ONLY_CASES)
def test_plan_only_scripts_never_report_training_completion(
    tmp_path: Path,
    expected_id: str,
    task: str,
    family: str,
    opts: dict[str, Any],
) -> None:
    registry = build_default_recipe_registry()
    caps = RecipeCapabilities(execution_mode="local", has_cuda=True)
    bundle = {"bundle_id": "b-df098", "bundle_digest": "sha256:" + "a" * 64}

    plan = registry.compile(task=task, model_family=family, bundle=bundle, capabilities=caps, options=opts)
    assert plan.recipe_id == expected_id
    assert plan.options["execution_support"] == "plan_only"
    assert plan.options["plan_only"] is True
    assert plan.options["verification_status"] == "planned"

    run_dir = tmp_path / expected_id.replace(".", "_")
    run_dir.mkdir()
    proc = subprocess.run(
        [sys.executable, "-c", plan.script_text],
        cwd=run_dir,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr

    frames = [decode_jsonl_frame(line) for line in proc.stdout.splitlines() if line.strip()]
    event_types = [f["type"] for f in frames]
    assert "job.done" not in event_types
    assert all(f["payload"].get("status") != "ok" for f in frames)

    metric = next(f["payload"] for f in frames if f["type"] == "job.metric")
    assert metric["stage"] == "plan_only"
    assert metric["plan_only"] is True
    assert metric["trained"] is False
    assert metric["steps_completed"] == 0
    assert metric["verification_status"] == "plan_only"
    assert metric["required_outputs_present"] is False
    assert metric["missing_required_outputs"] == ["adapter_config.json", "adapter_model.safetensors"]

    artifact = next(f["payload"] for f in frames if f["type"] == "job.artifact")
    manifest_path = run_dir / "plan_manifest.json"
    assert manifest_path.is_file()
    manifest_bytes = manifest_path.read_bytes()
    assert artifact["artifact_pointer"]["sha256"] == _sha256_bytes(manifest_bytes)
    assert artifact["artifact_pointer"]["byte_size"] == len(manifest_bytes)
    assert artifact["trained"] is False

    manifest_doc = json.loads(manifest_bytes.decode("utf-8"))
    assert manifest_doc["trained"] is False
    assert manifest_doc["steps_completed"] == 0
    assert manifest_doc["verification_status"] == "plan_only"
    assert manifest_doc["execution_support"] == "plan_only"
    assert not (run_dir / "adapter_config.json").exists()
    assert not (run_dir / "adapter_model.safetensors").exists()
    assert not (run_dir / "output_manifest.json").exists()

    # Running in --execute mode must fail closed without creating any outputs.
    exec_dir = tmp_path / f"{expected_id.replace('.', '_')}_exec"
    exec_dir.mkdir()
    exec_proc = subprocess.run(
        [sys.executable, "-c", plan.script_text, "--execute"],
        cwd=exec_dir,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert exec_proc.returncode == 2
    exec_frames = [decode_jsonl_frame(line) for line in exec_proc.stdout.splitlines() if line.strip()]
    assert "job.done" not in [f["type"] for f in exec_frames]
    err_payload = next(f["payload"] for f in exec_frames if f["type"] == "job.error")
    assert err_payload["code"] == "DF618"
    assert err_payload["trained"] is False
    assert err_payload["steps_completed"] == 0
    assert err_payload["verification_status"] == "not_executed"
    assert list(exec_dir.iterdir()) == []

    # Compile-time execute request must also fail closed.
    with pytest.raises(StudioError, match="plan_only"):
        registry.compile(
            task=task,
            model_family=family,
            bundle=bundle,
            capabilities=caps,
            options={**opts, "execute_training": True},
        )
    with pytest.raises(StudioError, match="plan_only"):
        registry.compile(
            task=task,
            model_family=family,
            bundle=bundle,
            capabilities=caps,
            options={**opts, "plan_only": False},
        )


def test_env_execute_flag_and_original_file_preservation(tmp_path: Path) -> None:
    registry = build_default_recipe_registry()
    caps = RecipeCapabilities(execution_mode="local", has_cuda=True)
    bundle = {"bundle_id": "b-env", "bundle_digest": "sha256:" + "a" * 64}
    plan = registry.compile(
        task="text_dora_rslora",
        model_family="text_llm",
        bundle=bundle,
        capabilities=caps,
        options={"compute_capability": (7, 5), "vram_mb": 8192},
    )

    # Pre-existing original file survives plan-only and --execute runs unchanged.
    original = tmp_path / "original.txt"
    original.write_bytes(b"do-not-modify-me")

    env = {**os.environ, "DATAFORGE_EXECUTE_TRAINING": "1"}
    exec_proc = subprocess.run(
        [sys.executable, "-c", plan.script_text],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert exec_proc.returncode == 2
    assert original.read_bytes() == b"do-not-modify-me"
    assert not (tmp_path / "plan_manifest.json").exists()

    ok_proc = subprocess.run(
        [sys.executable, "-c", plan.script_text, "--plan-only"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert ok_proc.returncode == 0
    assert original.read_bytes() == b"do-not-modify-me"
    assert (tmp_path / "plan_manifest.json").is_file()
    assert not list(tmp_path.glob(".plan_manifest.*.tmp"))

    # Symlink target at plan_manifest.json must not be overwritten.
    sym_dir = tmp_path / "sym_dir"
    sym_dir.mkdir()
    outside_target = tmp_path / "outside.json"
    outside_target.write_text('{"keep": true}\n', encoding="utf-8")
    (sym_dir / "plan_manifest.json").symlink_to(outside_target)
    sym_proc = subprocess.run(
        [sys.executable, "-c", plan.script_text],
        cwd=sym_dir,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert sym_proc.returncode != 0
    assert outside_target.read_text(encoding="utf-8") == '{"keep": true}\n'


def test_capability_registry_has_no_ga_planned_contradictions_and_service_exposes_support(tmp_path: Path) -> None:
    creg = build_default_capability_registry()
    entries = creg.list_entries()
    assert not [e for e in entries if e.release_tier == "ga" and e.verification_status == "planned"]
    assert not [e for e in entries if e.release_tier == "ga" and e.execution_support != "executable"]

    for recipe_id in _PLAN_ONLY_RECIPE_IDS:
        entry = creg.require(recipe_id)
        assert entry.release_tier != "ga"
        assert entry.execution_support == "plan_only"
        assert entry.verification_status == "planned"

    turing = HardwareProfile(backend="cuda", vram_mb=8192, compute_capability=(7, 5))
    preflight = creg.evaluate_preflight("llm.sft_dora_rslora.v1", turing)
    assert preflight.allowed is True
    assert any("plan_only" in w for w in preflight.warnings)

    with pytest.raises(ValueError, match="release_tier='ga'"):
        CapabilityRegistry(
            entries=(
                CapabilityEntry(
                    recipe_id="bad.contradiction.v1",
                    modality="text",
                    model_family="text_llm",
                    release_tier="ga",
                    verification_status="planned",
                    min_vram_mb=1024,
                    recommended_dtype="fp16",
                ),
            )
        )

    ws = tmp_path / "ws"
    ws.mkdir()
    init_workspace(ws)
    service = StudioService(ws)
    listed = service.recipes_list()
    by_id = {row["recipe_id"]: row for row in listed["recipes"]}

    for exec_id in ("text.causal.v1", "text.seq2seq.v1", "text.mlx.v1", "vlm.trl_sft.v1", "audio.whisper_lora.v1"):
        assert by_id[exec_id]["execution_support"] == "executable"
        assert by_id[exec_id]["plan_only"] is False
        assert by_id[exec_id]["release_tier"] == "ga"

    for plan_id in ("llm.advanced.v1", "embedding.contrastive.v1", "audio.tts_style_adapt.v1", "image.diffusers_lora.v1", "video.vlm_sft_lora.v1", "video.diffusers_motion_lora.v1"):
        assert by_id[plan_id]["execution_support"] == "plan_only"
        assert by_id[plan_id]["plan_only"] is True
        assert by_id[plan_id]["release_tier"] != "ga"

    sub_by_id = {row["recipe_id"]: row for row in by_id["llm.advanced.v1"]["sub_recipes"]}
    assert set(sub_by_id) == {"llm.sft_dora_rslora.v1", "llm.pref_kto_simpo.v1", "llm.cpt.v1", "llm.rl_grpo.v1"}
    for sub in sub_by_id.values():
        assert sub["execution_support"] == "plan_only"
        assert sub["plan_only"] is True
        assert sub["release_tier"] != "ga"


def test_training_acceptance_separates_structure_reload_and_inference(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    _write_adapter_fixture(out_dir, with_processor=True)

    # Without loaders, reload MUST be "not_checked" and *_reload_ok MUST be False.
    no_loader = run_training_acceptance_gate(out_dir, require_processor=False)
    assert no_loader.passed is True
    assert no_loader.structure_ok is True
    assert no_loader.structure_status == "verified"
    assert no_loader.adapter_reload_ok is False
    assert no_loader.adapter_reload_status == "not_checked"
    assert no_loader.processor_reload_ok is False
    assert no_loader.processor_reload_status == "not_checked"
    assert no_loader.reload_status == "not_checked"
    assert no_loader.inference_status == "not_checked"
    assert no_loader.verification_level == "structure_only"

    no_loader_proc = run_training_acceptance_gate(out_dir, require_processor=True)
    assert no_loader_proc.passed is True
    assert no_loader_proc.adapter_reload_ok is False
    assert no_loader_proc.processor_reload_ok is False
    assert no_loader_proc.reload_status == "not_checked"
    assert no_loader_proc.inference_status == "not_checked"
    assert no_loader_proc.verification_level == "structure_only"

    # With loaders and no smoke runner -> reload_verified, inference still not_checked.
    reload_only = run_training_acceptance_gate(
        out_dir,
        adapter_loader=lambda p: {"a": p.name},
        processor_loader=lambda p: {"p": p.name},
    )
    assert reload_only.passed is True
    assert reload_only.reload_status == "verified"
    assert reload_only.adapter_reload_ok is True
    assert reload_only.processor_reload_ok is True
    assert reload_only.inference_status == "not_checked"
    assert reload_only.verification_level == "reload_verified"

    # With loaders + passing smoke runner -> inference_verified.
    full = run_training_acceptance_gate(
        out_dir,
        adapter_loader=lambda p: {"a": p.name},
        processor_loader=lambda p: {"p": p.name},
        smoke_runner=lambda _a, _p: {"ok": True},
    )
    assert full.passed is True
    assert full.inference_status == "verified"
    assert full.verification_level == "inference_verified"

    # With loaders + OOM smoke runner -> adapter preserved, inference not_checked.
    oom = run_training_acceptance_gate(
        out_dir,
        adapter_loader=lambda p: {"a": p.name},
        processor_loader=lambda p: {"p": p.name},
        smoke_runner=lambda _a, _p: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    )
    assert oom.passed is True
    assert oom.reload_status == "verified"
    assert oom.smoke_inference_status == "oom_skipped"
    assert oom.inference_status == "not_checked"
    assert oom.verification_level == "reload_verified"

    # Failing adapter loader -> structure verified, reload failed.
    bad_reload = run_training_acceptance_gate(
        out_dir,
        adapter_loader=lambda _p: (_ for _ in ()).throw(RuntimeError("corrupt weights")),
        processor_loader=lambda p: {"p": p.name},
    )
    assert bad_reload.passed is False
    assert bad_reload.structure_ok is True
    assert bad_reload.adapter_reload_status == "failed"
    assert bad_reload.reload_status == "failed"
    assert bad_reload.verification_level == "failed"

    # Legacy report compatibility: do NOT trust unverified reload_ok=True.
    legacy = normalize_acceptance_report(
        {
            "passed": True,
            "adapter_reload_ok": True,
            "processor_reload_ok": True,
            "smoke_inference_status": "skipped",
            "smoke_inference_warning": None,
            "checked_files": ["adapter_config.json", "adapter_model.safetensors"],
            "errors": [],
        }
    )
    assert legacy["legacy_unverified"] is True
    assert legacy["adapter_reload_ok"] is False
    assert legacy["processor_reload_ok"] is False
    assert legacy["reload_status"] == "not_checked"
    assert legacy["inference_status"] == "not_checked"
    assert legacy["verification_level"] == "unverified"


def test_verify_output_manifest_rejects_plan_only_and_zero_steps(tmp_path: Path) -> None:
    spec = OutputManifestSpec(required_files=("adapter_config.json", "adapter_model.safetensors"))

    plan_dir = tmp_path / "plan_as_output"
    plan_manifest = _write_adapter_fixture(plan_dir)
    plan_manifest["trained"] = False
    plan_manifest["stage"] = "plan_only"
    plan_manifest["steps_completed"] = 0
    (plan_dir / "output_manifest.json").write_text(json.dumps(plan_manifest), encoding="utf-8")
    with pytest.raises(StudioError, match="plan-only"):
        verify_output_manifest(plan_dir, spec)

    for bad_steps in (0, -5, True):
        zero_dir = tmp_path / f"steps_{bad_steps}"
        _write_adapter_fixture(zero_dir, steps_completed=bad_steps)
        with pytest.raises(StudioError, match="steps_completed"):
            verify_output_manifest(zero_dir, spec)

    missing_dir = tmp_path / "missing_out"
    _write_adapter_fixture(missing_dir, steps_completed=1)
    (missing_dir / "adapter_model.safetensors").unlink()
    with pytest.raises(StudioError, match="missing file|Missing"):
        verify_output_manifest(missing_dir, spec)

    good_dir = tmp_path / "good_out"
    _write_adapter_fixture(good_dir, steps_completed=4)
    unloaded = verify_output_manifest(good_dir, spec, require_acceptance_reload=True)
    assert unloaded["reload_verified"] is False
    assert unloaded["reload_status"] == "not_checked"
    assert unloaded["acceptance"]["adapter_reload_ok"] is False
    assert unloaded["acceptance"]["verification_level"] == "structure_only"

    reloaded = verify_output_manifest(
        good_dir,
        spec,
        require_acceptance_reload=True,
        adapter_loader=lambda p: {"ok": p.name},
    )
    assert reloaded["reload_verified"] is True
    assert reloaded["reload_status"] == "verified"
    assert reloaded["acceptance"]["adapter_reload_ok"] is True
    assert reloaded["acceptance"]["verification_level"] == "reload_verified"


def test_local_script_cancellation_preserves_original_files_and_sandbox_descriptor_flag(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    original = work_dir / "original_data.txt"
    original.write_bytes(b"preserve-exact-bytes")

    cancel_event = threading.Event()
    script = (
        "import json, sys, time\n"
        "print('DATAFORGE_EVENT:' + json.dumps({'stage': 'started'}), flush=True)\n"
        "for _ in range(100):\n"
        "    time.sleep(0.1)\n"
        "    print('DATAFORGE_EVENT:' + json.dumps({'stage': 'tick'}), flush=True)\n"
    )

    def _on_event(ev: dict[str, Any]) -> None:
        if ev.get("stage") == "started":
            cancel_event.set()

    with pytest.raises(StudioRunCancelled):
        run_local_script(
            script=script,
            work_dir=work_dir,
            uploads=(),
            python_executable=sys.executable,
            timeout_s=15,
            cancel_event=cancel_event,
            on_event=_on_event,
            allow_network=False,
        )

    assert original.read_bytes() == b"preserve-exact-bytes"
    assert sorted(p.name for p in work_dir.iterdir() if p.name == "original_data.txt") == ["original_data.txt"]

    for plat in ("darwin", "linux", "win32"):
        spec = build_sandbox_launch_spec(
            plat,
            workspace_dir=work_dir,
            venv_dir=tmp_path / "venv",
            command=("python", "-c", "pass"),
        )
        assert spec.enforced is False
        assert spec.descriptor_only is True
