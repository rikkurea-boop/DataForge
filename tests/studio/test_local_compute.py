"""Tests for local compute hardware probing, subprocess execution, and Stage 3A script invariants."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import pytest

from dataforge_workbench.studio import local as local_mod
from dataforge_workbench.studio.finetune import (
    FinetuneJobConfig,
    render_adapter_compare_script,
    render_model_export_script,
    render_unsloth_training_script,
)
from dataforge_workbench.studio.models import DEFAULT_BASE_MODELS, StudioError
from dataforge_workbench.studio.steering import (
    render_steering_compare_script,
    render_steering_extract_script,
)


def test_probe_local_compute_real_host_returns_valid_schema() -> None:
    report = local_mod.probe_local_compute()
    assert report["os"] in {"Darwin", "Linux", "Windows"}
    assert int(report["cpu_count"]) >= 1
    assert float(report["system_ram_gb"]) > 0
    assert report["streaming_surgery_ready"] is True
    tiers = report["tier_recommendations"]
    assert isinstance(tiers, list)
    assert len(tiers) == 4
    assert any("Streaming Weight Surgery" in item["tier"] for item in tiers)


def test_probe_local_compute_m1_pro_16gb_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)

    monkeypatch.setattr(local_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(local_mod.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(local_mod, "_detect_system_ram_gb", lambda: 16.0)
    monkeypatch.setattr(local_mod, "_detect_disk_free_gb", lambda path=None: 120.5)
    monkeypatch.setattr(local_mod, "_probe_nvidia_smi", lambda: (None, 0.0, 0.0))
    monkeypatch.setattr(local_mod, "resolve_local_python", lambda _p="": str(fake_py))

    probe_json = json.dumps(
        {
            "python_version": "3.11.9",
            "packages": {
                "torch": None,
                "transformers": None,
                "peft": None,
                "trl": None,
                "datasets": None,
                "accelerate": None,
                "safetensors": None,
                "bitsandbytes": None,
                "unsloth": None,
                "mlx_lm": None,
                "numpy": None,
            },
            "cuda_available": False,
            "cuda_bf16_supported": False,
            "cuda_device_name": None,
            "cuda_vram_gb": 0.0,
            "mps_available": False,
        }
    )

    class _Proc:
        returncode = 0
        stdout = probe_json + "\n"
        stderr = ""

    monkeypatch.setattr(local_mod.subprocess, "run", lambda *a, **kw: _Proc())

    report = local_mod.probe_local_compute()
    assert report["accelerator"] == "mps"
    assert report["finetune_ready"] is False
    assert "torch" in report["missing_packages"]
    assert "uv pip install" in report["install_hint"]
    assert "bitsandbytes" not in report["install_hint"]
    tier_7b = next(item for item in report["tier_recommendations"] if item["tier"] == "7B")
    assert "swap thrashing" in tier_7b["note"].lower()


def test_probe_local_compute_rtx_2060_super_8gb_cuda_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)

    monkeypatch.setattr(local_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(local_mod.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(local_mod, "_detect_system_ram_gb", lambda: 32.0)
    monkeypatch.setattr(local_mod, "_detect_disk_free_gb", lambda path=None: 250.0)
    monkeypatch.setattr(
        local_mod, "_probe_nvidia_smi", lambda: ("NVIDIA GeForce RTX 2060 SUPER", 8.0, 7.2)
    )
    monkeypatch.setattr(local_mod, "resolve_local_python", lambda _p="": str(fake_py))

    probe_json = json.dumps(
        {
            "python_version": "3.11.8",
            "packages": {
                "torch": "2.5.1+cu124",
                "transformers": "4.48.0",
                "peft": "0.14.0",
                "trl": "0.13.0",
                "datasets": "3.2.0",
                "accelerate": "1.2.0",
                "safetensors": "0.4.5",
                "bitsandbytes": "0.45.0",
                "unsloth": None,
                "mlx_lm": None,
                "numpy": "2.1.0",
            },
            "cuda_available": True,
            "cuda_bf16_supported": False,
            "cuda_device_name": "NVIDIA GeForce RTX 2060 SUPER",
            "cuda_vram_gb": 8.0,
            "mps_available": False,
        }
    )

    class _Proc:
        returncode = 0
        stdout = probe_json + "\n"
        stderr = ""

    monkeypatch.setattr(local_mod.subprocess, "run", lambda *a, **kw: _Proc())

    report = local_mod.probe_local_compute()
    assert report["accelerator"] == "cuda"
    assert report["cuda_bf16_supported"] is False
    assert report["finetune_ready"] is True
    assert report["steering_ready"] is True
    assert "unsloth" in report["install_hint"]
    tier_7b = next(item for item in report["tier_recommendations"] if item["tier"] == "7B")
    assert "LISA=2" in tier_7b["note"]


@pytest.mark.usefixtures("local_worker_on_windows")
def test_run_local_script_streams_events_and_copies_artifacts(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    dl_dir = tmp_path / "downloads"
    stages: list[str] = []
    events: list[dict[str, object]] = []

    script = (
        "import json, os\n"
        "from pathlib import Path\n"
        "assert os.environ.get('DATAFORGE_LOCAL_DEVICE') == 'mps'\n"
        "payload_text = Path('input.txt').read_text(encoding='utf-8')\n"
        "out_zip = Path('out_adapter.zip')\n"
        "out_zip.write_bytes(b'ZIP_OK:' + payload_text.encode('utf-8'))\n"
        "print('DATAFORGE_EVENT:' + json.dumps({'stage': 'train_step', 'step': 1, 'loss': 0.5}))\n"
        "print('DATAFORGE_EVENT:' + json.dumps({'stage': 'training_completed', 'adapter_zip_path': str(out_zip.resolve()), 'train_loss': 0.5}))\n"
    )
    res = local_mod.run_local_script(
        script=script,
        work_dir=work_dir,
        uploads=[("input.txt", b"hello_local")],
        python_executable=sys.executable,
        job_tag="unit_test",
        device_preference="mps",
        download_dir=dl_dir,
        on_stage=stages.append,
        on_event=events.append,
        timeout_s=15.0,
    )
    assert res["local_compute"] is True
    assert res["resolved_runtime_spec"] == "local_mps"
    assert stages == ["uploading_dataset", "running_training", "downloading_adapter"]
    assert any(ev.get("stage") == "train_step" for ev in events)
    dl_zip = Path(res["downloaded_artifacts"]["adapter_zip_path"])
    assert dl_zip.read_bytes() == b"ZIP_OK:hello_local"


@pytest.mark.usefixtures("local_worker_on_windows")
def test_run_local_script_collects_exported_hf_directory_without_zip(tmp_path: Path) -> None:
    work_dir = tmp_path / "work_dir"
    dl_dir = tmp_path / "downloads_dir"
    script = (
        "import json, os\n"
        "from pathlib import Path\n"
        "assert os.environ.get('DATAFORGE_LOCAL_MODE') == '1'\n"
        "stage_dir = Path('dataforge_exports') / 'demo_merged_hf'\n"
        "stage_dir.mkdir(parents=True, exist_ok=True)\n"
        "(stage_dir / 'config.json').write_text('{\"model_type\":\"qwen2\"}', encoding='utf-8')\n"
        "(stage_dir / 'model.safetensors').write_bytes(b'SAFETENSORS')\n"
        "print('DATAFORGE_EVENT:' + json.dumps({'stage': 'model_exported', 'export_format': 'hf_merged', 'artifact_path': str(stage_dir.resolve()), 'size_bytes': 33, 'is_directory': True}))\n"
    )
    res = local_mod.run_local_script(
        script=script,
        work_dir=work_dir,
        uploads=[],
        python_executable=sys.executable,
        job_tag="dir_export",
        device_preference="cpu",
        download_dir=dl_dir,
        timeout_s=15.0,
    )
    exported = Path(res["downloaded_artifacts"]["exported_model_path"])
    assert exported.is_dir()
    assert (exported / "config.json").is_file()
    assert (exported / "model.safetensors").read_bytes() == b"SAFETENSORS"


@pytest.mark.usefixtures("local_worker_on_windows")
def test_run_local_script_rejects_traversal_nonzero_and_timeout(tmp_path: Path) -> None:
    with pytest.raises(StudioError, match="Unsafe path"):
        local_mod.run_local_script(
            script="print('hi')",
            work_dir=tmp_path / "w1",
            uploads=[("../escape.txt", b"bad")],
            python_executable=sys.executable,
        )

    with pytest.raises(StudioError, match="exited with code 3"):
        local_mod.run_local_script(
            script="import sys; print('boom'); sys.exit(3)",
            work_dir=tmp_path / "w2",
            uploads=[],
            python_executable=sys.executable,
        )

    with pytest.raises(StudioError, match="timed out"):
        local_mod.run_local_script(
            script="import time; time.sleep(5)",
            work_dir=tmp_path / "w3",
            uploads=[],
            python_executable=sys.executable,
            timeout_s=0.3,
        )


def test_rendered_local_and_lisa_scripts_valid_ast_and_device_guards(tmp_path: Path) -> None:
    causal_cfg = FinetuneJobConfig(
        base_model="Qwen/Qwen2.5-3B-Instruct",
        sft_jsonl_path=str(tmp_path / "train.jsonl"),
        output_name="qwen_local_lisa",
        epochs=1,
        lora_r=8,
        learning_rate=2e-4,
        lisa_layers=2,
    )
    causal_local = render_unsloth_training_script(causal_cfg, execution_mode="local")
    ast.parse(causal_local)
    assert "AUTO_INSTALL = False" in causal_local
    assert 'CONFIG["lisa_layers"]' in causal_local or '"lisa_layers": 2' in causal_local
    assert "_build_lisa_callback" in causal_local
    assert 'bool(device == "cuda" and not cuda_bf16)' in causal_local

    nllb_cfg = FinetuneJobConfig(
        base_model="facebook/nllb-200-distilled-600M",
        sft_jsonl_path=str(tmp_path / "nllb.jsonl"),
        output_name="nllb_local",
        epochs=1,
        lora_r=16,
        learning_rate=2e-4,
        lisa_layers=2,
    )
    nllb_local = render_unsloth_training_script(nllb_cfg, execution_mode="local")
    ast.parse(nllb_local)
    assert "unsloth" not in nllb_local.lower()
    assert "AUTO_INSTALL = False" in nllb_local
    assert 'bool(device == "cuda" and not torch.cuda.is_bf16_supported())' in nllb_local

    steer_ext = render_steering_extract_script(
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        pairs_jsonl_path="pairs.jsonl",
        trait="concise",
        layer_fraction=0.6,
        execution_mode="local",
    )
    ast.parse(steer_ext)
    assert "AUTO_INSTALL = False" in steer_ext
    assert "_select_device" in steer_ext

    steer_cmp = render_steering_compare_script(
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        vector_path="vec.json",
        prompt="Hi",
        alpha=12.0,
        bake_mode="orthogonalize",
        execution_mode="local",
    )
    ast.parse(steer_cmp)
    assert "AUTO_INSTALL = False" in steer_cmp
    assert '"down_proj"' in steer_cmp and '"o_proj"' in steer_cmp
    assert "layers_modified=bake_layers" in steer_cmp

    adp_cmp = render_adapter_compare_script(
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_zip_path="adp.zip",
        prompt="Test",
        execution_mode="local",
    )
    ast.parse(adp_cmp)
    assert "AUTO_INSTALL = False" in adp_cmp

    exp_script = render_model_export_script(
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_zip_name="adp.zip",
        vector_json_name="vec.json",
        export_format="hf_merged",
        bake_mode="orthogonalize",
        alpha=1.0,
        output_name="local_out",
        execution_mode="local",
    )
    ast.parse(exp_script)
    assert "AUTO_INSTALL = False" in exp_script
    assert "o_proj" in exp_script and "down_proj" in exp_script


def test_resolve_local_python_preserves_venv_symlink(tmp_path: Path) -> None:
    base_py = tmp_path / "base" / "python3.11"
    base_py.parent.mkdir(parents=True)
    base_py.write_text("#!/bin/sh\n", encoding="utf-8")
    base_py.chmod(0o755)

    venv_bin = tmp_path / "my-venv" / "bin"
    venv_bin.mkdir(parents=True)
    venv_py = venv_bin / "python"
    venv_py.symlink_to(base_py)

    resolved = local_mod.resolve_local_python(str(venv_py))
    assert resolved == str(venv_bin.resolve() / "python")
    assert resolved != str(base_py.resolve())


def test_resolve_local_python_frozen_prefers_managed_local_ml_venv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "home"
    managed_rel = Path("Scripts") / "python.exe" if sys.platform == "win32" else Path("bin") / "python"
    venv_py = fake_home / ".dataforge" / "local-ml-venv" / managed_rel
    venv_py.parent.mkdir(parents=True)
    venv_py.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_py.chmod(0o755)

    monkeypatch.delenv("DATAFORGE_LOCAL_PYTHON", raising=False)
    monkeypatch.setattr(local_mod.Path, "home", lambda: fake_home)
    monkeypatch.setattr(local_mod.sys, "frozen", True, raising=False)

    assert local_mod.resolve_local_python("") == str(venv_py.resolve())


def test_rendered_local_scripts_include_cpu_chat_template_and_small_dataset_guards(
    tmp_path: Path,
) -> None:
    assert "Qwen/Qwen2.5-0.5B-Instruct" in DEFAULT_BASE_MODELS
    assert "Qwen/Qwen3-0.6B" in DEFAULT_BASE_MODELS

    causal_cfg = FinetuneJobConfig(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        sft_jsonl_path=str(tmp_path / "train.jsonl"),
        output_name="small_sft",
        epochs=1,
        lora_r=8,
        learning_rate=2e-4,
        batch_size=2,
        lisa_layers=4,
    )
    causal_local = render_unsloth_training_script(causal_cfg, execution_mode="local")
    ast.parse(causal_local)
    assert 'getattr(tokenizer, "chat_template", None)' in causal_local
    assert 'common_args["use_cpu"] = True' in causal_local
    assert "grad_accum = 1 if len(dataset) <=" in causal_local
    assert "warmup_steps = 0 if total_steps < 5 else min(5, total_steps // 5)" in causal_local

    nllb_cfg = FinetuneJobConfig(
        base_model="facebook/nllb-200-distilled-600M",
        sft_jsonl_path=str(tmp_path / "nllb.jsonl"),
        output_name="nllb_cpu",
        epochs=1,
        lora_r=16,
        learning_rate=2e-4,
    )
    nllb_local = render_unsloth_training_script(nllb_cfg, execution_mode="local")
    ast.parse(nllb_local)
    assert 'train_kwargs["use_cpu"] = True' in nllb_local


@pytest.mark.usefixtures("local_worker_on_windows")
def test_run_local_script_uses_non_sidecar_error_codes(tmp_path: Path) -> None:
    with pytest.raises(StudioError) as exc_exit:
        local_mod.run_local_script(
            script="import sys; sys.exit(4)",
            work_dir=tmp_path / "w_exit",
            uploads=[],
            python_executable=sys.executable,
        )
    assert exc_exit.value.code == "DF099"

    with pytest.raises(StudioError) as exc_to:
        local_mod.run_local_script(
            script="import time; time.sleep(5)",
            work_dir=tmp_path / "w_to",
            uploads=[],
            python_executable=sys.executable,
            timeout_s=0.25,
        )
    assert exc_to.value.code == "DF626"


def test_probe_local_compute_apple_silicon_mlx_ready_and_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_py = tmp_path / "python3"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_py.chmod(0o755)

    monkeypatch.setattr(local_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(local_mod.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(local_mod, "_detect_system_ram_gb", lambda: 16.0)
    monkeypatch.setattr(local_mod, "_detect_disk_free_gb", lambda: 120.0)
    monkeypatch.setattr(local_mod, "_probe_nvidia_smi", lambda: (None, 0.0, 0.0))
    monkeypatch.setattr(local_mod, "resolve_local_python", lambda _p="": str(fake_py))

    class _Proc:
        def __init__(self, payload: dict[str, object]) -> None:
            self.returncode = 0
            self.stdout = json.dumps(payload) + "\n"
            self.stderr = ""

    missing_payload: dict[str, object] = {
        "python_version": "3.11.9",
        "packages": {"torch": "2.5.0", "transformers": "4.48.0", "peft": "0.14.0", "trl": "0.13.0", "datasets": "3.2.0", "accelerate": "1.2.0", "safetensors": "0.4.5", "mlx": None, "mlx_lm": None},
        "cuda_available": False,
        "mps_available": True,
        "mlx_available": False,
        "mlx_metal_available": False,
        "mlx_device": None,
    }
    monkeypatch.setattr(local_mod.subprocess, "run", lambda *a, **kw: _Proc(missing_payload))
    rep_missing = local_mod.probe_local_compute()
    assert rep_missing["apple_silicon"] is True
    assert rep_missing["mlx_ready"] is False
    assert rep_missing["mlx_missing_packages"] == ["mlx", "mlx_lm"]
    assert "mlx mlx-lm" in rep_missing["mlx_install_hint"]
    assert "mlx mlx-lm" in rep_missing["install_hint"]

    ready_payload: dict[str, object] = {
        **missing_payload,
        "packages": {**missing_payload["packages"], "mlx": "0.22.0", "mlx_lm": "0.21.0"},  # type: ignore[dict-item]
        "mlx_available": True,
        "mlx_metal_available": True,
        "mlx_device": "Device(gpu, 0)",
    }
    monkeypatch.setattr(local_mod.subprocess, "run", lambda *a, **kw: _Proc(ready_payload))
    rep_ready = local_mod.probe_local_compute()
    assert rep_ready["mlx_ready"] is True
    assert rep_ready["mlx_available"] is True
    assert rep_ready["mlx_metal_available"] is True
    assert rep_ready["mlx_missing_packages"] == []
    assert rep_ready["mlx_install_hint"] == ""
    tier_7b = next(item for item in rep_ready["tier_recommendations"] if item["tier"] == "7B")
    assert "mlx" in tier_7b["note"].lower()


@pytest.mark.usefixtures("local_worker_on_windows")
def test_run_local_script_local_mlx_sandbox_e2e_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import threading

    from dataforge_workbench.studio.finetune import render_mlx_export_script

    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(local_mod.StudioRunCancelled):
        local_mod.run_local_script(
            script="print('never')",
            work_dir=tmp_path / "w_cancel",
            uploads=[],
            python_executable=sys.executable,
            execution_mode="local_mlx",
            device_preference="mps",
            cancel_event=cancel_ev,
        )

    mock_pkgs = tmp_path / "mock_pkgs"
    (mock_pkgs / "mlx").mkdir(parents=True)
    (mock_pkgs / "mlx_lm").mkdir(parents=True)
    (mock_pkgs / "mlx" / "__init__.py").write_text("", encoding="utf-8")
    (mock_pkgs / "mlx" / "core.py").write_text(
        "def default_device(): return 'Device(gpu, 0)'\n"
        "def get_peak_memory(): return 1024 ** 3\n",
        encoding="utf-8",
    )
    (mock_pkgs / "mlx_lm" / "__init__.py").write_text("__version__ = '0.32.0+mock'\n", encoding="utf-8")
    (mock_pkgs / "mlx_lm" / "__main__.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "cmd = sys.argv[1]\n"
        "if cmd == 'lora':\n"
        "    cfg = json.loads(Path(sys.argv[sys.argv.index('-c') + 1]).read_text(encoding='utf-8'))\n"
        "    adp = Path(cfg['adapter_path'])\n"
        "    adp.mkdir(parents=True, exist_ok=True)\n"
        "    (adp / 'adapter_config.json').write_text('{\"r\": 8}', encoding='utf-8')\n"
        "    (adp / 'adapters.safetensors').write_bytes(b'MLX_ADAPTER')\n"
        "    print('Iter 1: Train loss 0.4210, Learning Rate 1.000e-04, It/sec 4.50, Tokens/sec 320.0, Peak mem 2.10 GB', flush=True)\n"
        "elif cmd == 'fuse':\n"
        "    save_p = Path(sys.argv[sys.argv.index('--save-path') + 1])\n"
        "    save_p.mkdir(parents=True, exist_ok=True)\n"
        "    (save_p / 'config.json').write_text('{\"model_type\":\"qwen2\"}', encoding='utf-8')\n"
        "elif cmd == 'convert':\n"
        "    mlx_p = Path(sys.argv[sys.argv.index('--mlx-path') + 1])\n"
        "    mlx_p.mkdir(parents=True, exist_ok=True)\n"
        "    (mlx_p / 'config.json').write_text('{\"quantization\":{\"bits\":4}}', encoding='utf-8')\n"
        "    (mlx_p / 'model.safetensors').write_bytes(b'MLX_4BIT_WEIGHTS')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(mock_pkgs))

    sft_file = tmp_path / "train.jsonl"
    sft_file.write_text('{"text": "hello world"}\n{"text": "mlx world"}\n', encoding="utf-8")
    ft_cfg = FinetuneJobConfig(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        sft_jsonl_path=str(sft_file),
        output_name="demo_mlx",
        epochs=1,
        lora_r=8,
        batch_size=1,
        learning_rate=1e-4,
    )
    train_script = render_unsloth_training_script(ft_cfg, execution_mode="local_mlx")
    train_dl = tmp_path / "dl_train"
    train_res = local_mod.run_local_script(
        script=train_script,
        work_dir=tmp_path / "w_train",
        uploads=[(sft_file.name, sft_file.read_bytes())],
        python_executable=sys.executable,
        job_tag="mlx_train_e2e",
        device_preference="mps",
        execution_mode="local_mlx",
        download_dir=train_dl,
        workspace_dir=tmp_path,
        timeout_s=30.0,
    )
    assert train_res["resolved_runtime_spec"] == "local_mlx"
    steps = [ev for ev in train_res["events"] if ev.get("stage") == "train_step"]
    assert len(steps) == 1
    assert steps[0]["step"] == 1
    assert steps[0]["loss"] == pytest.approx(0.421)
    adp_zip = Path(train_res["downloaded_artifacts"]["adapter_zip_path"])
    assert adp_zip.is_file()

    exp_script = render_mlx_export_script(
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        export_format="mlx_4bit",
        adapter_zip_name=adp_zip.name,
        output_name="qwen_4bit",
    )
    exp_dl = tmp_path / "dl_exp"
    exp_res = local_mod.run_local_script(
        script=exp_script,
        work_dir=tmp_path / "w_exp",
        uploads=[(adp_zip.name, adp_zip.read_bytes())],
        python_executable=sys.executable,
        job_tag="mlx_exp_e2e",
        device_preference="mps",
        execution_mode="local_mlx",
        download_dir=exp_dl,
        workspace_dir=tmp_path,
        timeout_s=30.0,
    )
    exported_dir = Path(exp_res["downloaded_artifacts"]["exported_model_path"])
    assert exported_dir.is_dir()
    assert (exported_dir / "model.safetensors").read_bytes() == b"MLX_4BIT_WEIGHTS"




def test_local_probe_without_optional_mlx_still_reports_packages(monkeypatch, capsys):
    import importlib.metadata
    import importlib.util

    requested = []

    def missing_distribution(name):
        raise importlib.metadata.PackageNotFoundError(name)

    def find_spec(name):
        requested.append(name)
        if name == "mlx.core":
            raise ModuleNotFoundError("No module named mlx")

    monkeypatch.setattr(importlib.metadata, "version", missing_distribution)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    exec(compile(local_mod._PROBE_SNIPPET, "<local probe>", "exec"), {})  # noqa: S102
    report = json.loads(capsys.readouterr().out)
    assert "mlx.core" not in requested
    assert report["packages"]["mlx"] is None
    assert report["mlx_available"] is False
    assert "torch" in report["packages"]


@pytest.fixture
def direct_test_launch(monkeypatch):
    from types import SimpleNamespace

    cleanups = []

    def prepare(argv, *args, **kwargs):
        return SimpleNamespace(argv=argv, preexec_fn=None, status={}, cleanup=lambda: cleanups.append(True))

    monkeypatch.setattr(local_mod, "prepare_sandboxed_command", prepare)
    return cleanups


@pytest.mark.parametrize("callback", ["on_process_start", "on_event"])
def test_callback_failure_terminates_and_reaps_local_worker(tmp_path, direct_test_launch, callback):
    processes = []

    def started(proc):
        processes.append(proc)
        if callback == "on_process_start":
            raise RuntimeError("callback sentinel")

    def event(ev):
        raise RuntimeError("callback sentinel")

    try:
        with pytest.raises(RuntimeError, match="callback sentinel"):
            local_mod.run_local_script(
                script="import time\nprint('DATAFORGE_EVENT:{\"stage\":\"train_step\"}', flush=True)\ntime.sleep(60)",
                uploads=[], work_dir=tmp_path / "work", python_executable=sys.executable,
                on_process_start=started, on_event=event, timeout_s=10,
            )
        assert len(processes) == 1
        assert processes[0].poll() is not None
        assert processes[0].stdout.closed
        assert direct_test_launch == [True]
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_local_progress_history_is_bounded_and_retains_download_event(tmp_path, direct_test_launch):
    from dataforge_workbench.studio.telemetry import MAX_LIVE_TELEMETRY_EVENTS

    seen = []
    script = '''import json
from pathlib import Path
Path("adapter.zip").write_bytes(b"adapter")
print('DATAFORGE_EVENT:' + json.dumps({"stage": "training_completed", "adapter_zip_path": "adapter.zip", "train_loss": 0.1}))
for step in range(1000):
    print('DATAFORGE_EVENT:' + json.dumps({"stage": "train_step", "step": step}))
'''
    result = local_mod.run_local_script(
        script=script, uploads=[], work_dir=tmp_path / "work", python_executable=sys.executable,
        download_dir=tmp_path / "downloads", on_event=seen.append,
    )
    progress = [ev for ev in result["events"] if ev["stage"] == "train_step"]
    assert len(progress) == MAX_LIVE_TELEMETRY_EVENTS
    assert progress[-1]["step"] == 999
    assert len(result["events"]) == MAX_LIVE_TELEMETRY_EVENTS + 1
    assert len(seen) == 1001
    assert Path(result["downloaded_artifacts"]["adapter_zip_path"]).read_bytes() == b"adapter"


def test_directory_export_preserves_previous_output_when_copy_fails(tmp_path, monkeypatch):
    from dataforge_workbench.studio import local

    source, destination = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    destination.mkdir()
    (source / "model").write_bytes(b"new model")
    (destination / "model").write_bytes(b"previous model")

    def fail(src, dst, **kwargs):
        assert (destination / "model").read_bytes() == b"previous model"
        Path(dst).mkdir()
        (Path(dst) / "partial").write_bytes(b"partial copy")
        raise OSError("copy interrupted")

    monkeypatch.setattr(local, "_copy_artifact_tree", fail)
    with pytest.raises(OSError, match="copy interrupted"):
        local._move_or_copy_dir_atomic(source, destination)
    assert (destination / "model").read_bytes() == b"previous model"
    assert (source / "model").read_bytes() == b"new model"
    assert not list(tmp_path.glob(".export.*"))


def test_directory_export_restores_previous_output_when_install_fails(tmp_path, monkeypatch):
    from dataforge_workbench.studio.local import _move_or_copy_dir_atomic

    source, destination = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    destination.mkdir()
    (source / "model").write_bytes(b"new model")
    (destination / "model").write_bytes(b"previous model")
    rename = Path.rename

    def fail(path, target):
        if path.name == "new":
            raise OSError("install interrupted")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError, match="install interrupted"):
        _move_or_copy_dir_atomic(source, destination)
    assert (destination / "model").read_bytes() == b"previous model"
    assert not list(tmp_path.glob(".export.*"))


@pytest.mark.parametrize("existing", ["directory", "file", "symlink", "missing"])
def test_directory_export_replaces_destination_only_after_copy(tmp_path, existing):
    from dataforge_workbench.studio.local import _move_or_copy_dir_atomic

    source, destination = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    (source / "model").write_bytes(b"complete model")
    if existing == "directory":
        destination.mkdir()
        (destination / "old").write_bytes(b"old")
    elif existing == "file":
        destination.write_bytes(b"old")
    elif existing == "symlink":
        destination.symlink_to(source, target_is_directory=True)
    _move_or_copy_dir_atomic(source, destination)
    assert destination.is_dir() and not destination.is_symlink()
    assert (destination / "model").read_bytes() == b"complete model"
    assert not (destination / "old").exists()
    assert not list(tmp_path.glob(".export.*"))


@pytest.mark.parametrize("field", ["port", "connect_timeout_s", "idle_timeout_minutes"])
@pytest.mark.parametrize("value", [30.5, "30.5", float("inf"), float("nan"), True])
def test_config_integer_fields_reject_fractional_and_nonfinite_values(field, value):
    from dataforge_workbench.studio.models import ColabConfig, SshHostConfig

    config = ColabConfig if field == "idle_timeout_minutes" else SshHostConfig
    with pytest.raises(StudioError, match="must be an integer"):
        config.from_dict({field: value})


@pytest.mark.parametrize("field,default", [("port", 22), ("connect_timeout_s", 15), ("idle_timeout_minutes", 30)])
@pytest.mark.parametrize("value", [30, 30.0, "30", None, ""])
def test_config_integer_fields_preserve_integral_values_and_defaults(field, default, value):
    from dataforge_workbench.studio.models import ColabConfig, SshHostConfig

    config = ColabConfig if field == "idle_timeout_minutes" else SshHostConfig
    parsed = config.from_dict({field: value})
    assert getattr(parsed, field) == (default if value is None or value == "" else 30)


def test_new_directory_export_publishes_detached_snapshot(tmp_path):
    from dataforge_workbench.studio.local import _move_or_copy_dir_atomic

    source, destination = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    weights = source / "model"
    weights.write_bytes(b"weights")
    if os.name == "nt":
        with weights.open("r+b"), pytest.raises(OSError, match="Cannot pin Windows artifact handle"):
            _move_or_copy_dir_atomic(source, destination)
        assert not destination.exists()
        _move_or_copy_dir_atomic(source, destination)
        weights.write_bytes(b"changed")
    else:
        with weights.open("r+b") as worker_handle:
            _move_or_copy_dir_atomic(source, destination)
            worker_handle.write(b"changed")
    assert weights.read_bytes() == b"changed"
    assert (destination / "model").read_bytes() == b"weights"


def test_directory_export_keeps_backup_if_restoring_previous_export_also_fails(tmp_path, monkeypatch):
    from dataforge_workbench.studio.local import _move_or_copy_dir_atomic

    source, destination = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    destination.mkdir()
    (source / "model").write_bytes(b"new model")
    (destination / "model").write_bytes(b"previous model")
    rename = Path.rename

    def fail(path, target):
        if path.name in {"new", "previous"}:
            raise OSError("rename blocked")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError, match="rename blocked"):
        _move_or_copy_dir_atomic(source, destination)
    backups = list(tmp_path.glob(".export.*/previous/model"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"previous model"
