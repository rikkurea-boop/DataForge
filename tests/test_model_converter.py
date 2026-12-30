"""Comprehensive Tier-1 tests for DataForge Model Format Converter (Python backend + CLI)."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import threading
import time
from pathlib import Path

import pytest

from dataforge_workbench.cli.cmd_convert import handle_convert_command, register_convert_parser
from dataforge_workbench.converter import (
    ConversionCancelledError,
    ConversionReceipt,
    ConversionResult,
    ConvertRequest,
    JobStatus,
    ModelConverterService,
    ModelFormat,
    ModelInspection,
    TargetFormat,
    VerificationSummary,
    inspect_model_path,
    run_preflight,
    verify_converted_model,
    write_conversion_receipt,
)


def _write_valid_safetensors(path: Path, tensor_name: str = "model.embed_tokens.weight") -> Path:
    raw_bytes = b"\x00\x3c" * 4
    header = {
        tensor_name: {
            "dtype": "F16",
            "shape": [2, 2],
            "data_offsets": [0, len(raw_bytes)],
        },
        "__metadata__": {"format": "pt"},
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + raw_bytes
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _write_valid_gguf(path: Path, version: int = 3, tensor_count: int = 2) -> Path:
    header = b"GGUF" + struct.pack("<IQQ", version, tensor_count, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"\x00" * 64)
    return path


@pytest.fixture()
def single_safetensors_file(tmp_path: Path) -> Path:
    return _write_valid_safetensors(tmp_path / "model.safetensors")


@pytest.fixture()
def valid_gguf_file(tmp_path: Path) -> Path:
    return _write_valid_gguf(tmp_path / "qwen2.5-7b-q4_k_m.gguf", version=3)


@pytest.fixture()
def hf_safetensors_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "hf_llama3_8b"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    _write_valid_safetensors(model_dir / "model-00001-of-00001.safetensors")
    return model_dir


@pytest.fixture()
def lora_adapter_dir(tmp_path: Path, hf_safetensors_dir: Path) -> Path:
    adapter_dir = tmp_path / "lora_finetune"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": str(hf_safetensors_dir),
                "r": 16,
                "lora_alpha": 32,
                "target_modules": ["q_proj", "v_proj"],
            }
        ),
        encoding="utf-8",
    )
    _write_valid_safetensors(adapter_dir / "adapter_model.safetensors", "base_model.model.lora_A.weight")
    return adapter_dir


@pytest.fixture()
def mlx_model_dir(tmp_path: Path) -> Path:
    mlx_dir = tmp_path / "mlx_qwen_4bit"
    mlx_dir.mkdir(parents=True, exist_ok=True)
    (mlx_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "quantization": {"group_size": 64, "bits": 4}}),
        encoding="utf-8",
    )
    _write_valid_safetensors(mlx_dir / "weights.00.safetensors")
    return mlx_dir


@pytest.fixture()
def diffusers_model_dir(tmp_path: Path) -> Path:
    diff_dir = tmp_path / "sdxl_pony_diffusers"
    (diff_dir / "unet").mkdir(parents=True, exist_ok=True)
    (diff_dir / "vae").mkdir(parents=True, exist_ok=True)
    (diff_dir / "model_index.json").write_text(
        json.dumps({"_class_name": "StableDiffusionXLPipeline"}),
        encoding="utf-8",
    )
    _write_valid_safetensors(diff_dir / "unet" / "diffusion_pytorch_model.safetensors")
    _write_valid_safetensors(diff_dir / "vae" / "diffusion_pytorch_model.safetensors")
    return diff_dir


class TestInspectModelPath:
    def test_inspect_single_safetensors(self, single_safetensors_file: Path) -> None:
        info = inspect_model_path(single_safetensors_file)
        assert info.format == ModelFormat.HF_SAFETENSORS
        assert info.path == single_safetensors_file
        assert info.size_bytes > 0
        assert info.tensor_count == 1
        assert info.estimated_params == 4

    def test_inspect_valid_gguf(self, valid_gguf_file: Path) -> None:
        info = inspect_model_path(valid_gguf_file)
        assert info.format == ModelFormat.GGUF
        assert info.gguf_version == 3
        assert info.tensor_count == 2

    def test_inspect_lora_adapter_dir(self, lora_adapter_dir: Path) -> None:
        info = inspect_model_path(lora_adapter_dir)
        assert info.format == ModelFormat.LORA_ADAPTER
        assert info.metadata.get("peft_type") == "LORA"

    def test_inspect_mlx_dir(self, mlx_model_dir: Path) -> None:
        info = inspect_model_path(mlx_model_dir)
        assert info.format == ModelFormat.MLX
        assert info.metadata.get("quantization", {}).get("bits") == 4

    def test_inspect_diffusers_dir(self, diffusers_model_dir: Path) -> None:
        info = inspect_model_path(diffusers_model_dir)
        assert info.format == ModelFormat.DIFFUSERS
        assert info.architecture == "StableDiffusionXLPipeline"


class TestRunPreflight:
    def test_blocks_lossy_gguf_to_safetensors_by_default(self, valid_gguf_file: Path) -> None:
        insp = inspect_model_path(valid_gguf_file)
        req = ConvertRequest(source_path=valid_gguf_file, target_format=TargetFormat.HF_SAFETENSORS, allow_lossy=False)
        report = run_preflight(req, insp)
        assert not report.ok
        assert any(i.code == "LOSSY_DEQUANTIZATION_BLOCKED" for i in report.issues)

    def test_allows_lossy_gguf_to_safetensors_when_explicit(self, valid_gguf_file: Path) -> None:
        insp = inspect_model_path(valid_gguf_file)
        req = ConvertRequest(source_path=valid_gguf_file, target_format=TargetFormat.HF_SAFETENSORS, allow_lossy=True)
        report = run_preflight(req, insp)
        assert report.ok
        assert any(i.code == "LOSSY_DEQUANTIZATION_WARNING" for i in report.issues)

    def test_blocks_diffusers_to_llm_gguf(self, diffusers_model_dir: Path) -> None:
        insp = inspect_model_path(diffusers_model_dir)
        req = ConvertRequest(source_path=diffusers_model_dir, target_format=TargetFormat.GGUF)
        report = run_preflight(req, insp)
        assert not report.ok
        assert any(i.code == "MODALITY_MISMATCH" for i in report.issues)


class TestModelConverterServiceDryRun:
    @pytest.mark.parametrize("preset_id", ["gguf_q4_k_m", "mlx_4bit", "gpu_int8", "gpu_nf4_4bit", "dense_to_moe_8x"])
    def test_dry_run_hf_presets(self, hf_safetensors_dir: Path, tmp_path: Path, preset_id: str) -> None:
        svc = ModelConverterService()
        req = ConvertRequest(
            source_path=hf_safetensors_dir,
            output_path=tmp_path / f"out_{preset_id}",
            preset_id=preset_id,
            dry_run=True,
        )
        res = svc.run_sync(req)
        assert res.success, res.error
        assert res.dry_run is True
        if preset_id == "dense_to_moe_8x":
            assert res.metadata["active_params_ratio"] < 1.0
            assert "healing_recipe" in res.plan

    def test_dry_run_lora_merge(self, lora_adapter_dir: Path, tmp_path: Path) -> None:
        svc = ModelConverterService()
        req = ConvertRequest(
            source_path=lora_adapter_dir,
            output_path=tmp_path / "merged_bf16",
            preset_id="lora_merge_bf16",
            dry_run=True,
        )
        res = svc.run_sync(req)
        assert res.success, res.error
        assert res.dry_run is True


class TestVerifyConvertedModel:
    def test_verify_valid_gguf(self, valid_gguf_file: Path) -> None:
        res = verify_converted_model(valid_gguf_file)
        assert res.status == "PASS"

    def test_verify_corrupt_gguf_fails(self, tmp_path: Path) -> None:
        bad = tmp_path / "corrupt.gguf"
        bad.write_bytes(b"NOPE1234567890123456")
        res = verify_converted_model(bad)
        assert res.status == "FAIL"

    def test_verify_valid_hf_dir(self, hf_safetensors_dir: Path) -> None:
        res = verify_converted_model(hf_safetensors_dir)
        assert res.status == "PASS"

    def test_verify_empty_safetensors_fails(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.safetensors"
        empty.write_bytes(b"")
        res = verify_converted_model(empty)
        assert res.status == "FAIL"


class TestConvertCLI:
    def test_cli_presets_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="command", required=True)
        register_convert_parser(sub)
        args = parser.parse_args(["convert", "presets", "--json"])
        rc = handle_convert_command(args)
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert isinstance(payload, (list, dict))

    def test_cli_inspect_json(self, hf_safetensors_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="command", required=True)
        register_convert_parser(sub)
        args = parser.parse_args(["convert", "inspect", str(hf_safetensors_dir), "--json"])
        rc = handle_convert_command(args)
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload.get("detected_format") == "hf_safetensors"


class TestReviewFixesIntegration:
    def test_target_format_includes_awq_gptq_exl2(self) -> None:
        assert TargetFormat.AWQ.value == "awq"
        assert TargetFormat.GPTQ.value == "gptq"
        assert TargetFormat.EXL2.value == "exl2"

    def test_detector_flux_sd3_transformer_vae(self, tmp_path: Path) -> None:
        flux_dir = tmp_path / "flux_dev"
        (flux_dir / "transformer").mkdir(parents=True)
        (flux_dir / "vae").mkdir(parents=True)
        (flux_dir / "model_index.json").write_text(json.dumps({"_class_name": "FluxPipeline"}), encoding="utf-8")
        _write_valid_safetensors(flux_dir / "transformer" / "diffusion_pytorch_model.safetensors")
        _write_valid_safetensors(flux_dir / "vae" / "diffusion_pytorch_model.safetensors")

        info = inspect_model_path(flux_dir)
        assert info.format == ModelFormat.DIFFUSERS
        assert info.architecture == "FluxPipeline"
        assert info.shard_count == 2

    def test_detector_gguf_dir_preserves_path_and_sums_shards(self, tmp_path: Path) -> None:
        gguf_dir = tmp_path / "gguf_sharded"
        shard1 = _write_valid_gguf(gguf_dir / "model-00001-of-00002.gguf", version=3, tensor_count=2)
        shard2 = _write_valid_gguf(gguf_dir / "model-00002-of-00002.gguf", version=3, tensor_count=3)

        info = inspect_model_path(gguf_dir)
        assert info.format == ModelFormat.GGUF
        assert info.path == gguf_dir
        assert info.shard_count == 2
        assert info.tensor_count == 5
        assert info.size_bytes == shard1.stat().st_size + shard2.stat().st_size

    def test_detector_flags_corrupt_and_zero_tensor_safetensors(self, tmp_path: Path) -> None:
        corrupt = tmp_path / "corrupt.safetensors"
        corrupt.write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00not-json")
        corrupt_info = inspect_model_path(corrupt)
        assert corrupt_info.format == ModelFormat.UNKNOWN
        assert corrupt_info.metadata.get("corrupt_header") is True

        empty_header = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
        zero_file = tmp_path / "zero.safetensors"
        zero_file.write_bytes(struct.pack("<Q", len(empty_header)) + empty_header)
        zero_info = inspect_model_path(zero_file)
        assert zero_info.format == ModelFormat.UNKNOWN
        assert zero_info.metadata.get("zero_tensors") is True

        zero_dir = tmp_path / "zero_dir"
        zero_dir.mkdir()
        (zero_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        (zero_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(empty_header)) + empty_header)
        zero_dir_info = inspect_model_path(zero_dir)
        assert zero_dir_info.format == ModelFormat.UNKNOWN
        assert zero_dir_info.metadata.get("zero_tensors") is True

    def test_preflight_disk_oserror_empty_source_and_missing_toolchain(
        self, hf_safetensors_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        insp = inspect_model_path(hf_safetensors_dir)
        req = ConvertRequest(source_path=hf_safetensors_dir, target_format=TargetFormat.GGUF, dry_run=False)

        def _boom(_path: Path) -> object:
            raise OSError("disk stat failed")

        monkeypatch.setattr(shutil, "disk_usage", _boom)
        report_disk_err = run_preflight(req, insp)
        assert not report_disk_err.ok
        assert any(i.code == "DISK_CHECK_FAILED" for i in report_disk_err.issues)

        monkeypatch.undo()
        empty_insp = ModelInspection(path=tmp_path / "empty.safetensors", format=ModelFormat.HF_SAFETENSORS, size_bytes=0)
        report_empty = run_preflight(req, empty_insp)
        assert not report_empty.ok
        assert any(i.code == "EMPTY_SOURCE_MODEL" for i in report_empty.issues)

        report_missing_tc = run_preflight(req, insp, available_backends={})
        assert not report_missing_tc.ok
        assert report_missing_tc.toolchain_ready is False
        assert any(i.code == "TOOLCHAIN_UNAVAILABLE" for i in report_missing_tc.issues)

    @pytest.mark.parametrize(
        ("src_fmt", "target"),
        [
            (ModelFormat.GGUF, TargetFormat.MLX),
            (ModelFormat.GGUF, TargetFormat.ONNX),
            (ModelFormat.MLX, TargetFormat.GGUF),
        ],
    )
    def test_preflight_blocks_broad_lossy_transitions_unless_allowed(
        self, tmp_path: Path, src_fmt: ModelFormat, target: TargetFormat
    ) -> None:
        insp = ModelInspection(path=tmp_path / "src", format=src_fmt, size_bytes=1024)
        blocked = run_preflight(ConvertRequest(source_path=insp.path, target_format=target, allow_lossy=False), insp)
        assert not blocked.ok
        assert any(i.code == "LOSSY_DEQUANTIZATION_BLOCKED" for i in blocked.issues)

        allowed = run_preflight(ConvertRequest(source_path=insp.path, target_format=target, allow_lossy=True), insp)
        assert allowed.ok
        assert any(i.code == "LOSSY_DEQUANTIZATION_WARNING" for i in allowed.issues)

    def test_verifier_gguf_safetensors_onnx_mlpackage_diffusers_and_receipt(
        self, tmp_path: Path, diffusers_model_dir: Path
    ) -> None:
        # GGUF zero tensors & truncated
        zero_gguf = _write_valid_gguf(tmp_path / "zero.gguf", version=3, tensor_count=0)
        assert verify_converted_model(zero_gguf).status == "FAIL"

        trunc_gguf = tmp_path / "trunc.gguf"
        trunc_gguf.write_bytes(b"GGUF\x03\x00\x00\x00")
        assert verify_converted_model(trunc_gguf).status == "FAIL"

        # SafeTensors zero tensors & out-of-bounds data_offsets
        empty_hdr = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
        zero_st = tmp_path / "zero.safetensors"
        zero_st.write_bytes(struct.pack("<Q", len(empty_hdr)) + empty_hdr + b"\x00" * 16)
        assert verify_converted_model(zero_st).status == "FAIL"

        oob_hdr = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, 9999]}}).encode("utf-8")
        oob_st = tmp_path / "oob.safetensors"
        oob_st.write_bytes(struct.pack("<Q", len(oob_hdr)) + oob_hdr + b"\x00" * 8)
        assert verify_converted_model(oob_st).status == "FAIL"

        # HF dir missing config.json -> FAIL; missing tokenizer only -> WARN
        no_cfg_dir = tmp_path / "no_cfg"
        _write_valid_safetensors(no_cfg_dir / "model.safetensors")
        assert verify_converted_model(no_cfg_dir).status == "FAIL"

        no_tok_dir = tmp_path / "no_tok"
        _write_valid_safetensors(no_tok_dir / "model.safetensors")
        (no_tok_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        assert verify_converted_model(no_tok_dir).status == "WARN"

        # ONNX file and dir
        onnx_file = tmp_path / "model.onnx"
        onnx_file.write_bytes(b"onnx-protobuf-bytes")
        assert verify_converted_model(onnx_file).status == "PASS"
        empty_onnx = tmp_path / "empty.onnx"
        empty_onnx.write_bytes(b"")
        assert verify_converted_model(empty_onnx).status == "FAIL"

        # CoreML .mlpackage
        mlpkg = tmp_path / "model.mlpackage"
        (mlpkg / "Data" / "com.apple.CoreML").mkdir(parents=True)
        (mlpkg / "Manifest.json").write_text(json.dumps({"fileFormatVersion": "1.0.0"}), encoding="utf-8")
        (mlpkg / "Data" / "com.apple.CoreML" / "model.mlmodel").write_bytes(b"mlmodel-bytes")
        assert verify_converted_model(mlpkg).status == "PASS"

        bad_mlpkg = tmp_path / "bad.mlpackage"
        bad_mlpkg.mkdir()
        assert verify_converted_model(bad_mlpkg).status == "FAIL"

        # Nested Diffusers dirs (unet and transformer)
        assert verify_converted_model(diffusers_model_dir).status == "PASS"

        flux_dir = tmp_path / "flux_out"
        (flux_dir / "transformer").mkdir(parents=True)
        (flux_dir / "vae").mkdir(parents=True)
        (flux_dir / "model_index.json").write_text(json.dumps({"_class_name": "FluxPipeline"}), encoding="utf-8")
        _write_valid_safetensors(flux_dir / "transformer" / "diffusion_pytorch_model.safetensors")
        _write_valid_safetensors(flux_dir / "vae" / "diffusion_pytorch_model.safetensors")
        assert verify_converted_model(flux_dir).status == "PASS"

        # write_conversion_receipt on non-existent file path must not mkdir a directory
        nonexistent_gguf = tmp_path / "future_output" / "model.gguf"
        receipt = ConversionReceipt(
            model_name="m",
            source_format="hf_safetensors",
            target_format="gguf",
            output_path=str(nonexistent_gguf),
            file_size_bytes=123,
            sha256_hash="abc",
            verification_status="PASS",
        )
        receipt_path = write_conversion_receipt(nonexistent_gguf, receipt)
        assert not nonexistent_gguf.exists()
        assert receipt_path == nonexistent_gguf.with_suffix(".gguf.receipt.json")
        assert receipt_path.is_file()

    def test_service_toolchains_dispatch_preflight_allow_lossy_and_unknown_preset(
        self,
        hf_safetensors_dir: Path,
        mlx_model_dir: Path,
        diffusers_model_dir: Path,
        tmp_path: Path,
    ) -> None:
        svc = ModelConverterService()
        tc = svc.toolchains()
        for key in ("onnx", "coreml", "diffusion_fp8", "awq", "gptq", "exl2"):
            assert key in tc

        # Dry-run dispatch for Wave-2 targets
        for target in (
            TargetFormat.ONNX,
            TargetFormat.COREML,
            TargetFormat.AWQ,
            TargetFormat.GPTQ,
            TargetFormat.EXL2,
        ):
            res = svc.run_sync(
                ConvertRequest(
                    source_path=hf_safetensors_dir,
                    output_path=tmp_path / f"out_{target.value}",
                    target_format=target,
                    dry_run=True,
                )
            )
            assert res.success, f"{target}: {res.error}"
            assert res.dry_run is True

        diff_res = svc.run_sync(
            ConvertRequest(
                source_path=diffusers_model_dir,
                output_path=tmp_path / "out_diff_fp8",
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=True,
            )
        )
        assert diff_res.success, diff_res.error

        # Unknown preset handled cleanly without KeyError
        bad_pf = svc.preflight(ConvertRequest(source_path=hf_safetensors_dir, preset_id="no_such_preset"))
        assert not bad_pf.ok
        bad_res = svc.run_sync(ConvertRequest(source_path=hf_safetensors_dir, preset_id="no_such_preset", dry_run=True))
        assert not bad_res.success
        assert "no_such_preset" in (bad_res.error or "")

        # Request allow_lossy=False is NOT overridden by preset.default_lossy=True
        lossy_blocked = svc.run_sync(
            ConvertRequest(
                source_path=mlx_model_dir,
                output_path=tmp_path / "mlx_to_gguf.gguf",
                preset_id="gguf_q4_k_m",
                allow_lossy=False,
                dry_run=True,
            )
        )
        assert not lossy_blocked.success
        assert "mất mát" in (lossy_blocked.error or "")

    def test_service_gguf_forwards_real_format_overwrite_and_verification_fail(
        self,
        hf_safetensors_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        svc = ModelConverterService()

        # Real inspection.format (PYTORCH_BIN) must be forwarded to GgufConverterBackend
        bin_dir = tmp_path / "pytorch_bin_model"
        bin_dir.mkdir()
        (bin_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        (bin_dir / "pytorch_model.bin").write_bytes(b"fake-bin")
        res_bin = svc.run_sync(
            ConvertRequest(source_path=bin_dir, output_path=tmp_path / "bin.gguf", target_format=TargetFormat.GGUF, dry_run=True)
        )
        assert not res_bin.success
        assert "PYTORCH_BIN" in (res_bin.error or "") or "pytorch_bin" in (res_bin.error or "")

        # Verify base_model_path and overwrite forwarding in _run_gguf
        captured: dict[str, object] = {}

        def _capture_gguf_convert(base_req, base_insp, progress_cb=None, cancel_event=None):
            del progress_cb, cancel_event
            captured["base_req"] = base_req
            captured["base_insp"] = base_insp
            return Path(base_req.output_path)

        monkeypatch.setattr(svc._gguf, "convert", _capture_gguf_convert)
        base_model_dir = tmp_path / "base_model"
        base_model_dir.mkdir()
        svc.run_sync(
            ConvertRequest(
                source_path=hf_safetensors_dir,
                output_path=tmp_path / "fwd.gguf",
                target_format=TargetFormat.GGUF,
                base_model_path=base_model_dir,
                overwrite=False,
                dry_run=True,
            )
        )
        assert captured["base_req"].base_model_path == base_model_dir
        assert captured["base_req"].overwrite is False
        assert captured["base_insp"].source_format.value == "hf_safetensors"

        # Verification FAIL flips result.success = False
        out_gguf = tmp_path / "produced.gguf"
        out_gguf.write_bytes(b"CORRUPT")
        monkeypatch.setattr(svc, "toolchains", lambda: {"gguf": {"available": True}})
        monkeypatch.setattr(
            svc,
            "_run_gguf",
            lambda *_a, **_kw: ConversionResult(
                success=True, backend="gguf", target_format=TargetFormat.GGUF, output_path=out_gguf, dry_run=False
            ),
        )
        failed_verify = svc.run_sync(
            ConvertRequest(source_path=hf_safetensors_dir, output_path=out_gguf, target_format=TargetFormat.GGUF, overwrite=True)
        )
        assert not failed_verify.success
        assert failed_verify.verification is not None
        assert failed_verify.verification.status == "FAIL"
        assert failed_verify.error

    def test_service_jobs_cancel_queued_and_conversion_cancelled_error(
        self, hf_safetensors_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        svc = ModelConverterService(max_workers=1)
        blocker = threading.Event()
        entered = threading.Event()

        def _slow_or_cancel(req: ConvertRequest, *, progress_cb=None, cancel_event=None):
            del progress_cb, cancel_event
            if req.output_path == tmp_path / "job1.gguf":
                entered.set()
                blocker.wait(timeout=3.0)
                raise ConversionCancelledError("cancelled in runner")
            return ConversionResult(success=True, target_format=TargetFormat.GGUF, dry_run=True)

        monkeypatch.setattr(svc, "run_sync", _slow_or_cancel)

        job1 = svc.start_job(
            ConvertRequest(source_path=hf_safetensors_dir, output_path=tmp_path / "job1.gguf", target_format=TargetFormat.GGUF, dry_run=True)
        )
        assert entered.wait(timeout=2.0)

        job2 = svc.start_job(
            ConvertRequest(source_path=hf_safetensors_dir, output_path=tmp_path / "job2.gguf", target_format=TargetFormat.GGUF, dry_run=True)
        )
        assert job2.status == JobStatus.QUEUED
        assert svc.cancel_job(job2.job_id) is True
        assert job2.status == JobStatus.CANCELLED

        blocker.set()
        deadline = time.monotonic() + 2.0
        while job1.status in {JobStatus.QUEUED, JobStatus.RUNNING} and time.monotonic() < deadline:
            time.sleep(0.02)
        assert job1.status == JobStatus.CANCELLED
