"""Unit tests for OnnxCoremlBackend (ONNX & Apple CoreML conversion backend)."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import platform
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dataforge_workbench.converter.backends import onnx_coreml as onnx_coreml_mod
from dataforge_workbench.converter.backends.onnx_coreml import (
    COREML_SUPPORTED_QUANTIZATIONS,
    ONNX_SUPPORTED_QUANTIZATIONS,
    OnnxCoremlBackend,
)
from dataforge_workbench.converter.base import (
    ConverterBackend,
    ConvertRequest,
    ModelFormat,
    ModelInspection,
    TargetFormat,
)


@pytest.fixture()
def hf_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "qwen_hf"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"\x00" * 64)
    return model_dir


@pytest.fixture()
def hf_inspection(hf_model_dir: Path) -> ModelInspection:
    return ModelInspection(
        path=hf_model_dir,
        format=ModelFormat.HF_SAFETENSORS,
        size_bytes=1_000_000_000,
        architecture="Qwen2ForCausalLM",
        model_type="qwen2",
        dtype="float16",
    )


class TestInstantiationAndModuleSafety:
    def test_instantiation_and_supported_targets(self) -> None:
        backend = OnnxCoremlBackend()
        assert isinstance(backend, ConverterBackend)
        assert backend.name == "onnx_coreml"
        assert backend.backend_id == "onnx_coreml"
        assert backend.supported_targets() == {TargetFormat.ONNX, TargetFormat.COREML}
        assert backend.supports(ModelFormat.HF_SAFETENSORS, TargetFormat.ONNX)
        assert backend.supports(ModelFormat.HF_SAFETENSORS, TargetFormat.COREML)
        assert backend.supports(ModelFormat.ONNX, TargetFormat.COREML)
        assert not backend.supports(ModelFormat.GGUF, TargetFormat.ONNX)
        assert not backend.supports(ModelFormat.HF_SAFETENSORS, TargetFormat.GGUF)

    def test_top_level_imports_are_stdlib_only(self) -> None:
        source_path = Path(onnx_coreml_mod.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root in sys.stdlib_module_names or root == "dataforge_workbench"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".", 1)[0]
                assert root in sys.stdlib_module_names or root == "dataforge_workbench"

    def test_estimate_bytes_scales_with_quantization(self, hf_inspection: ModelInspection, hf_model_dir: Path) -> None:
        backend = OnnxCoremlBackend()
        out_fp32, peak_fp32 = backend.estimate_bytes(
            hf_inspection,
            ConvertRequest(source_path=hf_model_dir, target_format=TargetFormat.ONNX, quantization="fp32"),
        )
        out_int8, peak_int8 = backend.estimate_bytes(
            hf_inspection,
            ConvertRequest(source_path=hf_model_dir, target_format=TargetFormat.ONNX, quantization="int8"),
        )
        out_pal, peak_pal = backend.estimate_bytes(
            hf_inspection,
            ConvertRequest(source_path=hf_model_dir, target_format=TargetFormat.COREML, quantization="palettized_4bit"),
        )
        assert 0 < out_int8 < out_fp32
        assert peak_fp32 >= out_fp32
        assert peak_int8 > out_int8
        assert 0 < out_pal < peak_pal


class TestDryRunPlans:
    @pytest.mark.parametrize("quant", ONNX_SUPPORTED_QUANTIZATIONS)
    def test_onnx_dry_run_command_plans(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        quant: str,
    ) -> None:
        fake_cli = tmp_path / "bin" / "optimum-cli"
        fake_cli.parent.mkdir(parents=True, exist_ok=True)
        fake_cli.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_cli.chmod(0o755)
        monkeypatch.setattr(shutil, "which", lambda name: str(fake_cli) if "optimum-cli" in name else None)

        backend = OnnxCoremlBackend()
        req = ConvertRequest(
            source_path=hf_model_dir,
            output_path=tmp_path / f"onnx_{quant}",
            target_format=TargetFormat.ONNX,
            quantization=quant,
            dry_run=True,
            options={"task": "text-generation-with-past", "opset": 17, "trust_remote_code": True},
        )
        res = backend.convert(req)
        assert res.success is True, res.error
        assert res.dry_run is True
        assert res.status == "dry_run"
        assert res.backend == "onnx_coreml"
        assert res.target_format == TargetFormat.ONNX
        assert res.plan["quantization"] == quant

        first_cmd = res.command_plan[0]
        assert str(fake_cli) == first_cmd[0]
        assert "export" in first_cmd and "onnx" in first_cmd
        assert "--task" in first_cmd and "text-generation-with-past" in first_cmd
        assert "--opset" in first_cmd and "17" in first_cmd
        assert "--trust-remote-code" in first_cmd

        if quant == "int8":
            assert len(res.command_plan) == 2
            assert "--dtype" in first_cmd and "fp32" in first_cmd
            second_cmd_str = " ".join(res.command_plan[1])
            assert "onnxruntime.quantization" in second_cmd_str
            assert "quantize_dynamic" in second_cmd_str
            assert "QInt8" in second_cmd_str
        else:
            assert len(res.command_plan) == 1
            assert "--dtype" in first_cmd and quant in first_cmd

    @pytest.mark.parametrize("quant", COREML_SUPPORTED_QUANTIZATIONS)
    def test_coreml_dry_run_command_plans(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        quant: str,
    ) -> None:
        backend = OnnxCoremlBackend()
        req = ConvertRequest(
            source_path=hf_model_dir,
            output_path=tmp_path / f"coreml_{quant}",
            target_format=TargetFormat.COREML,
            quantization=quant,
            dry_run=True,
            options={"compute_units": "ALL", "minimum_deployment_target": "macOS14"},
        )
        res = backend.convert(req)
        assert res.success is True, res.error
        assert res.dry_run is True
        assert res.status == "dry_run"
        assert res.target_format == TargetFormat.COREML
        assert res.output_path is not None
        assert res.output_path.suffix == ".mlpackage"
        assert res.plan["artifact_type"] == "mlpackage"
        assert res.plan["quantization"] == quant
        assert len(res.command_plan) == 1

        cmd_text = " ".join(res.command_plan[0])
        assert "coremltools" in cmd_text
        assert "FLOAT16" in cmd_text
        assert "# source_format=" not in cmd_text
        ast.parse(res.command_plan[0][2])
        if quant == "int8":
            assert "linear_quantize_weights" in cmd_text
        elif quant == "palettized_4bit":
            assert "palettize_weights" in cmd_text
            assert "nbits=4" in cmd_text


class TestMissingDependencyHandling:
    def test_missing_onnx_deps_fail_closed_gracefully(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        monkeypatch.setattr(onnx_coreml_mod, "_discover_optimum_cli", lambda: None)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        backend = OnnxCoremlBackend()
        tc = backend.check_toolchain(TargetFormat.ONNX)
        assert tc.available is False
        assert "optimum" in tc.missing_packages
        assert "onnx" in tc.missing_packages
        assert "torch" in tc.missing_packages
        assert "transformers" in tc.missing_packages
        assert "pip install" in tc.install_hint

        req = ConvertRequest(
            source_path=hf_model_dir,
            output_path=tmp_path / "onnx_out",
            target_format=TargetFormat.ONNX,
            quantization="int8",
            dry_run=False,
        )
        preflight = backend.preflight(req)
        assert preflight.ok is False
        assert preflight.toolchain_ready is False
        assert any(i.code == "TOOLCHAIN_UNAVAILABLE" for i in preflight.issues)

        res = backend.convert(req)
        assert res.success is False
        assert res.status == "failed"
        assert res.error is not None
        assert "missing" in res.error.lower()

    def test_missing_coreml_deps_on_darwin_fails_gracefully(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        monkeypatch.setattr(platform, "machine", lambda: "arm64")
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        backend = OnnxCoremlBackend()
        tc = backend.check_toolchain(TargetFormat.COREML)
        assert tc.available is False
        assert "coremltools" in tc.missing_packages
        assert "coremltools" in tc.install_hint

        req = ConvertRequest(
            source_path=hf_model_dir,
            output_path=tmp_path / "model.mlpackage",
            target_format=TargetFormat.COREML,
            quantization="fp16",
            dry_run=False,
        )
        res = backend.convert(req)
        assert res.success is False
        assert res.status == "failed"
        assert res.error is not None
        assert "coremltools" in res.error

    def test_coreml_non_macos_platform_fails_closed(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        monkeypatch.setattr(platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: SimpleNamespace())

        backend = OnnxCoremlBackend()
        tc = backend.check_toolchain(TargetFormat.COREML)
        assert tc.available is False
        assert "macOS" in tc.message

        res = backend.convert(
            ConvertRequest(
                source_path=hf_model_dir,
                output_path=tmp_path / "model.mlpackage",
                target_format=TargetFormat.COREML,
                quantization="fp16",
                dry_run=False,
            )
        )
        assert res.success is False
        assert "macOS" in (res.error or "")


class TestValidationAndRejection:
    @pytest.mark.parametrize(
        ("target", "bad_quant"),
        [
            (TargetFormat.ONNX, "q4_k_m"),
            (TargetFormat.ONNX, "palettized_4bit"),
            (TargetFormat.ONNX, "bogus"),
            (TargetFormat.COREML, "fp32"),
            (TargetFormat.COREML, "q4_k_m"),
            (TargetFormat.COREML, "nf4"),
        ],
    )
    def test_invalid_quantization_rejected(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        target: TargetFormat,
        bad_quant: str,
    ) -> None:
        backend = OnnxCoremlBackend()
        req = ConvertRequest(
            source_path=hf_model_dir,
            output_path=tmp_path / "invalid_out",
            target_format=target,
            quantization=bad_quant,
            dry_run=True,
        )

        with pytest.raises(ValueError, match="Invalid"):
            backend.validate_request(req)

        preflight = backend.preflight(req)
        assert preflight.ok is False
        assert any(i.code == "INVALID_QUANTIZATION" for i in preflight.issues)

        res = backend.convert(req)
        assert res.success is False
        assert res.status == "failed"
        assert bad_quant in (res.error or "")

    def test_unsupported_target_and_source_rejected(self, tmp_path: Path) -> None:
        backend = OnnxCoremlBackend()
        gguf_path = tmp_path / "model.gguf"
        gguf_path.write_bytes(b"GGUF\x03\x00\x00\x00")

        res_bad_target = backend.convert(
            ConvertRequest(source_path=gguf_path, target_format=TargetFormat.GGUF, dry_run=True)
        )
        assert res_bad_target.success is False
        assert "Unsupported target format" in (res_bad_target.error or "")

        res_bad_source = backend.convert(
            ConvertRequest(source_path=gguf_path, target_format=TargetFormat.ONNX, dry_run=True)
        )
        assert res_bad_source.success is False
        assert "cannot be converted" in (res_bad_source.error or "")

    @pytest.mark.parametrize("bad_opset", ["not_an_int", 0, -5, True, 17.5])
    def test_invalid_opset_returns_failed_result(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        bad_opset: Any,
    ) -> None:
        backend = OnnxCoremlBackend()
        res = backend.convert(
            ConvertRequest(
                source_path=hf_model_dir,
                output_path=tmp_path / "bad_opset_out",
                target_format=TargetFormat.ONNX,
                quantization="fp32",
                dry_run=True,
                options={"opset": bad_opset},
            )
        )
        assert res.success is False
        assert res.status == "failed"
        assert "opset" in (res.error or "").lower()


class TestZeroRootDiscoveryAndMockedExecution:
    @pytest.mark.skipif(os.name == "nt", reason="POSIX chmod executable bit check not enforceable on Windows")
    def test_zero_root_discovery_finds_toolchain_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        custom_dir = tmp_path / "toolchains"
        bin_dir = custom_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        cli = bin_dir / "optimum-cli"
        cli.write_text("#!/bin/sh\n", encoding="utf-8")
        cli.chmod(0o755)

        monkeypatch.setattr(shutil, "which", lambda _name: None)
        monkeypatch.setenv("DATAFORGE_TOOLCHAIN_DIR", str(custom_dir))

        found = onnx_coreml_mod._discover_optimum_cli()
        assert found == cli

    def test_mocked_onnx_int8_execution_and_cancel(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        backend = OnnxCoremlBackend()
        monkeypatch.setattr(
            backend,
            "_check_onnx_toolchain",
            lambda **_kw: onnx_coreml_mod.ToolchainStatus(
                backend="onnx_coreml",
                available=True,
                binary_paths={"optimum-cli": "/tmp/optimum-cli"},
                versions={"optimum": "1.0", "onnx": "1.16", "onnxruntime": "1.18", "torch": "2.4", "transformers": "4.44"},
                message="ready",
            ),
        )

        # Cancellation before execution
        ev = threading.Event()
        ev.set()
        out_dir = tmp_path / "onnx_int8_out"
        cancelled_res = backend.convert(
            ConvertRequest(
                source_path=hf_model_dir,
                output_path=out_dir,
                target_format=TargetFormat.ONNX,
                quantization="int8",
                dry_run=False,
            ),
            cancel_event=ev,
        )
        assert cancelled_res.success is False
        assert cancelled_res.cancelled is True
        assert cancelled_res.status == "cancelled"

        # Mocked successful export + dynamic INT8 quantization
        def _fake_run_subprocess(
            *,
            cmd: list[str],
            progress_cb: Any,
            cancel_event: Any,
            step_base: float,
            step_span: float,
            step_label: str,
        ) -> tuple[int, list[str], bool]:
            del progress_cb, cancel_event, step_base, step_span, step_label
            export_target = Path(cmd[-1])
            export_target.mkdir(parents=True, exist_ok=True)
            (export_target / "model.onnx").write_bytes(b"fp32-onnx-bytes")
            return 0, ["exported ok"], False

        monkeypatch.setattr(backend, "_run_subprocess", _fake_run_subprocess)

        fake_quant_mod = SimpleNamespace(
            QuantType=SimpleNamespace(QInt8="QInt8"),
            quantize_dynamic=lambda *, model_input, model_output, weight_type: Path(model_output).write_bytes(
                f"int8:{weight_type}:{Path(model_input).name}".encode("utf-8")
            ),
        )
        fake_ort_mod = SimpleNamespace(quantization=fake_quant_mod)
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort_mod)
        monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_quant_mod)

        progress_updates: list[tuple[float, str]] = []
        ok_res = backend.convert(
            ConvertRequest(
                source_path=hf_model_dir,
                output_path=out_dir,
                target_format=TargetFormat.ONNX,
                quantization="int8",
                dry_run=False,
            ),
            progress_cb=lambda frac, msg: progress_updates.append((frac, msg)),
        )
        assert ok_res.success is True, ok_res.error
        assert ok_res.status == "completed"
        assert (out_dir / "model.onnx").read_bytes() == b"int8:QInt8:model.onnx"
        assert (out_dir / "tokenizer.json").is_file()
        assert ok_res.metrics["quantized_files"] == ["model.onnx"]
        assert progress_updates and progress_updates[-1][0] == 1.0

    def test_onnx_int8_preserves_relative_paths_and_external_data(
        self,
        hf_model_dir: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        backend = OnnxCoremlBackend()
        monkeypatch.setattr(
            backend,
            "_check_onnx_toolchain",
            lambda **_kw: onnx_coreml_mod.ToolchainStatus(
                backend="onnx_coreml",
                available=True,
                binary_paths={"optimum-cli": "/tmp/optimum-cli"},
                versions={"optimum": "1.0", "onnx": "1.16", "onnxruntime": "1.18", "torch": "2.4", "transformers": "4.44"},
                message="ready",
            ),
        )

        def _fake_run_subprocess(
            *,
            cmd: list[str],
            progress_cb: Any,
            cancel_event: Any,
            step_base: float,
            step_span: float,
            step_label: str,
        ) -> tuple[int, list[str], bool]:
            del progress_cb, cancel_event, step_base, step_span, step_label
            export_target = Path(cmd[-1])
            (export_target / "encoder").mkdir(parents=True, exist_ok=True)
            (export_target / "decoder").mkdir(parents=True, exist_ok=True)
            (export_target / "encoder" / "model.onnx").write_bytes(b"enc-fp32")
            (export_target / "encoder" / "model.onnx_data").write_bytes(b"enc-ext")
            (export_target / "decoder" / "model.onnx").write_bytes(b"dec-fp32")
            (export_target / "decoder" / "model.onnx.data").write_bytes(b"dec-ext")
            return 0, ["exported ok"], False

        monkeypatch.setattr(backend, "_run_subprocess", _fake_run_subprocess)
        fake_quant_mod = SimpleNamespace(
            QuantType=SimpleNamespace(QInt8="QInt8"),
            quantize_dynamic=lambda *, model_input, model_output, weight_type: Path(model_output).write_bytes(
                f"int8:{Path(model_input).parent.name}/{Path(model_input).name}".encode("utf-8")
            ),
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(quantization=fake_quant_mod))
        monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_quant_mod)

        out_dir = tmp_path / "onnx_multifile_int8"
        res = backend.convert(
            ConvertRequest(
                source_path=hf_model_dir,
                output_path=out_dir,
                target_format=TargetFormat.ONNX,
                quantization="int8",
                dry_run=False,
            )
        )
        assert res.success is True, res.error
        assert (out_dir / "encoder" / "model.onnx").read_bytes() == b"int8:encoder/model.onnx"
        assert (out_dir / "decoder" / "model.onnx").read_bytes() == b"int8:decoder/model.onnx"
        assert (out_dir / "encoder" / "model.onnx_data").read_bytes() == b"enc-ext"
        assert (out_dir / "decoder" / "model.onnx.data").read_bytes() == b"dec-ext"
        assert res.metrics["quantized_files"] == ["decoder/model.onnx", "encoder/model.onnx"]
        assert res.metrics["onnx_files"] == ["decoder/model.onnx", "encoder/model.onnx"]
