"""Unit tests for AwqGptqBackend (AWQ, GPTQ, and EXL2 quantization)."""

from __future__ import annotations

import ast
import json
import struct
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from dataforge_workbench.converter.backends import awq_gptq as awq_gptq_mod
from dataforge_workbench.converter.backends.awq_gptq import (
    AwqGptqBackend,
    InvalidQuantizationError,
)
from dataforge_workbench.converter.base import (
    ConversionCancelledError,
    ConversionError,
    ConverterBackend,
    ConvertRequest,
    ModelFormat,
    ModelInspection,
    ToolchainMissingError,
)


def _create_hf_model_dir(root: Path, name: str = "hf_qwen_model") -> Path:
    model_dir = root / name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": 2048,
                "num_hidden_layers": 24,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    raw = b"\x00\x3c" * 8
    header = json.dumps(
        {
            "model.embed_tokens.weight": {
                "dtype": "F16",
                "shape": [4, 2],
                "data_offsets": [0, len(raw)],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    (model_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + raw
    )
    return model_dir


def _create_calibration_jsonl(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"text": "DataForge calibration sample one."}\n'
        '{"text": "DataForge calibration sample two."}\n',
        encoding="utf-8",
    )
    return path


def _fake_find_spec(present: set[str]):
    def _finder(name: str, package: str | None = None):
        if name in present:
            return MagicMock(name=f"spec_{name}")
        return None

    return _finder


class TestStdlibOnlyAndInheritance:
    def test_imports_strictly_stdlib_and_internal(self) -> None:
        source_path = Path(awq_gptq_mod.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root in sys.stdlib_module_names or root == "dataforge_workbench"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".", 1)[0]
                assert root in sys.stdlib_module_names or root == "dataforge_workbench"

    def test_inherits_converter_backend(self) -> None:
        backend = AwqGptqBackend()
        assert isinstance(backend, ConverterBackend)
        assert backend.backend_id == "awq_gptq"
        assert backend.supports_method("awq")
        assert backend.supports_method("gptq")
        assert backend.supports_method("exl2")
        assert not backend.supports_method("gguf")


class TestToolchainAvailability:
    def test_check_toolchain_all_missing_provides_zero_root_hints(self) -> None:
        backend = AwqGptqBackend()
        with patch("importlib.util.find_spec", side_effect=_fake_find_spec(set())):
            status = backend.check_toolchain()

        assert status.available is False
        assert set(status.missing_packages) >= {"autoawq", "gptqmodel|auto_gptq", "exllamav2"}
        assert "pip install" in status.install_hint
        assert "sudo" not in status.install_hint.lower()
        assert "--user" in status.install_hint

    @pytest.mark.parametrize(
        ("method", "present_mod", "expected_key"),
        [
            ("awq", "awq", "autoawq"),
            ("gptq", "gptqmodel", "gptqmodel"),
            ("gptq", "auto_gptq", "auto_gptq"),
            ("exl2", "exllamav2", "exllamav2"),
        ],
    )
    def test_check_toolchain_per_method_lazy(
        self,
        method: str,
        present_mod: str,
        expected_key: str,
    ) -> None:
        backend = AwqGptqBackend()
        with (
            patch("importlib.util.find_spec", side_effect=_fake_find_spec({present_mod})),
            patch("importlib.metadata.version", return_value="1.2.3"),
        ):
            status = backend.check_toolchain(method)

        assert status.available is True
        assert expected_key in status.versions
        assert status.versions[expected_key] == "1.2.3"

    def test_non_dry_run_returns_failure_when_tool_unavailable(
        self, tmp_path: Path
    ) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        cal_file = _create_calibration_jsonl(tmp_path / "cal.jsonl")
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / "out_awq",
            options={"method": "awq", "calibration_path": str(cal_file)},
        )
        with patch("importlib.util.find_spec", side_effect=_fake_find_spec(set())):
            res = backend.convert(req, dry_run=False)
        assert res.success is False
        assert res.status == "failed"
        assert res.error is not None
        assert "pip install" in res.error

    def test_supported_targets_handles_optional_enum_members(self) -> None:
        backend = AwqGptqBackend()
        targets = backend.supported_targets()
        assert isinstance(targets, set)
        for name in ("AWQ", "GPTQ", "EXL2"):
            member = getattr(awq_gptq_mod.TargetFormat, name, None)
            if member is not None:
                assert member in targets


class TestDryRunPlansAllMethods:
    @pytest.mark.parametrize("kernel", ["gemm", "gemv"])
    def test_awq_dry_run_plan(self, tmp_path: Path, kernel: str) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        cal_file = _create_calibration_jsonl(tmp_path / "cal.jsonl")
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / f"out_awq_{kernel}",
            dry_run=True,
            options={
                "method": "awq",
                "bits": 4,
                "kernel": kernel,
                "group_size": 128,
                "calibration_path": str(cal_file),
            },
        )
        res = backend.convert(req)
        assert res.success is True
        assert res.dry_run is True
        assert res.status == "dry_run"
        assert res.target_format == "awq"
        assert res.plan["method"] == "awq"
        assert res.plan["quant_config"] == {
            "quant_method": "awq",
            "w_bit": 4,
            "q_group_size": 128,
            "version": kernel.upper(),
            "zero_point": True,
        }
        assert len(res.command_plan) == 1
        cmd = res.command_plan[0]
        assert "--version" in cmd and kernel.upper() in cmd
        assert "--group-size" in cmd and "128" in cmd

    @pytest.mark.parametrize("bits", [4, 8])
    @pytest.mark.parametrize("desc_act", [False, True])
    def test_gptq_dry_run_plan(self, tmp_path: Path, bits: int, desc_act: bool) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        cal_file = _create_calibration_jsonl(tmp_path / "cal.jsonl")
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / f"out_gptq_{bits}",
            dry_run=True,
            options={
                "method": "gptq",
                "bits": bits,
                "desc_act": desc_act,
                "group_size": 128,
                "calibration_path": str(cal_file),
            },
        )
        with patch("importlib.util.find_spec", side_effect=_fake_find_spec({"gptqmodel"})):
            res = backend.convert(req)

        assert res.success is True
        assert res.dry_run is True
        assert res.target_format == "gptq"
        assert res.plan["engine"] == "gptqmodel"
        assert res.plan["quant_config"]["bits"] == bits
        assert res.plan["quant_config"]["desc_act"] is desc_act
        assert res.plan["quant_config"]["group_size"] == 128
        cmd = res.command_plan[0]
        assert "--bits" in cmd and str(bits) in cmd
        assert "--desc-act" in cmd and ("true" if desc_act else "false") in cmd

    @pytest.mark.parametrize("bpw", [2.5, 4.125, 4.25, 8.0])
    def test_exl2_dry_run_plan(self, tmp_path: Path, bpw: float) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        cal_file = _create_calibration_jsonl(tmp_path / "cal.jsonl")
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / f"out_exl2_{bpw}",
            dry_run=True,
            options={
                "method": "exl2",
                "bpw": bpw,
                "calibration_path": str(cal_file),
            },
        )
        res = backend.convert(req)
        assert res.success is True
        assert res.dry_run is True
        assert res.target_format == "exl2"
        assert res.plan["quant_config"]["bpw"] == pytest.approx(bpw)
        cmd = res.command_plan[0]
        assert "--bpw" in cmd and f"{bpw:.4g}" in cmd

    def test_estimate_bytes_scales_with_method(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        inspection = ModelInspection(
            path=model_dir,
            format=ModelFormat.HF_SAFETENSORS,
            size_bytes=16_000_000_000,
            estimated_params=8_000_000_000,
        )
        out_4, peak_4 = backend.estimate_bytes(
            inspection, ConvertRequest(source_path=model_dir, options={"method": "gptq", "bits": 4})
        )
        out_8, peak_8 = backend.estimate_bytes(
            inspection, ConvertRequest(source_path=model_dir, options={"method": "gptq", "bits": 8})
        )
        assert 0 < out_4 < out_8
        assert peak_4 >= out_4
        assert peak_8 >= out_8


class TestCalibrationValidation:
    def test_non_dry_run_fails_closed_without_calibration(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / "out_awq",
            dry_run=False,
            options={"method": "awq"},
        )
        with pytest.raises((InvalidQuantizationError, ConversionError), match="Calibration data is required"):
            backend.validate_calibration(req, dry_run=False)
        res = backend.convert(req)
        assert res.success is False
        assert res.status == "failed"
        assert "Calibration data is required" in (res.error or "")

    def test_non_dry_run_fails_closed_on_missing_or_empty_calibration_file(
        self, tmp_path: Path
    ) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()

        missing_req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / "out_gptq",
            options={"method": "gptq", "calibration_path": str(tmp_path / "missing.jsonl")},
        )
        res_missing = backend.convert(missing_req, dry_run=False)
        assert res_missing.success is False
        assert "does not exist" in (res_missing.error or "")

        empty_file = tmp_path / "empty.jsonl"
        empty_file.write_text("", encoding="utf-8")
        empty_req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / "out_gptq2",
            options={"method": "gptq", "calibration_path": str(empty_file)},
        )
        res_empty = backend.convert(empty_req, dry_run=False)
        assert res_empty.success is False
        assert "empty" in (res_empty.error or "")

    def test_builtin_calibration_preset_emits_explicit_warning(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / "out_exl2",
            dry_run=True,
            options={"method": "exl2", "bpw": 4.0, "calibration_preset": "wikitext2"},
        )
        res = backend.convert(req)
        assert res.success is True
        assert res.plan["calibration"]["mode"] == "preset"
        assert res.plan["calibration"]["preset"] == "wikitext2"
        assert any("wikitext2" in w and "built-in calibration preset" in w for w in res.warnings)

    def test_unknown_calibration_preset_rejected(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / "out_awq",
            dry_run=True,
            options={"method": "awq", "calibration_preset": "nonexistent_ds"},
        )
        res = backend.convert(req)
        assert res.success is False
        assert res.status == "failed"
        assert "Unknown calibration_preset" in (res.error or "")

    def test_dry_run_without_calibration_succeeds_with_warning(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / "out_awq",
            dry_run=True,
            options={"method": "awq"},
        )
        res = backend.convert(req)
        assert res.success is True
        assert res.plan["calibration"]["mode"] == "unset"
        assert any("fail-closed" in w for w in res.warnings)


class TestInvalidParameterRejection:
    @pytest.mark.parametrize("bad_bits", [2, 3, 5, 8, 0, -4, True, "3bit"])
    def test_awq_rejects_invalid_bits(self, tmp_path: Path, bad_bits) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            dry_run=True,
            options={"method": "awq", "bits": bad_bits},
        )
        with pytest.raises(InvalidQuantizationError):
            backend.validate_quant_spec(req)
        res = backend.convert(req)
        assert res.success is False
        assert res.status == "failed"

    def test_awq_rejects_invalid_kernel_and_group_size(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        res_kernel = backend.convert(
            ConvertRequest(source_path=model_dir, dry_run=True, options={"method": "awq", "kernel": "marlin"})
        )
        assert res_kernel.success is False
        assert "kernel" in (res_kernel.error or "")

        res_gs = backend.convert(
            ConvertRequest(source_path=model_dir, dry_run=True, options={"method": "awq", "group_size": 16})
        )
        assert res_gs.success is False
        assert "group_size" in (res_gs.error or "")

    @pytest.mark.parametrize("bad_bits", [2, 3, 5, 6, 16, 0, -1, False, "2bit"])
    def test_gptq_rejects_invalid_bits(self, tmp_path: Path, bad_bits) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            dry_run=True,
            options={"method": "gptq", "bits": bad_bits},
        )
        with pytest.raises(InvalidQuantizationError):
            backend.validate_quant_spec(req)
        res = backend.convert(req)
        assert res.success is False
        assert res.status == "failed"

    def test_gptq_rejects_invalid_group_size_damp_and_engine(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        r1 = backend.convert(
            ConvertRequest(source_path=model_dir, dry_run=True, options={"method": "gptq", "group_size": 100})
        )
        assert r1.success is False and "group_size" in (r1.error or "")
        r2 = backend.convert(
            ConvertRequest(source_path=model_dir, dry_run=True, options={"method": "gptq", "damp_percent": 1.2})
        )
        assert r2.success is False and "damp_percent" in (r2.error or "")
        r3 = backend.convert(
            ConvertRequest(source_path=model_dir, dry_run=True, options={"method": "gptq", "engine": "unknown"})
        )
        assert r3.success is False and "engine" in (r3.error or "")

    @pytest.mark.parametrize(
        "bad_bpw",
        [2.49, 2.0, 0.0, -4.0, 8.01, 16.0, float("nan"), float("inf"), True, "invalid"],
    )
    def test_exl2_rejects_invalid_bpw(self, tmp_path: Path, bad_bpw) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        req = ConvertRequest(
            source_path=model_dir,
            dry_run=True,
            options={"method": "exl2", "bpw": bad_bpw},
        )
        with pytest.raises(InvalidQuantizationError):
            backend.validate_quant_spec(req)
        res = backend.convert(req)
        assert res.success is False

    def test_exl2_rejects_invalid_head_bits_and_unknown_method(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        r1 = backend.convert(
            ConvertRequest(source_path=model_dir, dry_run=True, options={"method": "exl2", "head_bits": 5})
        )
        assert r1.success is False and "head_bits" in (r1.error or "")
        r2 = backend.convert(
            ConvertRequest(source_path=model_dir, dry_run=True, options={"method": "gguf"})
        )
        assert r2.success is False and "Unsupported quantization method" in (r2.error or "")

    def test_string_boolean_parsing(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        backend = AwqGptqBackend()
        awq_res = backend.convert(
            ConvertRequest(
                source_path=model_dir,
                dry_run=True,
                options={"method": "awq", "zero_point": "false"},
            )
        )
        assert awq_res.success is True
        assert awq_res.plan["quant_config"]["zero_point"] is False
        assert "--zero-point" in awq_res.command_plan[0] and "false" in awq_res.command_plan[0]

        gptq_res = backend.convert(
            ConvertRequest(
                source_path=model_dir,
                dry_run=True,
                options={"method": "gptq", "desc_act": "true", "sym": "false"},
            )
        )
        assert gptq_res.success is True
        assert gptq_res.plan["quant_config"]["desc_act"] is True
        assert gptq_res.plan["quant_config"]["sym"] is False

        bad_bool = backend.convert(
            ConvertRequest(
                source_path=model_dir,
                dry_run=True,
                options={"method": "awq", "zero_point": "maybe"},
            )
        )
        assert bad_bool.success is False
        assert "boolean" in (bad_bool.error or "").lower()


class TestRunnerSourceContracts:
    def test_runner_sources_parse_and_support_presets_and_parquet(self) -> None:
        awq_src = awq_gptq_mod._build_awq_runner_source()
        gptq_src = awq_gptq_mod._build_gptq_runner_source()
        exl2_src = awq_gptq_mod._build_exl2_runner_source()

        for src in (awq_src, gptq_src, exl2_src):
            ast.parse(src)

        for preset in ("wikitext2", "c4", "pileval", "openorca"):
            assert preset in awq_src
            assert preset in gptq_src
            assert preset in exl2_src

        assert ".parquet" in awq_src
        assert ".parquet" in gptq_src
        assert "args.calibration_preset" in exl2_src
        assert "to_parquet" in exl2_src

    def test_calibration_loader_executes_parquet_and_presets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json as _json
        import pathlib as _pathlib

        ns: dict[str, object] = {"json": _json, "pathlib": _pathlib}
        exec(compile(awq_gptq_mod._calibration_loader_source(), "<cal_loader>", "exec"), ns)
        load_fn = ns["_load_calibration_texts"]

        pq_file = tmp_path / "cal.parquet"
        pq_file.write_bytes(b"PAR1")

        class _FakeTable:
            column_names = ["text"]

            def __getitem__(self, _k: str) -> SimpleNamespace:
                return SimpleNamespace(to_pylist=lambda: ["row one", "row two"])

        fake_pq = SimpleNamespace(read_table=lambda _p: _FakeTable())
        monkeypatch.setitem(sys.modules, "pyarrow", SimpleNamespace(parquet=fake_pq))
        monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)
        assert load_fn(str(pq_file), "", 8) == ["row one", "row two"]

        # Test pandas fallback when pyarrow.parquet raises ImportError
        monkeypatch.delitem(sys.modules, "pyarrow.parquet", raising=False)
        monkeypatch.setitem(sys.modules, "pyarrow", SimpleNamespace())

        class _FakeDF:
            columns = ["content"]

            def __getitem__(self, _k: str) -> SimpleNamespace:
                return SimpleNamespace(tolist=lambda: ["pd row 1"])

        monkeypatch.setitem(sys.modules, "pandas", SimpleNamespace(read_parquet=lambda _p: _FakeDF()))
        assert load_fn(str(pq_file), "", 8) == ["pd row 1"]

        # Test built-in presets mapping
        seen_calls: list[tuple[str, str | None, str]] = []

        def _fake_load_dataset(repo: str, cfg: str | None, split: str):
            seen_calls.append((repo, cfg, split))
            return [{"text": f"sample from {repo}"}]

        monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=_fake_load_dataset))
        for preset in ("wikitext2", "c4", "pileval", "openorca"):
            res = load_fn("", preset, 4)
            assert len(res) == 1 and res[0].startswith("sample from ")
        assert len(seen_calls) == 4


class TestNonDryRunExecution:
    def test_non_dry_run_executes_staged_and_moves_atomically(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        cal_file = _create_calibration_jsonl(tmp_path / "cal.jsonl")
        out_dir = tmp_path / "quantized_awq"
        backend = AwqGptqBackend()

        def _fake_popen(cmd, **kwargs):
            out_idx = cmd.index("--output") + 1
            staged_dir = Path(cmd[out_idx])
            staged_dir.mkdir(parents=True, exist_ok=True)
            (staged_dir / "config.json").write_text('{"quantization_config": {"quant_method": "awq"}}', encoding="utf-8")
            (staged_dir / "model.safetensors").write_bytes(b"AWQ_WEIGHTS")
            proc = MagicMock()
            proc.stdout = iter(["Quantizing layers...\n", "Saved quantized model.\n"])
            proc.wait.return_value = 0
            return proc

        progress_updates: list[tuple[float, str]] = []
        req = ConvertRequest(
            source_path=model_dir,
            output_path=out_dir,
            dry_run=False,
            overwrite=True,
            options={"method": "awq", "kernel": "gemv", "calibration_path": str(cal_file)},
        )
        with (
            patch("importlib.util.find_spec", side_effect=_fake_find_spec({"awq"})),
            patch("importlib.metadata.version", return_value="0.2.8"),
            patch("subprocess.Popen", side_effect=_fake_popen),
        ):
            res = backend.convert(req, progress_cb=lambda f, m: progress_updates.append((f, m)))

        assert res.success is True
        assert res.dry_run is False
        assert res.status == "completed"
        assert res.output_path == out_dir.resolve()
        assert (out_dir / "model.safetensors").is_file()
        assert (out_dir / "tokenizer.json").is_file()
        assert res.output_size_bytes > 0
        assert progress_updates[-1][0] == 1.0

    def test_non_dry_run_respects_cancellation(self, tmp_path: Path) -> None:
        model_dir = _create_hf_model_dir(tmp_path)
        cal_file = _create_calibration_jsonl(tmp_path / "cal.jsonl")
        cancel_event = threading.Event()
        backend = AwqGptqBackend()

        def _fake_popen(cmd, **kwargs):
            proc = MagicMock()

            def _lines():
                yield "Step 1\n"
                cancel_event.set()
                yield "Step 2\n"

            proc.stdout = _lines()
            proc.wait.return_value = 0
            return proc

        req = ConvertRequest(
            source_path=model_dir,
            output_path=tmp_path / "out_cancelled",
            dry_run=False,
            options={"method": "exl2", "bpw": 4.25, "calibration_path": str(cal_file)},
        )
        with (
            patch("importlib.util.find_spec", side_effect=_fake_find_spec({"exllamav2"})),
            patch("importlib.metadata.version", return_value="0.2.5"),
            patch("subprocess.Popen", side_effect=_fake_popen),
        ):
            res = backend.convert(req, cancel_event=cancel_event)

        assert res.success is False
        assert res.cancelled is True
        assert res.status == "cancelled"
        assert not (tmp_path / "out_cancelled").exists()
