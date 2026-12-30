"""Tier-1 unit tests for DataForge Diffusion conversion backend."""

from __future__ import annotations

import ast
import importlib.util
import json
import struct
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from dataforge_workbench.converter.backends.diffusion import (
    DiffusionBackend,
    classify_diffusion_component,
    classify_diffusion_tensor_dtype,
    inspect_diffusion_source,
    is_vae_tensor,
)
from dataforge_workbench.converter.models import (
    ConversionError,
    ConvertRequest,
    ModelFormat,
    ModelInspection,
    TargetFormat,
)


def _write_safetensors_file(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Create a minimal valid SafeTensors binary with header-only zero-filled payloads."""
    header: dict[str, object] = {}
    offset = 0
    dtype_sizes = {"F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1}
    for name, (dtype, shape) in tensors.items():
        elems = 1
        for dim in shape:
            elems *= dim
        nbytes = elems * dtype_sizes.get(dtype, 2)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    if metadata:
        header["__metadata__"] = metadata

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * offset)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


@pytest.fixture()
def sd15_single_file(tmp_path: Path) -> Path:
    return _write_safetensors_file(
        tmp_path / "sd15_v1-5-pruned.safetensors",
        {
            "model.diffusion_model.input_blocks.0.0.weight": ("F16", [4, 4, 3, 3]),
            "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": ("F16", [8, 768]),
            "first_stage_model.encoder.conv_in.weight": ("F16", [4, 3, 3, 3]),
            "first_stage_model.decoder.conv_out.weight": ("F16", [3, 4, 3, 3]),
            "cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight": ("F16", [8, 8]),
        },
        metadata={"modelspec.architecture": "stable-diffusion-v1"},
    )


@pytest.fixture()
def sdxl_diffusers_dir(tmp_path: Path) -> Path:
    root = tmp_path / "sdxl_base_1_0"
    (root / "unet").mkdir(parents=True)
    (root / "vae").mkdir(parents=True)
    (root / "text_encoder").mkdir(parents=True)
    (root / "text_encoder_2").mkdir(parents=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "StableDiffusionXLPipeline"}), encoding="utf-8"
    )
    (root / "unet" / "config.json").write_text(
        json.dumps({"cross_attention_dim": 2048}), encoding="utf-8"
    )
    _write_safetensors_file(
        root / "unet" / "diffusion_pytorch_model.safetensors",
        {
            "conv_in.weight": ("F16", [4, 4, 3, 3]),
            "down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight": ("F16", [8, 2048]),
        },
    )
    _write_safetensors_file(
        root / "vae" / "diffusion_pytorch_model.safetensors",
        {
            "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
            "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
            "quant_conv.weight": ("F32", [4, 4, 1, 1]),
        },
    )
    _write_safetensors_file(
        root / "text_encoder" / "model.safetensors",
        {"text_model.encoder.layers.0.self_attn.q_proj.weight": ("F16", [8, 8])},
    )
    _write_safetensors_file(
        root / "text_encoder_2" / "model.safetensors",
        {"text_model.encoder.layers.0.mlp.fc1.weight": ("F16", [8, 8])},
    )
    return root


@pytest.fixture()
def pony_diffusers_dir(tmp_path: Path) -> Path:
    root = tmp_path / "pony_diffusion_v6_xl"
    (root / "unet").mkdir(parents=True)
    (root / "vae").mkdir(parents=True)
    (root / "text_encoder_2").mkdir(parents=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "StableDiffusionXLPipeline"}), encoding="utf-8"
    )
    _write_safetensors_file(
        root / "unet" / "diffusion_pytorch_model.safetensors",
        {"up_blocks.0.resnets.0.conv1.weight": ("BF16", [4, 4, 3, 3])},
    )
    _write_safetensors_file(
        root / "vae" / "diffusion_pytorch_model.safetensors",
        {
            "encoder.down_blocks.0.resnets.0.conv1.weight": ("F16", [4, 4, 3, 3]),
            "decoder.up_blocks.0.resnets.0.conv1.weight": ("F16", [4, 4, 3, 3]),
        },
    )
    return root


@pytest.fixture()
def flux_diffusers_dir(tmp_path: Path) -> Path:
    root = tmp_path / "flux_1_dev"
    (root / "transformer").mkdir(parents=True)
    (root / "vae").mkdir(parents=True)
    (root / "text_encoder").mkdir(parents=True)
    (root / "text_encoder_2").mkdir(parents=True)
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "FluxPipeline"}), encoding="utf-8"
    )
    (root / "transformer" / "config.json").write_text(
        json.dumps({"num_layers": 19, "num_single_layers": 38}), encoding="utf-8"
    )
    _write_safetensors_file(
        root / "transformer" / "diffusion_pytorch_model.safetensors",
        {
            "transformer_blocks.0.attn.to_q.weight": ("BF16", [8, 8]),
            "single_transformer_blocks.0.proj_mlp.weight": ("BF16", [8, 8]),
        },
    )
    _write_safetensors_file(
        root / "vae" / "diffusion_pytorch_model.safetensors",
        {
            "encoder.conv_in.weight": ("BF16", [4, 3, 3, 3]),
            "decoder.conv_out.weight": ("BF16", [3, 4, 3, 3]),
        },
    )
    _write_safetensors_file(
        root / "text_encoder_2" / "model.safetensors",
        {"encoder.block.0.layer.0.SelfAttention.q.weight": ("BF16", [8, 8])},
    )
    return root


@pytest.fixture()
def flux_single_file(tmp_path: Path) -> Path:
    return _write_safetensors_file(
        tmp_path / "flux1-dev.safetensors",
        {
            "model.diffusion_model.double_blocks.0.img_attn.qkv.weight": ("BF16", [8, 8]),
            "model.diffusion_model.single_blocks.0.linear1.weight": ("BF16", [8, 8]),
            "vae.encoder.conv_in.weight": ("F16", [4, 3, 3, 3]),
            "vae.decoder.conv_out.weight": ("F16", [3, 4, 3, 3]),
            "ae.decoder.conv_in.weight": ("F16", [4, 4, 3, 3]),
            "text_encoders.t5xxl.encoder.block.0.layer.0.SelfAttention.q.weight": ("BF16", [8, 8]),
        },
    )


class TestStdlibOnlyImports:
    def test_diffusion_module_uses_stdlib_only_at_top_level(self) -> None:
        mod_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "dataforge_workbench"
            / "converter"
            / "backends"
            / "diffusion.py"
        )
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        forbidden = {"torch", "safetensors", "diffusers", "transformers", "numpy"}
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        assert top_imports.isdisjoint(forbidden)
        assert forbidden.isdisjoint(set(sys.modules))


class TestVaePreservationClassification:
    @pytest.mark.parametrize(
        ("tensor_name", "component"),
        [
            # SD 1.5 / SDXL / Pony single-file LDM/SGM VAE keys
            ("first_stage_model.encoder.conv_in.weight", None),
            ("first_stage_model.decoder.up.0.block.0.conv1.weight", None),
            ("first_stage_model.quant_conv.weight", None),
            ("first_stage_model.post_quant_conv.weight", None),
            # Flux / Diffusers prefixed VAE keys
            ("vae.encoder.conv_in.weight", None),
            ("vae.decoder.conv_out.weight", None),
            ("ae.encoder.down.0.block.0.conv1.weight", None),
            ("ae.decoder.conv_out.weight", None),
            # Diffusers vae/ component directory keys
            ("encoder.conv_in.weight", "vae"),
            ("decoder.up_blocks.0.resnets.0.conv1.weight", "vae"),
            ("quant_conv.weight", "vae"),
            ("post_quant_conv.weight", "vae"),
            # Bare encoder/decoder keys without component
            ("decoder.conv_in.weight", None),
            ("encoder.down_blocks.0.resnets.0.conv1.weight", None),
        ],
    )
    @pytest.mark.parametrize(
        "requested_target",
        ["fp8_e4m3fn", "fp8", "fp16", "bf16", "int8", "4bit", "nf4"],
    )
    def test_vae_tensors_never_quantized(
        self,
        tensor_name: str,
        component: str | None,
        requested_target: str,
    ) -> None:
        assert is_vae_tensor(tensor_name, component=component) is True
        classified = classify_diffusion_tensor_dtype(
            tensor_name, requested_target, component=component
        )
        assert classified in {"fp16", "fp32"}
        assert classified not in {"fp8_e4m3fn", "fp8", "int8", "int4", "nf4", "4bit", "8bit"}

    def test_vae_can_be_preserved_at_fp32_explicitly(self) -> None:
        dt = classify_diffusion_tensor_dtype(
            "first_stage_model.decoder.conv_out.weight",
            "fp8_e4m3fn",
            vae_dtype="fp32",
        )
        assert dt == "fp32"

    def test_disallowed_vae_dtype_raises(self) -> None:
        with pytest.raises(ConversionError, match="VAE Preservation Guard"):
            classify_diffusion_tensor_dtype(
                "vae.decoder.conv_in.weight",
                "fp8_e4m3fn",
                vae_dtype="fp8_e4m3fn",
            )

    @pytest.mark.parametrize(
        ("tensor_name", "component", "expected_role"),
        [
            ("model.diffusion_model.input_blocks.0.0.weight", None, "unet_transformer"),
            ("down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight", "unet", "unet_transformer"),
            ("transformer.transformer_blocks.0.attn.to_q.weight", None, "unet_transformer"),
            ("model.diffusion_model.double_blocks.0.img_attn.qkv.weight", None, "unet_transformer"),
            ("model.diffusion_model.single_blocks.0.linear1.weight", None, "unet_transformer"),
            ("cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight", None, "text_encoder"),
            ("conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight", None, "text_encoder"),
            ("encoder.block.0.layer.0.SelfAttention.q.weight", None, "text_encoder"),
            ("encoder.block.0.layer.0.SelfAttention.q.weight", "text_encoder_2", "text_encoder"),
        ],
    )
    def test_unet_transformer_gets_fp8_while_text_encoder_stays_float(
        self,
        tensor_name: str,
        component: str | None,
        expected_role: str,
    ) -> None:
        assert classify_diffusion_component(tensor_name, component=component) == expected_role
        dt = classify_diffusion_tensor_dtype(tensor_name, "fp8_e4m3fn", component=component)
        if expected_role == "unet_transformer":
            assert dt == "fp8_e4m3fn"
        else:
            assert dt in {"fp16", "bf16"}


class TestDiffusionDryRunPlans:
    def test_dry_run_sd15_single_file_fp8(self, sd15_single_file: Path, tmp_path: Path) -> None:
        backend = DiffusionBackend()
        req = ConvertRequest(
            source_path=sd15_single_file,
            output_path=tmp_path / "sd15_fp8.safetensors",
            target_format=TargetFormat.DIFFUSION_FP8,
            quantization="fp8_e4m3fn",
            dry_run=True,
        )
        res = backend.convert(req)
        assert res.success, res.error
        assert res.dry_run is True
        assert res.status == "dry_run"
        assert res.plan["family"] == "sd15"
        assert res.plan["layout"] == "single_file_safetensors"
        assert res.plan["vae_preservation"]["enforced"] is True
        assert res.plan["vae_preservation"]["vae_dtype"] == "fp16"
        assert res.plan["vae_preservation"]["protected_tensor_count"] == 2
        assert res.plan["precision_distribution"]["fp8_e4m3fn"] == 2
        assert res.plan["precision_distribution"]["fp16"] == 3
        assert any("VAE" in w for w in res.warnings)
        assert res.metadata["vae_preservation"]["excluded_from_quantization"] == 2

    def test_dry_run_sdxl_diffusers_repackage_plan(
        self, sdxl_diffusers_dir: Path, tmp_path: Path
    ) -> None:
        backend = DiffusionBackend()
        req = ConvertRequest(
            source_path=sdxl_diffusers_dir,
            output_path=tmp_path / "sdxl_repackaged.safetensors",
            target_format=TargetFormat.DIFFUSION_FP8,
            dry_run=True,
            options={"vae_dtype": "fp32", "repackage_single_file": True},
        )
        res = backend.convert(req)
        assert res.success, res.error
        assert res.plan["family"] == "sdxl"
        assert res.plan["layout"] == "diffusers_directory"
        assert res.plan["vae_dtype"] == "fp32"
        assert res.plan["precision_distribution"]["fp8_e4m3fn"] == 2
        assert res.plan["precision_distribution"]["fp32"] == 3
        repack = res.plan["repackage_plan"]
        assert repack["mode"] == "diffusers_to_single_file"
        assert repack["single_file_output"] is True
        assert repack["safetensors_metadata"]["modelspec.architecture"] == "stable-diffusion-xl-v1-base"
        assert repack["safetensors_metadata"]["dataforge.vae_preserved"] == "true"
        assert repack["component_key_mapping"]["vae"] == "first_stage_model."

    def test_dry_run_pony_diffusers_bf16(self, pony_diffusers_dir: Path, tmp_path: Path) -> None:
        backend = DiffusionBackend()
        req = ConvertRequest(
            source_path=pony_diffusers_dir,
            output_path=tmp_path / "pony_bf16",
            target_format=TargetFormat.HF_SAFETENSORS,
            quantization="bf16",
            dry_run=True,
        )
        res = backend.convert(req)
        assert res.success, res.error
        assert res.plan["family"] == "pony"
        assert res.plan["target_dtype"] == "bf16"
        assert res.plan["vae_dtype"] == "fp16"
        assert res.plan["precision_distribution"]["bf16"] == 1
        assert res.plan["precision_distribution"]["fp16"] == 2

    def test_dry_run_flux_diffusers_and_single_file(
        self, flux_diffusers_dir: Path, flux_single_file: Path, tmp_path: Path
    ) -> None:
        backend = DiffusionBackend()
        res_dir = backend.convert(
            ConvertRequest(
                source_path=flux_diffusers_dir,
                output_path=tmp_path / "flux_fp8_dir",
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=True,
            )
        )
        assert res_dir.success, res_dir.error
        assert res_dir.plan["family"] == "flux"
        assert res_dir.plan["tensor_counts"]["unet_transformer"] == 2
        assert res_dir.plan["tensor_counts"]["vae"] == 2
        assert res_dir.plan["tensor_counts"]["text_encoder"] == 1
        assert res_dir.plan["precision_distribution"]["fp8_e4m3fn"] == 2

        res_file = backend.convert(
            ConvertRequest(
                source_path=flux_single_file,
                output_path=tmp_path / "flux_fp16.safetensors",
                target_format=TargetFormat.HF_SAFETENSORS,
                quantization="fp16",
                dry_run=True,
            )
        )
        assert res_file.success, res_file.error
        assert res_file.plan["family"] == "flux"
        assert res_file.plan["vae_preservation"]["protected_tensor_count"] == 3

    def test_estimate_bytes_fp8_vs_fp16(self, sd15_single_file: Path) -> None:
        backend = DiffusionBackend()
        insp = ModelInspection(path=sd15_single_file, format=ModelFormat.SAFETENSORS, size_bytes=10_000)
        out_fp8, peak_fp8 = backend.estimate_bytes(
            insp,
            ConvertRequest(source_path=sd15_single_file, target_format=TargetFormat.DIFFUSION_FP8),
        )
        out_fp16, peak_fp16 = backend.estimate_bytes(
            insp,
            ConvertRequest(
                source_path=sd15_single_file,
                target_format=TargetFormat.HF_SAFETENSORS,
                quantization="fp16",
            ),
        )
        assert out_fp8 < out_fp16
        assert peak_fp8 > out_fp8
        assert peak_fp16 >= out_fp16


class TestVaeGuardBlocksAndMissingDeps:
    def test_blocks_explicit_vae_quantization_flag(self, sd15_single_file: Path) -> None:
        backend = DiffusionBackend()
        res = backend.convert(
            ConvertRequest(
                source_path=sd15_single_file,
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=True,
                options={"quantize_vae": True},
            )
        )
        assert res.success is False
        assert res.error is not None and "VAE Preservation Guard" in res.error

    @pytest.mark.parametrize("bad_vae_dtype", ["fp8_e4m3fn", "int8", "4bit", "nf4", "bf16"])
    def test_blocks_disallowed_vae_dtype_option(
        self, sd15_single_file: Path, bad_vae_dtype: str
    ) -> None:
        backend = DiffusionBackend()
        res = backend.convert(
            ConvertRequest(
                source_path=sd15_single_file,
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=True,
                options={"vae_dtype": bad_vae_dtype},
            )
        )
        assert res.success is False
        assert res.error is not None and "VAE Preservation Guard" in res.error

    def test_blocks_standalone_vae_fp8_conversion(self, tmp_path: Path) -> None:
        vae_only = _write_safetensors_file(
            tmp_path / "sdxl_vae.safetensors",
            {
                "encoder.conv_in.weight": ("F32", [4, 3, 3, 3]),
                "decoder.conv_out.weight": ("F32", [3, 4, 3, 3]),
            },
        )
        backend = DiffusionBackend()
        res = backend.convert(
            ConvertRequest(
                source_path=vae_only,
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=True,
            )
        )
        assert res.success is False
        assert res.error is not None and "standalone VAE" in res.error

    def test_missing_dependencies_reported_cleanly(
        self, sd15_single_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
        backend = DiffusionBackend()
        status = backend.check_toolchain()
        assert status.available is False
        assert set(status.missing_packages) == {"torch", "safetensors"}
        assert "pip install" in status.install_hint

        # Dry run still succeeds with toolchain metadata
        dry_res = backend.convert(
            ConvertRequest(
                source_path=sd15_single_file,
                output_path=tmp_path / "dry.safetensors",
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=True,
            )
        )
        assert dry_res.success is True
        assert dry_res.metadata["toolchain_available"] is False

        # Real execution fails cleanly without crashing
        real_res = backend.convert(
            ConvertRequest(
                source_path=sd15_single_file,
                output_path=tmp_path / "out.safetensors",
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=False,
            )
        )
        assert real_res.success is False
        assert real_res.status == "failed"
        assert real_res.error is not None and "Missing required diffusion conversion packages" in real_res.error
        assert set(real_res.metadata["missing_packages"]) == {"torch", "safetensors"}

    def test_cancellation_and_overwrite_and_missing_source(
        self, sd15_single_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = DiffusionBackend()

        # Missing source
        res_missing = backend.convert(
            ConvertRequest(source_path=tmp_path / "does_not_exist.safetensors", dry_run=True)
        )
        assert res_missing.success is False

        # Overwrite=False collision when toolchain is simulated available
        existing = tmp_path / "existing.safetensors"
        existing.write_bytes(b"occupied")
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(name=name))
        monkeypatch.setattr("importlib.metadata.version", lambda _name: "2.5.0")

        res_exists = backend.convert(
            ConvertRequest(
                source_path=sd15_single_file,
                output_path=existing,
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=False,
                overwrite=False,
            )
        )
        assert res_exists.success is False
        assert res_exists.error is not None and "overwrite=False" in res_exists.error

        # Inspect works on single-file and directory
        summary = inspect_diffusion_source(sd15_single_file)
        assert summary.family == "sd15"
        assert summary.vae_tensor_count == 2
        assert summary.unet_tensor_count == 2

        # Cancellation during execution returns cancelled=True
        ev = threading.Event()
        ev.set()
        fake_torch = SimpleNamespace(
            float16="torch.float16",
            bfloat16="torch.bfloat16",
            float32="torch.float32",
            float8_e4m3fn="torch.float8_e4m3fn",
        )
        fake_sf = SimpleNamespace(safe_open=lambda *a, **kw: None)
        fake_sf_torch = SimpleNamespace(save_file=lambda *a, **kw: None)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "safetensors", fake_sf)
        monkeypatch.setitem(sys.modules, "safetensors.torch", fake_sf_torch)

        res_cancel = backend.convert(
            ConvertRequest(
                source_path=sd15_single_file,
                output_path=tmp_path / "cancelled.safetensors",
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=False,
            ),
            cancel_event=ev,
        )
        assert res_cancel.success is False
        assert res_cancel.cancelled is True
        assert res_cancel.status == "cancelled"

    def test_runtime_repackage_preserves_vae_dtype(
        self, sdxl_diffusers_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeTensor:
            def __init__(self, dtype: str) -> None:
                self.dtype = dtype

            def to(self, *, dtype: str) -> "_FakeTensor":
                return _FakeTensor(dtype)

        saved_calls: list[tuple[dict[str, _FakeTensor], str, dict[str, str] | None]] = []

        class _FakeSafeOpen:
            def __init__(self, path: str, **_kw: object) -> None:
                self.path = Path(path)

            def __enter__(self) -> "_FakeSafeOpen":
                return self

            def __exit__(self, *_exc: object) -> None:
                return None

            def keys(self) -> list[str]:
                comp = self.path.parent.name
                if comp == "unet":
                    return ["conv_in.weight"]
                if comp == "vae":
                    return ["encoder.conv_in.weight", "decoder.conv_out.weight"]
                return ["text_model.encoder.layers.0.self_attn.q_proj.weight"]

            def get_tensor(self, _key: str) -> _FakeTensor:
                return _FakeTensor("torch.float32")

        def _fake_save_file(
            tensors: dict[str, _FakeTensor], path: str, metadata: dict[str, str] | None = None
        ) -> None:
            saved_calls.append((tensors, path, metadata))
            Path(path).write_bytes(b"FAKE_SAFETENSORS")

        fake_torch = SimpleNamespace(
            float16="torch.float16",
            bfloat16="torch.bfloat16",
            float32="torch.float32",
            float8_e4m3fn="torch.float8_e4m3fn",
        )
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(name=name))
        monkeypatch.setattr("importlib.metadata.version", lambda _name: "2.5.0")
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace(safe_open=_FakeSafeOpen))
        monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(save_file=_fake_save_file))

        backend = DiffusionBackend()
        out_file = tmp_path / "sdxl_fp8_repackaged.safetensors"
        progress_updates: list[tuple[float, str]] = []
        res = backend.convert(
            ConvertRequest(
                source_path=sdxl_diffusers_dir,
                output_path=out_file,
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=False,
                options={"vae_dtype": "fp16", "repackage_single_file": True},
            ),
            progress_cb=lambda frac, msg: progress_updates.append((frac, msg)),
        )
        assert res.success, res.error
        assert res.output_path == out_file.resolve()
        assert len(saved_calls) == 1
        saved_tensors, _path, saved_meta = saved_calls[0]
        assert saved_tensors["model.diffusion_model.conv_in.weight"].dtype == "torch.float8_e4m3fn"
        assert saved_tensors["first_stage_model.encoder.conv_in.weight"].dtype == "torch.float16"
        assert saved_tensors["first_stage_model.decoder.conv_out.weight"].dtype == "torch.float16"
        assert saved_meta is not None and saved_meta["dataforge.vae_preserved"] == "true"
        assert progress_updates
        assert all(0.0 <= frac <= 1.0 for frac, _ in progress_updates)
        assert progress_updates[-1][0] == pytest.approx(1.0)

    def test_sd15_with_xl_in_name_and_768_cross_dim_not_misclassified_as_sdxl(
        self, tmp_path: Path
    ) -> None:
        sd15_xl_name = _write_safetensors_file(
            tmp_path / "xl_style_sd15.safetensors",
            {
                "model.diffusion_model.input_blocks.0.0.weight": ("F16", [4, 4, 3, 3]),
                "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": ("F16", [8, 768]),
                "first_stage_model.decoder.conv_out.weight": ("F16", [3, 4, 3, 3]),
            },
        )
        summary = inspect_diffusion_source(sd15_xl_name)
        assert summary.family == "sd15"

        dir_root = tmp_path / "pxl_sd15_dir"
        (dir_root / "unet").mkdir(parents=True)
        (dir_root / "vae").mkdir(parents=True)
        (dir_root / "model_index.json").write_text(
            json.dumps({"_class_name": "StableDiffusionPipeline"}), encoding="utf-8"
        )
        (dir_root / "unet" / "config.json").write_text(
            json.dumps({"cross_attention_dim": 768}), encoding="utf-8"
        )
        _write_safetensors_file(
            dir_root / "unet" / "diffusion_pytorch_model.safetensors",
            {"conv_in.weight": ("F16", [4, 4, 3, 3])},
        )
        _write_safetensors_file(
            dir_root / "vae" / "diffusion_pytorch_model.safetensors",
            {"decoder.conv_out.weight": ("F16", [3, 4, 3, 3])},
        )
        dir_summary = inspect_diffusion_source(dir_root)
        assert dir_summary.family == "sd15"

    def test_empty_diffusers_dir_with_zero_shards_fails_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        empty_dir = tmp_path / "empty_diffusers"
        (empty_dir / "unet").mkdir(parents=True)
        (empty_dir / "model_index.json").write_text(
            json.dumps({"_class_name": "StableDiffusionPipeline"}), encoding="utf-8"
        )
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(name=name))
        monkeypatch.setattr("importlib.metadata.version", lambda _name: "2.5.0")

        backend = DiffusionBackend()
        dry_res = backend.convert(
            ConvertRequest(
                source_path=empty_dir,
                output_path=tmp_path / "out_dry",
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=True,
            )
        )
        assert dry_res.success is False
        assert dry_res.status == "failed"
        assert "safetensors" in (dry_res.error or "").lower()

        real_res = backend.convert(
            ConvertRequest(
                source_path=empty_dir,
                output_path=tmp_path / "out_real",
                target_format=TargetFormat.DIFFUSION_FP8,
                dry_run=False,
            )
        )
        assert real_res.success is False
        assert real_res.status == "failed"
