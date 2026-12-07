from __future__ import annotations

import json
import math
import struct
import zipfile
from pathlib import Path

import pytest

from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.weights import (
    _bf16_u16_to_float,
    _float_to_bf16_u16,
    edit_adapter_weights,
    edit_steering_vector,
    inspect_steering_vector,
    inspect_weights_artifact,
    parse_tensor_location,
)


def _build_safetensors_bytes(
    tensors: dict[str, tuple[str, list[int], list[float]]],
    metadata: dict[str, str] | None = None,
) -> bytes:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    cursor = 0
    for name, (dtype, shape, values) in tensors.items():
        if dtype == "F32":
            raw = struct.pack(f"<{len(values)}f", *values)
        elif dtype == "F16":
            raw = struct.pack(f"<{len(values)}e", *values)
        elif dtype == "BF16":
            raw = b"".join(struct.pack("<H", _float_to_bf16_u16(v)) for v in values)
        else:
            raise ValueError(f"Unsupported test dtype {dtype}")
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def test_parse_tensor_location_supports_causallm_and_seq2seq() -> None:
    assert parse_tensor_location("base_model.model.model.layers.3.mlp.down_proj.lora_B.weight") == (
        "model",
        3,
        "L3",
        "mlp.down_proj",
        "lora_B",
    )
    assert parse_tensor_location("base_model.model.model.encoder.layers.0.self_attn.q_proj.lora_A.weight") == (
        "encoder",
        0,
        "E0",
        "self_attn.q_proj",
        "lora_A",
    )
    assert parse_tensor_location("base_model.model.model.decoder.layers.11.encoder_attn.v_proj.lora_B.weight") == (
        "decoder",
        11,
        "D11",
        "encoder_attn.v_proj",
        "lora_B",
    )


def test_bf16_roundtrip_and_inspect_multi_dtype_zip(tmp_path: Path) -> None:
    assert abs(_bf16_u16_to_float(_float_to_bf16_u16(1.5)) - 1.5) < 1e-3
    assert abs(_bf16_u16_to_float(_float_to_bf16_u16(-0.75)) + 0.75) < 1e-2

    st_bytes = _build_safetensors_bytes(
        {
            "base_model.model.model.encoder.layers.0.self_attn.q_proj.lora_A.weight": (
                "F32",
                [2, 4],
                [1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 0.25, -0.25],
            ),
            "base_model.model.model.encoder.layers.0.self_attn.q_proj.lora_B.weight": (
                "F16",
                [4, 2],
                [0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0],
            ),
            "base_model.model.model.decoder.layers.1.fc1.weight": (
                "BF16",
                [2, 2],
                [2.0, 0.0, -2.0, 4.0],
            ),
        },
        metadata={"format": "pt"},
    )
    zip_path = tmp_path / "nllb_adapter.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("adapter_model.safetensors", st_bytes)
        zf.writestr("adapter_config.json", json.dumps({"r": 2, "lora_alpha": 4, "task_type": "SEQ_2_SEQ_LM"}))

    report = inspect_weights_artifact(zip_path)
    assert report["architecture_summary"] == "Seq2Seq Encoder-Decoder"
    assert report["total_tensors"] == 3
    assert report["total_params"] == 20
    assert report["adapter_config"]["r"] == 2
    assert [layer["layer_key"] for layer in report["layers"]] == ["E0", "D1"]
    e0_sub = report["layers"][0]["submodules"]["self_attn.q_proj"]
    assert e0_sub["effective_norm"] > 0
    assert e0_sub["rank"] == 2
    assert len(report["tensors"][0]["histogram"]) >= 1
    assert len(report["tensors"][0]["tile"]) == 2


def test_edit_adapter_weights_scales_lora_b_and_zeroes_submodule(tmp_path: Path) -> None:
    st_bytes = _build_safetensors_bytes(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ("F32", [2, 2], [1.0, 2.0, 3.0, 4.0]),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", [2, 2], [2.0, 0.0, 0.0, 2.0]),
            "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight": ("F32", [2, 2], [1.5, -1.5, 0.5, -0.5]),
        }
    )
    src_zip = tmp_path / "src_adapter.zip"
    with zipfile.ZipFile(src_zip, "w") as zf:
        zf.writestr("adapter_model.safetensors", st_bytes)
        zf.writestr("adapter_config.json", json.dumps({"r": 2}))

    dst_zip = tmp_path / "edited_adapter.zip"
    summary = edit_adapter_weights(
        src_zip,
        dst_zip,
        global_scale=1.0,
        layer_scales={"L0": 0.5},
        zero_modules=["mlp.down_proj"],
    )
    assert summary["modified_tensors"] == 2
    assert summary["zeroed_tensors"] == 1

    reinspected = inspect_weights_artifact(dst_zip)
    assert reinspected["architecture_summary"] == "CausalLM Decoder"
    assert "dataforge_weight_edits" in reinspected["metadata"]
    by_name = {t["name"]: t for t in reinspected["tensors"]}
    # lora_A stayed unscaled while L0 lora_B halved from norm sqrt(8) -> sqrt(2)
    assert math.isclose(by_name["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]["l2_norm"], math.sqrt(30.0), rel_tol=1e-4)
    assert math.isclose(by_name["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]["l2_norm"], math.sqrt(2.0), rel_tol=1e-4)
    assert by_name["base_model.model.model.layers.1.mlp.down_proj.lora_B.weight"]["l2_norm"] == 0.0


def test_rejects_corrupt_safetensors_and_zip_traversal(tmp_path: Path) -> None:
    bad_st = tmp_path / "corrupt.safetensors"
    bad_st.write_bytes(b"\xff\xff\xff\xff\xff\xff\xff\xff{} ")
    with pytest.raises(StudioError):
        inspect_weights_artifact(bad_st)

    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../adapter_model.safetensors", b"0000")
    with pytest.raises(StudioError):
        inspect_weights_artifact(bad_zip)


def test_inspect_and_edit_steering_vector(tmp_path: Path) -> None:
    vec_path = tmp_path / "vec_concise.json"
    vec_path.write_text(
        json.dumps(
            {
                "vector_id": "vec-test1",
                "trait": "concise",
                "base_model": "unsloth/Qwen3-0.6B-unsloth-bnb-4bit",
                "target_layers": [14],
                "layer_fraction": 0.6,
                "direction": [0.8, -0.5, 0.3, -0.1, 0.05, -0.02],
            }
        ),
        encoding="utf-8",
    )
    inspected = inspect_steering_vector(vec_path)
    assert inspected["vector_dim"] == 6
    assert inspected["top_neurons"][0]["neuron_index"] == 0
    assert len(inspected["magnitude_profile"]) == 6
    assert inspected["raw_diff_norm"] is None
    assert inspected["mean_hidden_norm"] is None

    diag_path = tmp_path / "vec_diag.json"
    diag_path.write_text(
        json.dumps(
            {
                "vector_id": "vec-diag",
                "trait": "concise",
                "base_model": "Qwen/Qwen3-0.6B",
                "target_layers": [14],
                "layer_fraction": 0.6,
                "raw_diff_norm": 6.4212345,
                "mean_hidden_norm": 38.75,
                "direction": [0.8, -0.5, 0.3, -0.1, 0.05, -0.02],
            }
        ),
        encoding="utf-8",
    )
    inspected_diag = inspect_steering_vector(diag_path)
    assert inspected_diag["raw_diff_norm"] == 6.421234
    assert inspected_diag["mean_hidden_norm"] == 38.75

    edited_diag = edit_steering_vector(diag_path, tmp_path / "vec_diag_edited.json", scale=1.5)
    assert edited_diag["raw_diff_norm"] == 6.421234
    assert edited_diag["mean_hidden_norm"] == 38.75

    edited_path = tmp_path / "vec_edited.json"
    edited = edit_steering_vector(
        vec_path,
        edited_path,
        scale=1.5,
        clamp_abs=0.4,
        zero_neuron_indices=[0],
        keep_top_k=3,
        normalize=True,
        new_trait="concise-muted0",
    )
    assert edited["trait"] == "concise-muted0"
    assert math.isclose(edited["l2_norm"], 1.0, rel_tol=1e-4)
    raw_out = json.loads(edited_path.read_text(encoding="utf-8"))
    assert raw_out["direction"][0] == 0.0

    with pytest.raises(StudioError):
        edit_steering_vector(vec_path, tmp_path / "zero.json", scale=0.0)


def test_out_of_order_zip_inspect_and_fp16_overflow_stored_zero(tmp_path: Path) -> None:
    # Build safetensors whose header lists tensor A after tensor B in byte order
    raw_b = struct.pack("<4e", 60000.0, -60000.0, 1.5, -1.5)
    raw_a = struct.pack("<4f", 1.0, 2.0, -3.0, 4.0)
    raw_bf = b"".join(struct.pack("<H", _float_to_bf16_u16(v)) for v in (2.0, -2.0))
    header = {
        "__metadata__": {"format": "pt"},
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [len(raw_b), len(raw_b) + len(raw_a)],
        },
        "base_model.model.model.layers.1.self_attn.v_proj.lora_B.weight": {
            "dtype": "F16",
            "shape": [2, 2],
            "data_offsets": [0, len(raw_b)],
        },
        "base_model.model.model.layers.2.mlp.down_proj.lora_B.weight": {
            "dtype": "BF16",
            "shape": [1, 2],
            "data_offsets": [len(raw_b) + len(raw_a), len(raw_b) + len(raw_a) + len(raw_bf)],
        },
    }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)
    st_bytes = struct.pack("<Q", len(hb)) + hb + raw_b + raw_a + raw_bf

    src_zip = tmp_path / "out_of_order.zip"
    with zipfile.ZipFile(src_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("adapter_model.safetensors", st_bytes)
        zf.writestr("adapter_config.json", json.dumps({"r": 2}))

    inspected = inspect_weights_artifact(src_zip)
    # Preserves safetensors header tensor order even when offsets are out-of-order
    assert [t["layer_key"] for t in inspected["tensors"]] == ["L0", "L1", "L2"]

    dst_zip = tmp_path / "edited_stored.zip"
    summary = edit_adapter_weights(
        src_zip,
        dst_zip,
        global_scale=2.0,
        zero_modules=["mlp.down_proj"],
    )
    assert summary["modified_tensors"] == 3
    assert summary["zeroed_tensors"] == 1

    with zipfile.ZipFile(dst_zip, "r") as zf:
        assert zf.getinfo("adapter_model.safetensors").compress_type == zipfile.ZIP_STORED

    after = inspect_weights_artifact(dst_zip)
    by_layer = {t["layer_key"]: t for t in after["tensors"]}
    assert by_layer["L1"]["max_val"] == pytest.approx(65504.0, rel=1e-3)
    assert by_layer["L1"]["min_val"] == pytest.approx(-65504.0, rel=1e-3)
    assert by_layer["L2"]["l2_norm"] == 0.0
    assert by_layer["L2"]["zero_fraction"] == 1.0


def test_weights_and_vector_reject_booleans_and_inverted_offsets(tmp_path: Path) -> None:
    bad_header = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {
            "dtype": "F32",
            "shape": [1, 2],
            "data_offsets": [8, 0],
        }
    }
    hb = json.dumps(bad_header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)
    bad_st = tmp_path / "inverted.safetensors"
    bad_st.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 16)
    with pytest.raises(StudioError):
        edit_adapter_weights(bad_st, tmp_path / "out.safetensors", global_scale=1.5)
    with pytest.raises(StudioError):
        edit_adapter_weights(bad_st, tmp_path / "out2.safetensors", global_scale=True)  # type: ignore[arg-type]

    vec_path = tmp_path / "vec_pending.json"
    vec_path.write_text(
        json.dumps({"trait": "test", "status": "pending_colab_execution", "vector": [1.0, 2.0]}),
        encoding="utf-8",
    )
    with pytest.raises(StudioError):
        edit_steering_vector(vec_path, tmp_path / "v1.json", scale=True)  # type: ignore[arg-type]
    with pytest.raises(StudioError):
        edit_steering_vector(vec_path, tmp_path / "v2.json", clamp_abs=True)  # type: ignore[arg-type]
    with pytest.raises(StudioError):
        edit_steering_vector(vec_path, tmp_path / "v3.json", zero_neuron_indices=[False])  # type: ignore[list-item]
    res = edit_steering_vector(vec_path, tmp_path / "v4.json", scale=1.5, normalize=False)
    assert res["status"] == "ready"


def test_edit_adapter_weights_accepts_leaf_zero_modules_and_index_layer_keys(tmp_path: Path) -> None:
    st_bytes = _build_safetensors_bytes(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", [2, 2], [2.0, 0.0, 0.0, 2.0]),
            "base_model.model.model.layers.1.mlp.down_proj.lora_B.weight": ("F32", [2, 2], [1.5, -1.5, 0.5, -0.5]),
        }
    )
    src_st = tmp_path / "adapter_leaf.safetensors"
    src_st.write_bytes(st_bytes)

    dst_leaf = tmp_path / "edited_leaf.safetensors"
    summary_leaf = edit_adapter_weights(
        src_st,
        dst_leaf,
        layer_scales={"0": 0.5},
        zero_modules=["down_proj"],
    )
    assert summary_leaf["modified_tensors"] == 2
    assert summary_leaf["zeroed_tensors"] == 1
    by_name = {t["name"]: t for t in inspect_weights_artifact(dst_leaf)["tensors"]}
    assert math.isclose(
        by_name["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]["l2_norm"],
        math.sqrt(2.0),
        rel_tol=1e-4,
    )
    assert by_name["base_model.model.model.layers.1.mlp.down_proj.lora_B.weight"]["l2_norm"] == 0.0

    # Empty zero_modules must never match _submodule_matches(..., frozenset())
    dst_empty = tmp_path / "edited_empty_zero.safetensors"
    summary_empty = edit_adapter_weights(
        src_st,
        dst_empty,
        layer_scales={"l0": 0.5},
        zero_modules=[],
    )
    assert summary_empty["modified_tensors"] == 1
    assert summary_empty["zeroed_tensors"] == 0


@pytest.mark.parametrize("archive", [False, True])
def test_weight_edit_run_kind_separates_standalone_weights_from_adapters(tmp_path, archive):
    from dataforge_workbench.studio.service import StudioService

    weights = _build_safetensors_bytes({
        "model.layers.0.mlp.down_proj.weight": ("F32", [2, 2], [1.0, 2.0, 3.0, 4.0]),
    })
    source = tmp_path / ("adapter.zip" if archive else "model.safetensors")
    if archive:
        with zipfile.ZipFile(source, "w") as stream:
            stream.writestr("adapter_model.safetensors", weights)
            stream.writestr("adapter_config.json", json.dumps({"r": 2}))
    else:
        source.write_bytes(weights)
    service = StudioService(tmp_path / "workspace")
    edited = service.weights_edit(artifact_path=str(source), output_name="edited")
    run = edited["run"]
    assert run["kind"] == ("finetune" if archive else "weight_surgery")
    assert service.weights_inspect(run_id=run["run_id"])["run_id"] == run["run_id"]
    second = service.weights_edit(run_id=run["run_id"], output_name="edited-again")
    assert second["run"]["kind"] == run["kind"]
    if not archive:
        assert [item for item in service.runs_list()["runs"] if item["kind"] == "finetune"] == []
        with pytest.raises(StudioError, match="not a finetune run"):
            service.adapter_compare(run_id=run["run_id"], prompt="Hello")
