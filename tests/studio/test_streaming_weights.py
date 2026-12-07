"""Tests for O(1) tensor-RAM streaming shard-by-shard checkpoint weight surgery."""

from __future__ import annotations

import ast
import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest

from dataforge_workbench.studio import weights as weights_mod
from dataforge_workbench.studio.models import StudioError
from dataforge_workbench.studio.weights import (
    _bf16_u16_to_float,
    _float_to_bf16_u16,
    _parse_safetensors_header,
    inspect_checkpoint_directory,
    stream_bake_checkpoint_weights,
)


def _pack_safetensors(tensors: dict[str, tuple[str, list[int], list[float]]]) -> bytes:
    header: dict[str, object] = {}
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
            raise ValueError(f"Unsupported dtype {dtype}")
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


def _decode_tensor_values(shard_path: Path, tensor_name: str) -> list[float]:
    shard_size = shard_path.stat().st_size
    with shard_path.open("rb") as handle:
        header, data_start = _parse_safetensors_header(handle, total_bytes=shard_size)
        meta = header[tensor_name]
        dtype = meta["dtype"]
        off0, off1 = meta["data_offsets"]
        handle.seek(data_start + off0)
        raw = handle.read(off1 - off0)
    if dtype == "F32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    if dtype == "BF16":
        return [_bf16_u16_to_float(u) for (u,) in struct.iter_unpack("<H", raw)]
    raise ValueError(dtype)


def _create_sharded_checkpoint(root: Path, *, include_existing_bias: bool = False) -> Path:
    ckpt = root / "qwen3_sharded"
    ckpt.mkdir(parents=True, exist_ok=True)
    # hidden_dim = 4, cols = 2
    s1_tensors: dict[str, tuple[str, list[int], list[float]]] = {
        "model.layers.0.self_attn.q_proj.weight": ("F32", [4, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        "model.layers.0.self_attn.o_proj.weight": ("BF16", [4, 2], [2.0, -1.0, 1.0, 0.5, 0.0, 2.0, 0.5, -1.0]),
        "model.layers.0.mlp.down_proj.weight": ("F16", [4, 2], [4.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    }
    if include_existing_bias:
        s1_tensors["model.layers.0.self_attn.o_proj.bias"] = ("F32", [4], [0.25, 0.0, 0.0, 0.0])

    s2_tensors: dict[str, tuple[str, list[int], list[float]]] = {
        "model.layers.1.self_attn.o_proj.weight": ("F32", [4, 2], [3.0, 6.0, 1.0, -1.0, 2.0, 0.0, 0.0, 4.0]),
        "model.layers.1.mlp.down_proj.weight": ("BF16", [4, 2], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    }
    s3_tensors: dict[str, tuple[str, list[int], list[float]]] = {
        "lm_head.weight": ("F16", [4, 2], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
    }

    shards = {
        "model-00001-of-00003.safetensors": s1_tensors,
        "model-00002-of-00003.safetensors": s2_tensors,
        "model-00003-of-00003.safetensors": s3_tensors,
    }
    weight_map: dict[str, str] = {}
    total_size = 0
    for name, tensors in shards.items():
        data = _pack_safetensors(tensors)
        (ckpt / name).write_bytes(data)
        total_size += len(data)
        for tname in tensors:
            weight_map[tname] = name

    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    (ckpt / "config.json").write_text(
        json.dumps({"_name_or_path": "Qwen/Synthetic-32B", "model_type": "qwen2", "hidden_size": 4}),
        encoding="utf-8",
    )
    return ckpt


def test_inspect_checkpoint_directory_and_orthogonalize_preserves_untouched_shard(tmp_path: Path) -> None:
    ckpt = _create_sharded_checkpoint(tmp_path)
    summary = inspect_checkpoint_directory(ckpt)
    assert summary["is_sharded"] is True
    assert summary["shard_count"] == 3
    assert summary["layer_count"] == 2
    assert summary["layer_indices"] == [0, 1]
    assert summary["total_tensors"] == 6
    assert summary["estimated_peak_ram_bytes"] >= 4096

    out_dir = tmp_path / "baked_ortho"
    events: list[dict[str, object]] = []
    # Direction along dim 0 => row 0 is parallel to refusal/trait axis
    res = stream_bake_checkpoint_weights(
        source_path=ckpt,
        output_dir=out_dir,
        mode="orthogonalize",
        direction=[1.0, 0.0, 0.0, 0.0],
        alpha=1.0,
        layer_indices=[0, 1],
        on_progress=events.append,
    )
    assert res["shard_count"] == 3
    assert res["modified_shards"] == 2
    assert res["copied_untouched_shards"] == 1
    assert res["modified_tensors"] == 4
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "dataforge_weight_surgery_manifest.json").is_file()
    assert any(ev.get("action") == "copied_untouched" for ev in events)

    # Untouched shard 3 must be byte-for-byte identical
    src_s3 = hashlib.sha256((ckpt / "model-00003-of-00003.safetensors").read_bytes()).hexdigest()
    dst_s3 = hashlib.sha256((out_dir / "model-00003-of-00003.safetensors").read_bytes()).hexdigest()
    assert dst_s3 == src_s3

    # q_proj in layer 0 must remain untouched
    q_proj = _decode_tensor_values(out_dir / "model-00001-of-00003.safetensors", "model.layers.0.self_attn.q_proj.weight")
    assert pytest.approx(q_proj[0], abs=1e-5) == 1.0

    # BF16 o_proj row 0 projected onto [1,0,0,0] must be ~0 (tolerance 2e-2)
    o0 = _decode_tensor_values(out_dir / "model-00001-of-00003.safetensors", "model.layers.0.self_attn.o_proj.weight")
    assert abs(o0[0]) <= 2e-2
    assert abs(o0[1]) <= 2e-2

    # F16 down_proj row 0 must be ~0 (tolerance 5e-3)
    d0 = _decode_tensor_values(out_dir / "model-00001-of-00003.safetensors", "model.layers.0.mlp.down_proj.weight")
    assert abs(d0[0]) <= 5e-3
    assert abs(d0[1]) <= 5e-3

    # F32 layer 1 o_proj row 0 must be ~0 (tolerance 1e-5)
    o1 = _decode_tensor_values(out_dir / "model-00002-of-00003.safetensors", "model.layers.1.self_attn.o_proj.weight")
    assert abs(o1[0]) <= 1e-5
    assert abs(o1[1]) <= 1e-5


def test_stream_bake_bias_shift_synthesizes_missing_biases_and_layer_scale(tmp_path: Path) -> None:
    ckpt = _create_sharded_checkpoint(tmp_path, include_existing_bias=True)
    out_bias = tmp_path / "baked_bias"
    res_bias = stream_bake_checkpoint_weights(
        source_path=ckpt,
        output_dir=out_bias,
        mode="bias_shift",
        direction=[2.0, 0.0, 0.0, 0.0],
        alpha=0.5,
        layer_indices=[0],
    )
    # 1 existing bias updated (o_proj.bias) + 1 synthesized missing bias (down_proj.bias)
    assert res_bias["synthesized_biases"] == 1
    assert res_bias["bias_reload_supported"] is False
    assert len(res_bias["warnings"]) == 1
    assert "unexpected_keys" in res_bias["warnings"][0]
    assert "orthogonalize" in res_bias["warnings"][0]
    assert res_bias["modified_tensors"] == 2
    assert res_bias["copied_untouched_shards"] == 2

    out_existing_only = tmp_path / "baked_existing_bias"
    res_existing = stream_bake_checkpoint_weights(
        source_path=ckpt,
        output_dir=out_existing_only,
        mode="bias_shift",
        direction=[2.0, 0.0, 0.0, 0.0],
        alpha=0.5,
        layer_indices=[0],
        target_submodules=("o_proj",),
    )
    assert res_existing["synthesized_biases"] == 0
    assert res_existing["bias_reload_supported"] is True
    assert res_existing["warnings"] == []

    existing_bias = _decode_tensor_values(
        out_bias / "model-00001-of-00003.safetensors",
        "model.layers.0.self_attn.o_proj.bias",
    )
    assert pytest.approx(existing_bias[0], abs=1e-5) == 1.25

    synth_bias = _decode_tensor_values(
        out_bias / "model-00001-of-00003.safetensors",
        "model.layers.0.mlp.down_proj.bias",
    )
    assert pytest.approx(synth_bias[0], abs=5e-3) == 1.0
    new_index = json.loads((out_bias / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert new_index["weight_map"]["model.layers.0.mlp.down_proj.bias"] == "model-00001-of-00003.safetensors"

    out_scale = tmp_path / "baked_scale"
    res_scale = stream_bake_checkpoint_weights(
        source_path=ckpt,
        output_dir=out_scale,
        mode="layer_scale",
        layer_scale=0.5,
        layer_indices=[1],
    )
    assert res_scale["modified_shards"] == 1
    assert res_scale["copied_untouched_shards"] == 2
    scaled_o1 = _decode_tensor_values(
        out_scale / "model-00002-of-00003.safetensors",
        "model.layers.1.self_attn.o_proj.weight",
    )
    assert pytest.approx(scaled_o1[0], abs=1e-5) == 1.5


def test_stream_bake_rejects_in_place_overwrite(tmp_path: Path) -> None:
    ckpt = _create_sharded_checkpoint(tmp_path)
    with pytest.raises(StudioError, match="in-place or nested"):
        stream_bake_checkpoint_weights(
            source_path=ckpt,
            output_dir=ckpt,
            mode="layer_scale",
            layer_scale=0.5,
        )


def test_stream_bake_stdlib_row_streaming_and_worker_delegation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ast.parse(weights_mod._LOCAL_NUMPY_STREAM_WORKER)
    assert "dataforge" not in weights_mod._LOCAL_NUMPY_STREAM_WORKER
    assert "dataforge_workbench" not in weights_mod._LOCAL_NUMPY_STREAM_WORKER

    ckpt = _create_sharded_checkpoint(tmp_path)
    monkeypatch.setattr(weights_mod, "_try_import_numpy", lambda: None)

    out_stdlib = tmp_path / "baked_stdlib"
    res_stdlib = stream_bake_checkpoint_weights(
        source_path=ckpt,
        output_dir=out_stdlib,
        mode="orthogonalize",
        direction=[1.0, 0.0, 0.0, 0.0],
        alpha=1.0,
        layer_indices=[0, 1],
    )
    assert res_stdlib["used_numpy_fastpath"] is False
    assert res_stdlib["executed_with_local_python"] is False
    assert abs(_decode_tensor_values(out_stdlib / "model-00001-of-00003.safetensors", "model.layers.0.self_attn.o_proj.weight")[0]) <= 2e-2
    assert abs(_decode_tensor_values(out_stdlib / "model-00001-of-00003.safetensors", "model.layers.0.mlp.down_proj.weight")[0]) <= 5e-3
    assert abs(_decode_tensor_values(out_stdlib / "model-00002-of-00003.safetensors", "model.layers.1.self_attn.o_proj.weight")[0]) <= 1e-5

    out_scale = tmp_path / "scaled_stdlib"
    stream_bake_checkpoint_weights(
        source_path=ckpt,
        output_dir=out_scale,
        mode="layer_scale",
        layer_scale=0.5,
        layer_indices=[1],
    )
    assert pytest.approx(
        _decode_tensor_values(out_scale / "model-00002-of-00003.safetensors", "model.layers.1.self_attn.o_proj.weight")[0],
        abs=1e-5,
    ) == 1.5

    # Mock external interpreter returning exit 86 (numpy unavailable) -> falls back to pure-stdlib seamlessly.
    missing_np_py = tmp_path / "mock_no_numpy.py"
    missing_np_py.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(86)\n", encoding="utf-8")
    missing_np_py.chmod(0o755)
    out_fb = tmp_path / "baked_fallback_86"
    res_fb = stream_bake_checkpoint_weights(
        source_path=ckpt,
        output_dir=out_fb,
        mode="orthogonalize",
        direction=[1.0, 0.0, 0.0, 0.0],
        alpha=1.0,
        layer_indices=[0],
        numpy_python=str(missing_np_py),
    )
    assert res_fb["used_numpy_fastpath"] is False
    assert res_fb["executed_with_local_python"] is False
    assert abs(_decode_tensor_values(out_fb / "model-00001-of-00003.safetensors", "model.layers.0.self_attn.o_proj.weight")[0]) <= 2e-2

    if sys.platform != "win32":
        # Mock external interpreter succeeding as a NumPy worker (POSIX shebang executable)
        ok_worker_py = tmp_path / "mock_ok_numpy.py"
        ok_worker_py.write_text(
            f"#!{sys.executable}\n"
            "import json, shutil, sys\n"
            "from pathlib import Path\n"
            "plan = json.loads(Path(sys.argv[-1]).read_text(encoding='utf-8'))\n"
            "shards = []\n"
            "for t in plan['tasks']:\n"
            "    shutil.copyfile(t['src_shard'], t['dst_shard'])\n"
            "    shards.append({'shard': t['shard_name'], 'shard_index': t['shard_index'], 'bytes_written': Path(t['dst_shard']).stat().st_size, 'peak_tensor_bytes': 64, 'modified_tensors': len(t['ops']), 'synthesized_biases': 0, 'modified_layers': sorted(set(t['op_layers'].values()))})\n"
            "print(json.dumps({'shards': shards}))\n",
            encoding="utf-8",
        )
        ok_worker_py.chmod(0o755)
        out_worker = tmp_path / "baked_worker_ok"
        res_worker = stream_bake_checkpoint_weights(
            source_path=ckpt,
            output_dir=out_worker,
            mode="orthogonalize",
            direction=[1.0, 0.0, 0.0, 0.0],
            alpha=1.0,
            layer_indices=[0],
            numpy_python=str(ok_worker_py),
        )
        assert res_worker["used_numpy_fastpath"] is True
        assert res_worker["executed_with_local_python"] is True
        assert res_worker["modified_layers"] == [0]
