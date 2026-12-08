import hashlib
import json
import math
import stat
import struct
import zipfile
from pathlib import Path

import pytest

from dataforge_workbench.impact.xray import diff_model_xray, inspect_model_xray

_CODES = {"F32": "f", "F16": "e", "BF16": "H", "I8": "b", "U8": "B", "I16": "h", "I32": "i", "I64": "q"}


def _artifact(header, payload=b""):
    encoded = header if isinstance(header, bytes) else json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + payload


def _weights(**tensors):
    entries = {}
    payload = bytearray()
    for name, (dtype, shape, values) in tensors.items():
        if dtype == "BF16":
            values = [struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in values]
        raw = struct.pack("<" + _CODES[dtype] * len(values), *values)
        entries[name] = _entry([len(payload), len(payload) + len(raw)], dtype=dtype, shape=shape)
        payload.extend(raw)
    return _artifact(entries, payload)


def _entry(offsets, *, dtype="F32", shape=(1,)):
    return {"dtype": dtype, "shape": list(shape), "data_offsets": offsets}


def _write(path: Path, **tensors):
    path.write_bytes(_weights(**tensors))
    return path


def _json(path: Path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.mark.parametrize(("dtype", "values"), [
    ("F32", [0, -7.5, 2.25, 48]),
    ("F16", [0, -7.5, 2.25, 48]),
    ("BF16", [0, -7.5, 2.25, 48]),
    ("I8", [0, -128, 127, 14]),
    ("U8", [0, 255, 127, 14]),
    ("I16", [0, -32768, 32767, 14]),
    ("I32", [0, -(2**31), 2**31 - 1, 14]),
    ("I64", [0, -(2**63), 2**63 - 1, 14]),
])
def test_decoding_and_statistics(tmp_path, dtype, values):
    artifact = _write(tmp_path / "model.safetensors", w=(dtype, (2, 2), values))
    result = inspect_model_xray(artifact)
    row, = result["tensors"]
    centered = [value - values[0] for value in values]
    mean = sum(centered) / len(values)
    squared = sum(v * v for v in values)
    assert result["schema_version"] == "dataforge.impact.xray.v1"
    assert result["dtype_histogram"] == {dtype: 1}
    assert result["total_parameters"] == row["numel"] == 4
    assert result["total_bytes"] == struct.calcsize("<" + 4 * _CODES[dtype])
    assert row["shape"] == [2, 2]
    assert row["l2_norm"] == pytest.approx(math.sqrt(squared))
    assert row["rms"] == pytest.approx(math.sqrt(squared / 4))
    assert row["std"] == pytest.approx(math.sqrt(sum((v - mean) ** 2 for v in centered) / 4))
    assert row["mean"] == pytest.approx(mean + values[0])
    assert row["min"] == min(values)
    assert row["max"] == max(values)
    assert row["zero_fraction"] == 0.25


def test_chunk_boundaries_produce_identical_reports_and_pairwise_metrics(tmp_path):
    old = [0.5 * (i % 11) for i in range(113)]
    new = [v + 1.5 if i % 7 == 0 else -v for i, v in enumerate(old)]
    a = _write(tmp_path / "a.safetensors", w=("F32", (113,), old), i=("I64", (113,), list(range(113))))
    b = _write(tmp_path / "b.safetensors", w=("BF16", (113,), new), i=("I64", (113,), list(range(113))))
    assert inspect_model_xray(a, chunk_bytes=64) == inspect_model_xray(a)
    assert inspect_model_xray(b, chunk_bytes=65) == inspect_model_xray(b)
    diff = diff_model_xray(a, b, chunk_bytes=64)
    assert diff == diff_model_xray(a, b, chunk_bytes=65) == diff_model_xray(a, b)
    assert diff["dtype_changed_tensors"] == ["w"]
    assert diff["changed_tensor_count"] == 1
    row, = diff["top_changed_tensors"]
    norm_a = math.sqrt(sum(v * v for v in old))
    norm_b = math.sqrt(sum(v * v for v in new))
    delta = [x - y for x, y in zip(new, old, strict=True)]
    assert row["name"] == "w"
    assert row["delta_l2_norm"] == pytest.approx(math.sqrt(sum(v * v for v in delta)))
    assert row["relative_delta"] == pytest.approx(row["delta_l2_norm"] / norm_a)
    assert row["cosine_similarity"] == pytest.approx(sum(x * y for x, y in zip(new, old)) / (norm_a * norm_b))
    assert row["max_abs_delta"] == max(abs(v) for v in delta)
    assert diff["max_relative_delta"] == row["relative_delta"]
    assert diff["mean_relative_delta"] == row["relative_delta"] / 2


def test_large_neighboring_integers_preserve_small_deltas(tmp_path):
    old = 2**62
    a = _write(tmp_path / "a.safetensors", w=("I64", (2,), [old, old + 2]))
    b = _write(tmp_path / "b.safetensors", w=("F32", (2,), [old, old]))
    assert inspect_model_xray(a)["tensors"][0]["std"] == 1
    row, = diff_model_xray(a, b)["tensor_diffs"]
    assert row["delta_l2_norm"] == row["max_abs_delta"] == 2


def test_nonfinite_zero_scalar_and_empty_tensors(tmp_path):
    a = _write(
        tmp_path / "a.safetensors",
        nan=("F32", (2,), [math.nan, 0]),
        infinite=("BF16", (3,), [math.inf, -math.inf, 2]),
        zeros=("I16", (3,), [0, 0, 0]),
        scalar=("F16", (), [3.5]),
        empty=("F32", (0, 4), []),
        only_nan=("F16", (1,), [math.nan]),
    )
    result = inspect_model_xray(a)
    assert (result["nan_tensor_count"], result["inf_tensor_count"], result["zero_tensor_count"]) == (2, 1, 1)
    rows = {row["name"]: row for row in result["tensors"]}
    assert rows["nan"]["nan_count"] == 1
    assert rows["nan"]["zero_fraction"] == 0.5
    assert rows["infinite"]["inf_count"] == 2
    assert rows["infinite"]["mean"] == 2
    assert rows["scalar"]["shape"] == []
    assert rows["scalar"]["numel"] == 1
    assert rows["only_nan"]["std"] is None
    assert rows["empty"]["mean"] is None
    assert diff_model_xray(a, a)["changed_tensor_count"] == 0

    b = _write(tmp_path / "b.safetensors", infinite=("BF16", (3,), [-math.inf, -math.inf, 2]))
    diff = diff_model_xray(a, b)
    row, = diff["top_changed_tensors"]
    assert row["changed"] is True
    assert row["relative_delta"] is None
    json.dumps(result, allow_nan=False)
    json.dumps(diff, allow_nan=False)


def test_tensor_changes_and_output_bounds(tmp_path):
    old = {f"w{i:03d}": ("U8", (1,), [0]) for i in range(124)}
    old.update(shape=("F32", (1,), [1]), dtype=("F32", (), [2]), removed=("F32", (), [2]))
    new = {f"w{i:03d}": ("U8", (1,), [i]) for i in range(124)}
    new.update(shape=("I32", (2,), [1, 2]), dtype=("F16", (), [2]), added=("F32", (), [2]))
    a = _write(tmp_path / "a.safetensors", **old)
    b = _write(tmp_path / "b.safetensors", **new)
    result = inspect_model_xray(a)
    assert result["tensor_count"] == 127
    assert result["zero_tensor_count"] == 124
    assert len(result["tensors"]) == 100
    diff = diff_model_xray(a, b)
    assert diff["added_tensors"] == ["added"]
    assert diff["removed_tensors"] == ["removed"]
    assert diff["shape_changed_tensors"] == ["shape"]
    assert diff["dtype_changed_tensors"] == ["dtype", "shape"]
    assert diff["changed_tensor_count"] == 125
    assert [row["name"] for row in diff["top_changed_tensors"]] == [f"w{i:03d}" for i in range(123, 103, -1)]


def test_sharded_checkpoint_with_nested_shard_and_digest(tmp_path):
    names = ["model-00001-of-00002.safetensors", "sub/model-00002-of-00002.safetensors"]
    for root_name in ("first", "second"):
        root = tmp_path / root_name
        (root / "sub").mkdir(parents=True)
        _write(root / names[1], b=("I32", (3,), [1, 2, 3]))
        _write(root / names[0], a=("BF16", (2,), [2, 4]))
        _json(root / "model.safetensors.index.json", {"weight_map": {"b": names[1], "a": names[0]}})
        _json(root / "config.json", {"hidden_size": 2})

    a, b = tmp_path / "first", tmp_path / "second"
    result = inspect_model_xray(a)
    assert result == inspect_model_xray(b, chunk_bytes=64)
    assert result["tensor_count"] == 2
    assert result["total_parameters"] == 5
    assert result["config_summary"] == {"hidden_size": 2}
    assert diff_model_xray(a, b)["changed_tensor_count"] == 0
    _json(b / "config.json", {"hidden_size": 3})
    assert result["source_digest"] != inspect_model_xray(b)["source_digest"]


def _zip_adapter(path, *, b_shape=(2, 1), adapter_name=""):
    suffix = f".{adapter_name}.weight" if adapter_name else ".weight"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("bundle/adapter_model.safetensors", _weights(**{
            f"base_model.model.model.layers.2.q_proj.lora_A{suffix}": ("F32", (1, 2), [3, 4]),
            f"base_model.model.model.layers.2.q_proj.lora_B{suffix}": ("F32", b_shape, [1] * math.prod(b_shape)),
        }))
        archive.writestr("bundle/adapter_config.json", json.dumps({"peft_type": "LORA", "r": 1, "lora_alpha": 4}))
        archive.writestr("bundle/README.md", b"adapter")
    return path


@pytest.mark.parametrize("adapter_name", ["", "default"])
def test_zip_lora_bound_and_compatibility(tmp_path, adapter_name):
    base = _write(tmp_path / "base.safetensors", **{"model.layers.2.q_proj.weight": ("F32", (2, 2), [0] * 4)})
    good = _zip_adapter(tmp_path / "good.zip", adapter_name=adapter_name)
    bad = _zip_adapter(tmp_path / "bad.zip", b_shape=(3, 1), adapter_name=adapter_name)
    result = inspect_model_xray(good, chunk_bytes=64)
    assert result == inspect_model_xray(good)
    assert result["source_digest"] == hashlib.sha256(good.read_bytes()).hexdigest()
    summary = result["lora_summary"]
    assert summary["peft_type"] == "LORA"
    assert summary["r"] == 1
    assert summary["lora_alpha"] == 4
    assert summary["scaling"] == 4
    pair, = summary["paired_modules"]
    assert pair["rank"] == 1
    assert (pair["in_features"], pair["out_features"]) == (2, 2)
    assert pair["norm_a"] == 5
    assert pair["norm_b"] == pytest.approx(math.sqrt(2))
    assert pair["effective_delta_bound"] == pytest.approx(20 * math.sqrt(2))
    assert summary["layer_group_totals"] == {"L2": pair["effective_delta_bound"]}
    assert pair.get("adapter_name", "") == adapter_name
    assert diff_model_xray(base, good)["adapter_compatibility"]["compatible"] is True
    delta = diff_model_xray(good, bad, chunk_bytes=64)
    assert delta == diff_model_xray(good, bad)
    compatibility = diff_model_xray(base, bad)["adapter_compatibility"]
    assert compatibility["compatible"] is False
    mismatch, = compatibility["dimension_mismatches"]
    assert mismatch["base_shape"] == [2, 2]
    assert mismatch["lora_b_shape"] == [3, 1]


def test_missing_unpaired_and_invalid_rank_lora(tmp_path):
    base = _write(tmp_path / "base.safetensors", **{"good.weight": ("F32", (1, 1), [0])})
    candidate = _write(tmp_path / "adapter.safetensors", **{
        "missing.lora_A": ("F32", (1, 1), [1]),
        "missing.lora_B": ("F32", (1, 1), [1]),
        "unpaired.lora_A": ("F32", (1, 1), [1]),
        "good.lora_A": ("F32", (2, 1), [1, 1]),
        "good.lora_B": ("F32", (1, 1), [1]),
    })
    assert inspect_model_xray(candidate)["lora_summary"]["peft_type"] == "LORA"
    compatibility = diff_model_xray(base, candidate)["adapter_compatibility"]
    assert compatibility["compatible"] is False
    assert compatibility["missing_modules"] == [{"module_name": "missing"}]
    assert compatibility["unpaired_modules"] == [{"module_name": "unpaired"}]
    assert compatibility["dimension_mismatches"][0]["module_name"] == "good"


def test_config_and_tokenizer_changes(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for root in (old, new):
        root.mkdir()
        _write(root / "model.safetensors", w=("I8", (1,), [1]))
    _json(old / "config.json", {"hidden_size": 256, "retired": False})
    _json(new / "config.json", {"hidden_size": 512, "new_field": "enabled"})
    _json(old / "tokenizer_config.json", {"chat_template": "before", "vocab_size": 2, "bos_token": "<s>"})
    _json(new / "tokenizer_config.json", {"chat_template": "after", "bos_token": "<s>"})
    _json(new / "tokenizer.json", {
        "model": {"vocab": {"one": 0, "two": 1, "three": 2}},
        "added_tokens": [{"id": 3, "content": "<new>", "special": True}],
    })
    _json(old / "special_tokens_map.json", {"additional_special_tokens": [{"content": "<old>"}]})
    _json(new / "special_tokens_map.json", {"eos_token": "</s>"})

    info = inspect_model_xray(new)["tokenizer_summary"]
    assert info["vocab_size"] == 3
    assert info["special_tokens"] == ["</s>", "<new>", "<s>"]
    assert info["chat_template_sha256"] == hashlib.sha256(b"after").hexdigest()
    report = diff_model_xray(old, new)
    assert report["config_diff"] == {
        "added": {"new_field": "enabled"}, "removed": {"retired": False},
        "changed": {"hidden_size": {"baseline": 256, "candidate": 512}},
    }
    assert report["tokenizer_diff"] == {
        "vocab_size_delta": 1, "chat_template_changed": True,
        "added_special_tokens": ["</s>", "<new>"], "removed_special_tokens": ["<old>"],
    }


@pytest.mark.parametrize("raw", [b'{"key":1,"key":2}', b'{"key":1e999}'])
def test_invalid_sidecar_is_rejected(tmp_path, raw):
    weights = _write(tmp_path / "model.safetensors", w=("F32", (), [1]))
    (tmp_path / "config.json").write_bytes(raw)
    with pytest.raises(ValueError, match="Invalid config.json"):
        inspect_model_xray(weights)


@pytest.mark.parametrize("raw", [
    b"\x00" * 7,
    struct.pack("<Q", 1) + b"{",
    struct.pack("<Q", 100 * 1024 * 1024 + 1),
    struct.pack("<Q", 9) + b"{}",
    _artifact(b'{"\xff": 1}'),
    _artifact(b'{broken}'),
    _artifact(b'[]'),
    _artifact(b'{"__metadata__":{"tag":NaN}}'),
    _artifact(b'{"__metadata__":{"tag":Infinity}}'),
    _artifact(b'{"__metadata__":{"tag":"x","tag":"y"}}'),
    _artifact(b'{"__metadata__": []}'),
    _artifact(b'{"__metadata__":{"tag":5}}'),
    _artifact(b'{"__metadata__":{"tag":"\\ud800"}}'),
    _artifact({"w": _entry([-4, 0])}, b"\x00" * 4),
    _artifact({"w": _entry([4, 8])}, b"\x00" * 4),
    _artifact({"w": _entry([0, 4]), "other": _entry([0, 4])}, b"\x00" * 8),
    _artifact({"w": _entry([0, 3])}, b"\x00" * 3),
    _artifact({"w": _entry([0, 4], shape=(True,))}, b"\x00" * 4),
    _artifact({"w": _entry([4, 8])}, b"\x00" * 8),
    _artifact({"w": _entry([0, 4])}, b"\x00" * 8),
])
def test_corrupt_safetensors_fail_closed(tmp_path, raw):
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(raw)
    good = _write(tmp_path / "good.safetensors", w=("F32", (1,), [0]))
    with pytest.raises(ValueError):
        inspect_model_xray(bad)
    with pytest.raises(ValueError):
        diff_model_xray(good, bad)


@pytest.mark.parametrize("member", ["../escape.txt", "dir/../../escape.txt", r"dir\..\escape", "/escape", "C:/escape"])
def test_zip_slip_in_any_member_is_rejected(tmp_path, member):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("adapter_model.safetensors", _weights(w=("F32", (), [1])))
        bundle.writestr(member, b"unsafe")
    with pytest.raises(ValueError, match="Unsafe external relative path"):
        inspect_model_xray(archive)


def test_zip_symlink_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("adapter_model.safetensors", _weights(w=("F32", (), [1])))
        link = zipfile.ZipInfo("not_weights")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(link, "model.safetensors")
    with pytest.raises(ValueError, match="Special archive members"):
        inspect_model_xray(archive)


def test_zip_expanded_size_limit_is_enforced(tmp_path, monkeypatch):
    archive = _zip_adapter(tmp_path / "adapter.zip")
    monkeypatch.setattr("dataforge_workbench.security.supply_chain.MAX_ARCHIVE_EXPANDED_BYTES", 128)
    with pytest.raises(ValueError, match="expanded size exceeds limit"):
        inspect_model_xray(archive)


def test_zip_corrupt_expanded_data_is_rejected(tmp_path):
    archive = _zip_adapter(tmp_path / "adapter.zip")
    damaged = bytearray(archive.read_bytes())
    central = damaged.index(b"PK\x01\x02")
    size = struct.unpack_from("<I", damaged, central + 24)[0]
    struct.pack_into("<I", damaged, central + 24, size - 1)
    archive.write_bytes(damaged)
    with pytest.raises(ValueError, match="declared expanded size"):
        inspect_model_xray(archive, chunk_bytes=64)


@pytest.mark.parametrize("shard", ["../outside.safetensors", "/outside.safetensors", r"x\..\outside.safetensors"])
def test_shard_traversal_is_rejected(tmp_path, shard):
    _json(tmp_path / "model.safetensors.index.json", {"weight_map": {"w": shard}})
    with pytest.raises(ValueError, match="Unsafe external relative path"):
        inspect_model_xray(tmp_path)


@pytest.mark.parametrize("directory_link", [False, True])
def test_shard_paths_cannot_follow_symlinks_even_inside_root(tmp_path, directory_link):
    (tmp_path / "nested").mkdir()
    _write(tmp_path / "nested" / "actual.safetensors", w=("F32", (), [1]))
    if directory_link:
        (tmp_path / "alias").symlink_to("nested", target_is_directory=True)
        alias = "alias/actual.safetensors"
    else:
        alias = "alias.safetensors"
        (tmp_path / alias).symlink_to("nested/actual.safetensors")
    _json(tmp_path / "model.safetensors.index.json", {"weight_map": {"w": alias}})
    with pytest.raises(ValueError):
        inspect_model_xray(tmp_path)


def test_index_must_match_shards(tmp_path):
    _write(tmp_path / "model-1.safetensors", actual=("I8", (), [1]))
    _json(tmp_path / "model.safetensors.index.json", {"weight_map": {"wrong": "model-1.safetensors"}})
    with pytest.raises(ValueError, match="does not match shard headers"):
        inspect_model_xray(tmp_path)


def test_model_xray_is_read_only_and_file_digest_is_exact(tmp_path):
    a = _write(tmp_path / "a.safetensors", w=("F32", (64,), [1] * 64))
    b = _write(tmp_path / "b.safetensors", w=("F32", (64,), [2] * 64))
    config = tmp_path / "config.json"
    _json(config, {"architectures": ["TestModel"]})
    paths = [a, b, config]
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}
    report = inspect_model_xray(a, chunk_bytes=64)
    diff = diff_model_xray(a, b, chunk_bytes=64)
    assert report["source_digest"] == diff["baseline_digest"] == hashlib.sha256(before[a][0]).hexdigest()
    assert diff["candidate_digest"] == hashlib.sha256(before[b][0]).hexdigest()
    assert set(tmp_path.iterdir()) == set(paths)
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths} == before


def test_change_during_inspection_cannot_pair_stale_digest_with_new_weights(tmp_path, monkeypatch):
    from dataforge_workbench.impact import xray

    original = _write(tmp_path / "model.safetensors", w=("F32", (), [1]))
    replacement = _write(tmp_path / "replacement.safetensors", w=("F32", (), [2]))
    load_checkpoint = xray._checkpoint

    def replace_after_hash(*args, **kwargs):
        replacement.replace(original)
        return load_checkpoint(*args, **kwargs)

    monkeypatch.setattr(xray, "_checkpoint", replace_after_hash)
    with pytest.raises(ValueError, match="Artifact file changed while reading"):
        inspect_model_xray(original)
