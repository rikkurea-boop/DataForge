"""Tests for DF-168: Converter & Recipe integration with Model Format SDK."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from dataforge_workbench.converter.formats.bridge import (
    BUILTIN_SPECS,
    CODEC_VERSION,
    FormatBridgeError,
    build_default_registry,
    build_format_plan,
    get_format_schema_v1,
    inspect_format_artifact,
    restore_to_safetensors,
    run_format_conversion,
    translate_recipe_to_spec_rules,
    verify_format_output,
)
from dataforge_workbench.converter.models import ConvertRequest
from dataforge_workbench.converter.service import ModelConverterService


def _write_tiny_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> Path:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    cursor = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, payload) in tensors.items():
        end = cursor + len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, end]}
        chunks.append(payload)
        cursor = end
    raw_header = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    raw_header += b" " * (-len(raw_header) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(raw_header)))
        fh.write(raw_header)
        for c in chunks:
            fh.write(c)
    return path


def _tiny_model(tmp_path: Path) -> Path:
    src = tmp_path / "model.safetensors"
    return _write_tiny_safetensors(
        src,
        {
            "model.layers.0.router.weight": ("BF16", [2, 2], b"\x00\x3f\x00\x3f\x00\x3f\x00\x3f"),
            "model.layers.0.experts.0.weight": ("F16", [4], b"\x01\x02\x03\x04\x05\x06\x07\x08"),
            "model.empty": ("F32", [0], b""),
        },
        metadata={"author": "dataforge-test", "lang": "Tiếng Việt"},
    )


def test_schema_v1_and_default_registry():
    schema = get_format_schema_v1()
    assert schema["additionalProperties"] is False
    assert "rules" in schema["required"]
    reg = build_default_registry()
    for ref_str in BUILTIN_SPECS:
        adapter = reg.resolve(ref_str)
        assert adapter.random_access is True


def test_plan_run_verify_restore_roundtrip(tmp_path: Path):
    src = _tiny_model(tmp_path)
    out = tmp_path / "packed.dfidx"
    restored = tmp_path / "restored.safetensors"

    plan1 = build_format_plan(src, format_ref="builtin.moe_cold@1.0.0")
    plan2 = build_format_plan(src, format_ref="builtin.moe_cold@1.0.0")
    assert plan1["plan_digest"] == plan2["plan_digest"]
    assert plan1["codec_version"] == CODEC_VERSION
    assert plan1["rule_matches"] == [1, 1]

    receipt = run_format_conversion(
        src,
        out,
        format_ref="builtin.moe_cold@1.0.0",
        expected_plan_digest=plan1["plan_digest"],
    )
    assert receipt["status"] == "completed"
    assert receipt["verified"] is True
    assert receipt["plan_digest"] == plan1["plan_digest"]

    ver = verify_format_output(out, source_path=src, mode="lossless")
    assert ver["status"] == "PASS"
    assert ver["tensor_count"] == 3

    insp = inspect_format_artifact(out)
    assert insp["container"] == "indexed_v1"
    assert insp["tensor_count"] == 3

    restore_to_safetensors(out, restored)
    assert restored.exists()
    ver2 = inspect_format_artifact(restored)
    assert ver2["container"] == "safetensors"
    assert ver2["tensor_count"] == 3


def test_rejects_stale_plan_and_preset_conflict(tmp_path: Path):
    src = _tiny_model(tmp_path)
    out = tmp_path / "out.dfidx"

    with pytest.raises(FormatBridgeError) as exc_conflict:
        build_format_plan(src, format_ref="builtin.indexed_default@1.0.0", preset_id="gguf_q4_k_m")
    assert exc_conflict.value.code == "RECIPE_SPEC_CONFLICT"

    with pytest.raises(FormatBridgeError) as exc_stale:
        run_format_conversion(
            src,
            out,
            format_ref="builtin.indexed_default@1.0.0",
            expected_plan_digest="0" * 64,
        )
    assert exc_stale.value.code == "PLAN_STALE"
    assert not out.exists()


def test_recipe_translation_guards_lossy_and_missing_codec():
    lossy_recipe = {
        "id": "unsloth_dynamic_q4",
        "base_quantization": "Q4_K_M",
        "rules": [{"pattern": "*.ffn.*", "target_dtype": "Q4_K_M"}],
    }
    with pytest.raises(FormatBridgeError) as exc_lossy:
        translate_recipe_to_spec_rules(lossy_recipe, allow_lossy=False)
    assert exc_lossy.value.code == "LOSSY_UNAPPROVED"

    spec, snap = translate_recipe_to_spec_rules(lossy_recipe, allow_lossy=True)
    assert snap["lossy_acknowledged"] is True
    assert spec["rules"][0]["codec"] == "zlib"

    bad_codec_recipe = {
        "id": "bad_codec",
        "base_quantization": "F16",
        "rules": [{"pattern": "*.attn.*", "target_dtype": "ALIEN_QUANT_99"}],
    }
    with pytest.raises(FormatBridgeError) as exc_codec:
        translate_recipe_to_spec_rules(bad_codec_recipe)
    assert exc_codec.value.code == "CODEC_MISSING"


def test_service_routes_format_ref_without_enum_coercion(tmp_path: Path):
    src = _tiny_model(tmp_path)
    out = tmp_path / "svc.dfidx"
    svc = ModelConverterService()

    pf = svc.preflight(ConvertRequest(source_path=src, format_ref="builtin.moe_cold@1.0.0"))
    assert pf.ok is True

    dry = svc.run_sync(ConvertRequest(source_path=src, format_ref="builtin.moe_cold@1.0.0", dry_run=True))
    assert dry.success is True
    assert dry.dry_run is True
    assert dry.backend == "format_sdk"
    assert "plan_digest" in dry.plan

    res = svc.run_sync(
        ConvertRequest(
            source_path=src,
            output_path=out,
            format_ref="builtin.moe_cold@1.0.0",
            options={"expected_plan_digest": dry.plan["plan_digest"]},
        )
    )
    assert res.success is True
    assert res.backend == "format_sdk"
    assert out.exists()

    bad = svc.run_sync(
        ConvertRequest(
            source_path=src,
            output_path=tmp_path / "bad.dfidx",
            format_ref="unknown.nope@1.0.0",
        )
    )
    assert bad.success is False
    assert bad.metadata.get("error_code") == "FORMAT_UNKNOWN"
