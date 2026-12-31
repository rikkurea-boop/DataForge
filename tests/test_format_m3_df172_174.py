"""Tests for DF-172 (isolated worker), DF-173 (group int8 codec & loader), DF-174 (Pareto search)."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest

from dataforge_workbench.converter.formats.loader import LazyTensorLoader
from dataforge_workbench.converter.formats.pareto import (
    BudgetConstraints,
    CandidateResult,
    select_pareto_candidates,
)
from dataforge_workbench.converter.formats.quant_codec import (
    compute_quant_error,
    dequantize_group_int8,
    encode_from_floats,
    is_sensitive_tensor,
    quantize_group_int8,
)
from dataforge_workbench.converter.formats.sdk import compute_adapter_digest
from dataforge_workbench.converter.formats.worker import isolation_supported, run_isolated_adapter

_DFX2 = Path(__file__).resolve().parents[1] / "examples" / "custom_format_adapter" / "dfx2_adapter.py"


@pytest.mark.skipif(os.name == "nt", reason="POSIX rlimit isolation only available on Darwin/Linux")
def test_df172_isolated_worker_probe_and_conformance():
    caps = isolation_supported()
    assert caps["subprocess_isolation"] is True
    assert caps["json_specs_always_allowed"] is True

    digest = compute_adapter_digest(_DFX2)
    res = run_isolated_adapter(_DFX2, digest, action="probe", timeout_seconds=10.0)
    assert res["ok"] is True
    assert res["format_ref"] == "example.dfx2_zlib@1.0.0"

    conf = run_isolated_adapter(_DFX2, digest, action="conformance", timeout_seconds=10.0)
    assert conf["ok"] is True
    assert conf["output_bytes"] > 0


@pytest.mark.skipif(os.name == "nt", reason="POSIX rlimit isolation only available on Darwin/Linux")
def test_df172_worker_rejects_tampered_digest_and_escape_and_timeout(tmp_path: Path):
    bad = run_isolated_adapter(_DFX2, "0" * 64, action="probe")
    assert bad["ok"] is False
    assert bad["error_code"] == "ADAPTER_DIGEST_MISMATCH"

    # Path escape rejected
    allowed = tmp_path / "ws"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    digest = compute_adapter_digest(_DFX2)
    esc = run_isolated_adapter(_DFX2, digest, staging_dir=outside, allowed_root=allowed, action="probe")
    assert esc["ok"] is False
    assert esc["error_code"] == "PATH_OUTSIDE_WORKSPACE"

    # Hanging adapter killed cleanly without crashing host
    hang = tmp_path / "hang_adapter.py"
    hang.write_text("import time\ndef build_adapter():\n    time.sleep(10)\n", encoding="utf-8")
    hang_digest = compute_adapter_digest(hang)
    timed = run_isolated_adapter(hang, hang_digest, action="probe", timeout_seconds=0.5)
    assert timed["ok"] is False
    assert timed["error_code"] == "WORKER_TIMEOUT"


def test_df173_group_int8_codec_and_loader(tmp_path: Path):
    # Tail group (70 elements, group_size=64 -> tail=6)
    vals = [float(i - 35) * 0.05 for i in range(70)]
    raw_f32 = encode_from_floats(vals, "F32")
    blob = quantize_group_int8(raw_f32, "F32", group_size=64)
    decoded, meta = dequantize_group_int8(blob)
    assert meta["tail_group_size"] == 6
    assert meta["rounding_mode"] == "round_half_to_even"
    err = compute_quant_error(raw_f32, decoded, "F32")
    assert err["cosine_similarity"] > 0.999
    assert err["rmse"] < 0.02

    # Non-finite rejection vs preservation
    bad_vals = [1.0, float("nan"), -2.0]
    raw_bad = encode_from_floats(bad_vals, "F32")
    with pytest.raises(ValueError, match="Non-finite"):
        quantize_group_int8(raw_bad, "F32", non_finite_policy="reject")
    blob_nf = quantize_group_int8(raw_bad, "F32", non_finite_policy="preserve_fp32")
    _, meta_nf = dequantize_group_int8(blob_nf)
    assert meta_nf["overrides"]["1"] == "nan"

    # Sensitive tensor detection
    assert is_sensitive_tensor("model.layers.0.input_layernorm.weight") is True
    assert is_sensitive_tensor("model.layers.0.mlp.down_proj.weight") is False

    # LazyTensorLoader end-to-end
    norm_raw = encode_from_floats([1.0, 1.0, 1.0, 1.0], "BF16")
    mlp_raw = encode_from_floats([float(i) * 0.01 for i in range(64)], "F16")
    header = {
        "model.norm.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, len(norm_raw)]},
        "model.layers.0.mlp.up_proj.weight": {"dtype": "F16", "shape": [64], "data_offsets": [len(norm_raw), len(norm_raw) + len(mlp_raw)]},
    }
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw_hdr += b" " * (-len(raw_hdr) % 8)
    st_path = tmp_path / "mini.safetensors"
    st_path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + norm_raw + mlp_raw)

    loader = LazyTensorLoader(st_path)
    caps = loader.capabilities()
    assert caps["can_store"] is True and caps["native_runtime_verified"] is False
    norm_res = loader.simulate_group_int8("model.norm.weight")
    assert norm_res["mode"] == "preserved_original"
    assert norm_res["cosine_similarity"] == 1.0
    mlp_res = loader.simulate_group_int8("model.layers.0.mlp.up_proj.weight", group_size=64)
    assert mlp_res["mode"] == "qint8_g64"
    assert mlp_res["cosine_similarity"] > 0.999


def test_df174_pareto_filtering_and_rejection():
    c_base = CandidateResult(id="raw_fp16", format_ref="builtin.indexed_default@1.0.0", spec={}, disk_bytes=1000, quality_score=1.0, latency_ms=10.0)
    c_zlib = CandidateResult(id="zlib_mix", format_ref="builtin.moe_cold@1.0.0", spec={}, disk_bytes=700, quality_score=1.0, latency_ms=12.0)
    c_lossy = CandidateResult(id="qint8_bad", format_ref="custom.q8@1.0.0", spec={}, disk_bytes=400, quality_score=0.80, latency_ms=9.0)
    c_missing = CandidateResult(id="missing_q", format_ref="custom.m@1.0.0", spec={}, disk_bytes=300, quality_score=None)

    res = select_pareto_candidates(
        [c_base, c_zlib, c_lossy, c_missing],
        BudgetConstraints(max_disk_bytes=800, min_quality_score=0.95),
        baseline_id="raw_fp16",
    )
    assert res["status"] == "SELECTED"
    assert res["winner"]["id"] == "zlib_mix"
    rejected_ids = {r["id"] for r in res["rejected"]}
    assert rejected_ids == {"raw_fp16", "qint8_bad", "missing_q"}

    # No candidate passes -> keep original model
    empty_res = select_pareto_candidates(
        [c_base, c_lossy],
        BudgetConstraints(max_disk_bytes=200, min_quality_score=0.99),
    )
    assert empty_res["status"] == "NO_CANDIDATE_PASSED"
    assert empty_res["winner"] is None
    assert empty_res["rollback_plan"]["action"] == "keep_original_model"
