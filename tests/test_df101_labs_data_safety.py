"""Regression tests for DF-101: data safety in Auto Repair, MergeKit Preview, and Multi-Adapter."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import struct
import threading
from pathlib import Path

import pytest
from dataforge_workbench.labs.auto_repair import AutoRepairEngine, RepairConflictError
from dataforge_workbench.labs.mergekit_preview import execute_merge_preview_on_copy
from dataforge_workbench.labs.multi_adapter import AdapterSpec, compose_adapters
from dataforge_workbench.sdk import DataForgeSDK
from dataforge_workbench.studio.lora_surgery import merge_lora_safetensors_adapters


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_peft_lora(path: Path, *, a_vals: tuple[float, float], b_vals: tuple[float, float]) -> str:
    header: dict[str, object] = {}
    data = bytearray()
    stem = "base_model.model.layers.0.q_proj"
    for side, shape, vals in (("A", [1, 2], a_vals), ("B", [2, 1], b_vals)):
        start = len(data)
        data.extend(struct.pack("<2f", *vals))
        header[f"{stem}.lora_{side}.weight"] = {
            "shape": shape,
            "dtype": "F32",
            "data_offsets": [start, len(data)],
        }
    blob = json.dumps(header).encode("utf-8")
    blob += b" " * (-len(blob) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)
    return _sha256(path)


def _merge_config() -> dict[str, object]:
    return {
        "merge_method": "linear",
        "dtype": "bfloat16",
        "models": [
            {"model_id": "org/a", "params_b": 4.0, "license": "apache-2.0", "weight": 0.5},
            {"model_id": "org/b", "params_b": 4.0, "license": "mit", "weight": 0.5},
        ],
    }


def test_auto_repair_refuses_overwrite_of_external_change_b(tmp_path: Path) -> None:
    live = tmp_path / "artifact.bin"
    live.write_bytes(b"v0-initial")
    engine = AutoRepairEngine(tmp_path / "repairs")

    proposal = engine.propose_repair(
        "prop-A",
        live,
        repair_fn=lambda p: p.write_bytes(b"proposal-A"),
        regression_check_fn=lambda _a, _b: {"baseline_score": 0.5, "candidate_score": 0.9},
    )

    live.write_bytes(b"external-change-B")
    with pytest.raises(RepairConflictError, match="re-diff"):
        engine.promote("prop-A", confirm=True)

    assert live.read_bytes() == b"external-change-B"
    assert proposal.promoted is False
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_auto_repair_concurrent_promote_race(tmp_path: Path) -> None:
    live = tmp_path / "artifact.bin"
    live.write_bytes(b"v0-initial")
    engine = AutoRepairEngine(tmp_path / "repairs")

    for pid, payload in (("prop-A", b"payload-A"), ("prop-B", b"payload-B")):
        engine.propose_repair(
            pid,
            live,
            repair_fn=lambda p, data=payload: p.write_bytes(data),
            regression_check_fn=lambda _a, _b: {"baseline_score": 0.5, "candidate_score": 0.9},
        )

    barrier = threading.Barrier(2)
    outcomes: list[tuple[str, str]] = []
    lock = threading.Lock()

    def worker(pid: str) -> None:
        barrier.wait()
        try:
            engine.promote(pid, confirm=True)
            with lock:
                outcomes.append((pid, "ok"))
        except RepairConflictError:
            with lock:
                outcomes.append((pid, "conflict"))

    t1 = threading.Thread(target=worker, args=("prop-A",))
    t2 = threading.Thread(target=worker, args=("prop-B",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    statuses = sorted(status for _, status in outcomes)
    assert statuses == ["conflict", "ok"]
    winner = next(pid for pid, status in outcomes if status == "ok")
    assert live.read_bytes() == (b"payload-A" if winner == "prop-A" else b"payload-B")


def test_auto_repair_rejects_tampered_staged_candidate(tmp_path: Path) -> None:
    live = tmp_path / "artifact.bin"
    live.write_bytes(b"v0-initial")
    engine = AutoRepairEngine(tmp_path / "repairs")
    proposal = engine.propose_repair(
        "prop-A",
        live,
        repair_fn=lambda p: p.write_bytes(b"proposal-A"),
        regression_check_fn=lambda _a, _b: {"baseline_score": 0.5, "candidate_score": 0.9},
    )
    proposal.candidate_path.write_bytes(b"tampered-candidate")

    with pytest.raises(ValueError, match="candidate integrity"):
        engine.promote("prop-A", confirm=True)

    assert live.read_bytes() == b"v0-initial"
    assert proposal.promoted is False


def test_auto_repair_enospc_cleans_temp_and_preserves_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = tmp_path / "artifact.bin"
    live.write_bytes(b"v0-initial")
    engine = AutoRepairEngine(tmp_path / "repairs")
    proposal = engine.propose_repair(
        "prop-A",
        live,
        repair_fn=lambda p: p.write_bytes(b"proposal-A"),
        regression_check_fn=lambda _a, _b: {"baseline_score": 0.5, "candidate_score": 0.9},
    )

    def fail_enospc(_fd: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", fail_enospc)
    with pytest.raises(OSError) as exc_info:
        engine.promote("prop-A", confirm=True)
    assert exc_info.value.errno == errno.ENOSPC
    assert live.read_bytes() == b"v0-initial"
    assert proposal.promoted is False
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_auto_repair_undo_checks_backup_integrity_and_external_edits(tmp_path: Path) -> None:
    live = tmp_path / "artifact.bin"
    live.write_bytes(b"v0-initial")
    orig_sha = _sha256(live)
    engine = AutoRepairEngine(tmp_path / "repairs")
    proposal = engine.propose_repair(
        "prop-A",
        live,
        repair_fn=lambda p: p.write_bytes(b"proposal-A"),
        regression_check_fn=lambda _a, _b: {"baseline_score": 0.5, "candidate_score": 0.9},
    )
    engine.promote("prop-A", confirm=True)
    assert live.read_bytes() == b"proposal-A"

    # External edit B after promote must not be clobbered by undo.
    live.write_bytes(b"external-change-B")
    with pytest.raises(RepairConflictError, match="modified externally"):
        engine.undo("prop-A")
    assert live.read_bytes() == b"external-change-B"

    # Restore live to promoted A, then corrupt backup -> must refuse rollback.
    live.write_bytes(b"proposal-A")
    saved_backup = proposal.backup_path.read_bytes()
    proposal.backup_path.write_bytes(b"corrupt-backup")
    with pytest.raises(ValueError, match="Backup integrity"):
        engine.undo("prop-A")
    assert live.read_bytes() == b"proposal-A"

    # Missing backup -> must refuse rollback.
    proposal.backup_path.unlink()
    with pytest.raises(FileNotFoundError, match="Backup artifact not found"):
        engine.undo("prop-A")
    assert live.read_bytes() == b"proposal-A"

    # Restore valid backup -> clean happy-path rollback.
    proposal.backup_path.write_bytes(saved_backup)
    undone = engine.undo("prop-A")
    assert undone["restored"] is True
    assert undone["restored_sha256"] == orig_sha
    assert live.read_bytes() == b"v0-initial"


def test_auto_repair_undo_enospc_cleans_temp_and_preserves_promoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = tmp_path / "artifact.bin"
    live.write_bytes(b"v0-initial")
    engine = AutoRepairEngine(tmp_path / "repairs")
    proposal = engine.propose_repair(
        "prop-A",
        live,
        repair_fn=lambda p: p.write_bytes(b"proposal-A"),
        regression_check_fn=lambda _a, _b: {"baseline_score": 0.5, "candidate_score": 0.9},
    )
    engine.promote("prop-A", confirm=True)

    def fail_enospc(_fd: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", fail_enospc)
    with pytest.raises(OSError) as exc_info:
        engine.undo("prop-A")
    assert exc_info.value.errno == errno.ENOSPC
    assert live.read_bytes() == b"proposal-A"
    assert proposal.promoted is True
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_auto_repair_rejects_path_traversal_proposal_id(tmp_path: Path) -> None:
    live = tmp_path / "artifact.bin"
    live.write_bytes(b"v0")
    engine = AutoRepairEngine(tmp_path / "repairs")
    for bad_id in ("", ".", "..", "../escape", "sub/dir", "sub\\dir"):
        with pytest.raises(ValueError, match="Invalid proposal_id"):
            engine.propose_repair(
                bad_id,
                live,
                repair_fn=lambda p: p.write_bytes(b"x"),
                regression_check_fn=lambda _a, _b: {"baseline_score": 0.5, "candidate_score": 0.9},
            )


def test_mergekit_preview_isolates_duplicate_basenames_and_refuses_overwrite(tmp_path: Path) -> None:
    d1 = tmp_path / "dir_a"
    d2 = tmp_path / "dir_b"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "model.safetensors"
    f2 = d2 / "model.safetensors"
    f1.write_bytes(b"model-a-distinct-bytes")
    f2.write_bytes(b"model-b-distinct-bytes")
    sha1, sha2 = _sha256(f1), _sha256(f2)

    out_dir = tmp_path / "merge_out"
    report = execute_merge_preview_on_copy(
        _merge_config(),
        source_files={"org/a": f1, "org/b": f2},
        output_dir=out_dir,
    )

    assert report["copied_file_count"] == 2
    assert set(report["copied_output_hashes"].keys()) == {"org/a", "org/b"}
    assert report["copied_output_hashes"]["org/a"] == sha1
    assert report["copied_output_hashes"]["org/b"] == sha2

    copy_a = Path(report["copied_output_paths"]["org/a"])
    copy_b = Path(report["copied_output_paths"]["org/b"])
    assert copy_a != copy_b
    assert copy_a.is_file() and copy_b.is_file()
    assert _sha256(copy_a) == sha1
    assert _sha256(copy_b) == sha2
    assert _sha256(f1) == sha1 and _sha256(f2) == sha2

    # Re-running into the same output dir must refuse silent overwrite.
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        execute_merge_preview_on_copy(
            _merge_config(),
            source_files={"org/a": f1, "org/b": f2},
            output_dir=out_dir,
        )
    assert _sha256(copy_a) == sha1 and _sha256(copy_b) == sha2


def test_mergekit_preview_streams_sha256_without_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d1 = tmp_path / "m1"
    d2 = tmp_path / "m2"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "model.safetensors"
    f2 = d2 / "model.safetensors"
    # > 2 MiB to ensure multiple 1 MiB streaming chunks.
    f1.write_bytes(b"A" * (2 * 1024 * 1024 + 123))
    f2.write_bytes(b"B" * (2 * 1024 * 1024 + 456))
    expected_a = _sha256(f1)
    expected_b = _sha256(f2)

    def forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError(f"Unexpected full-file read_bytes() on {self}")

    monkeypatch.setattr(Path, "read_bytes", forbid_read_bytes)

    report = execute_merge_preview_on_copy(
        _merge_config(),
        source_files={"org/a": f1, "org/b": f2},
        output_dir=tmp_path / "stream_out",
    )
    assert report["copied_file_count"] == 2
    assert report["copied_output_hashes"]["org/a"] == expected_a
    assert report["copied_output_hashes"]["org/b"] == expected_b


def test_mergekit_preview_enospc_cleans_partial_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d1, d2 = tmp_path / "m1", tmp_path / "m2"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "model.safetensors"
    f2 = d2 / "model.safetensors"
    f1.write_bytes(b"alpha")
    f2.write_bytes(b"beta")

    def fail_enospc(_fd: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", fail_enospc)
    out_dir = tmp_path / "enospc_out"
    with pytest.raises(OSError) as exc_info:
        execute_merge_preview_on_copy(
            _merge_config(),
            source_files={"org/a": f1, "org/b": f2},
            output_dir=out_dir,
        )
    assert exc_info.value.errno == errno.ENOSPC
    copies = list((out_dir / "copies").rglob("model.safetensors"))
    assert copies == []


def test_multi_adapter_copy_mode_reports_honestly_and_delegates_real_merge(tmp_path: Path) -> None:
    src = tmp_path / "base.bin"
    src.write_bytes(b"base-placeholder")
    src_sha = _sha256(src)

    ad_a = tmp_path / "adapter_a.safetensors"
    ad_b = tmp_path / "adapter_b.safetensors"
    sha_a = _write_peft_lora(ad_a, a_vals=(1.0, 0.0), b_vals=(2.0, 0.0))
    sha_b = _write_peft_lora(ad_b, a_vals=(0.0, 1.0), b_vals=(0.0, 3.0))

    spec_a_lo = AdapterSpec("ad-a", "qwen3-4b", 1, ("q_proj",), 0.1, sha_a, 1.0)
    spec_a_hi = AdapterSpec("ad-a", "qwen3-4b", 1, ("q_proj",), 1.0, sha_a, 1.0)
    spec_b = AdapterSpec("ad-b", "qwen3-4b", 1, ("q_proj",), 0.5, sha_b, 1.0)

    # Default copy mode via SDK reports honestly that weights are NOT merged.
    sdk = DataForgeSDK()
    copy_lo = sdk.compose_adapters(
        [spec_a_lo, spec_b],
        work_dir=tmp_path / "copy_lo",
        source_artifact=src,
    )
    copy_hi = compose_adapters(
        [spec_a_hi, spec_b],
        work_dir=tmp_path / "copy_hi",
        source_artifact=src,
    )
    assert copy_lo["mode"] == "manifest_and_copy"
    assert copy_lo["weights_merged"] is False
    assert copy_hi["mode"] == "manifest_and_copy"
    assert copy_hi["weights_merged"] is False
    assert copy_lo["composition_digest"] != copy_hi["composition_digest"]
    assert _sha256(Path(copy_lo["composed_copy_path"])) == src_sha
    assert _sha256(Path(copy_hi["composed_copy_path"])) == src_sha

    # Passing adapter_paths without merge_weights=True fails closed.
    with pytest.raises(ValueError, match="merge_weights=True"):
        compose_adapters(
            [spec_a_lo, spec_b],
            work_dir=tmp_path / "bad_flag",
            source_artifact=src,
            adapter_paths={"ad-a": ad_a, "ad-b": ad_b},
        )

    # Requesting real merge without adapter_paths fails closed.
    with pytest.raises(ValueError, match="adapter_paths"):
        compose_adapters(
            [spec_a_lo, spec_b],
            work_dir=tmp_path / "missing_paths",
            source_artifact=src,
            merge_weights=True,
        )

    # Mismatched adapter SHA-256 fails closed.
    bad_spec = AdapterSpec("ad-a", "qwen3-4b", 1, ("q_proj",), 0.5, "f" * 64, 1.0)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        compose_adapters(
            [bad_spec, spec_b],
            work_dir=tmp_path / "bad_sha",
            source_artifact=src,
            merge_weights=True,
            adapter_paths={"ad-a": ad_a, "ad-b": ad_b},
        )

    # Real merge mode delegates to studio.lora_surgery and scale changes output bytes.
    merged_lo = sdk.compose_adapters(
        [spec_a_lo, spec_b],
        work_dir=tmp_path / "merge_lo",
        source_artifact=src,
        merge_weights=True,
        adapter_paths={"ad-a": ad_a, "ad-b": ad_b},
        merge_method="iso_c",
    )
    merged_hi = sdk.compose_adapters(
        [spec_a_hi, spec_b],
        work_dir=tmp_path / "merge_hi",
        source_artifact=src,
        merge_weights=True,
        adapter_paths={"ad-a": ad_a, "ad-b": ad_b},
        merge_method="iso_c",
    )
    assert merged_lo["mode"] == "lora_delta_merge"
    assert merged_lo["weights_merged"] is True
    assert merged_lo["artifact_kind"] == "dense_f32_lora_delta"
    assert merged_lo["composed_copy_path"] is None
    assert merged_lo["source_mutated"] is False
    assert _sha256(src) == src_sha

    out_lo = Path(merged_lo["merged_artifact_path"])
    out_hi = Path(merged_hi["merged_artifact_path"])
    assert out_lo.read_bytes() != out_hi.read_bytes()
    assert merged_lo["merged_artifact_sha256"] != merged_hi["merged_artifact_sha256"]

    # Cross-check against direct studio/lora_surgery output.
    ref_out = tmp_path / "ref_hi.safetensors"
    ref_receipt = merge_lora_safetensors_adapters(
        [ad_a, ad_b],
        ref_out,
        method="iso_c",
        scales=[1.0, 0.5],
        alpha=1.0,
    )
    assert merged_hi["merged_artifact_sha256"] == ref_receipt["output_digest"]
    assert out_hi.read_bytes() == ref_out.read_bytes()
