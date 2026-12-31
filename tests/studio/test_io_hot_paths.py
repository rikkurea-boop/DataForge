"""Correctness and deterministic I/O budgets for the optimized Studio hot paths."""

from __future__ import annotations

import json
import os
import struct
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import pytest

from dataforge_workbench.studio import service as service_module
from dataforge_workbench.studio.models import ContrastivePair, StudioRunRecord
from dataforge_workbench.studio.service import StudioService
from dataforge_workbench.studio.telemetry import consume_dataforge_event_lines, parse_dataforge_events
from dataforge_workbench.studio.weights_codec import _bf16_u16_to_float, _decode_float_slice


@pytest.mark.parametrize("container", [bytes, bytearray, memoryview])
def test_bulk_bf16_decode_preserves_every_bit_pattern(container):
    raw = struct.pack("<65536H", *range(65536)) + b"x"
    values = _decode_float_slice(container(raw), "BF16")
    # Compare float32 bits, including signed zeros, infinities and quieted NaNs.
    assert len(values) == 65536
    for bits, actual in enumerate(values):
        assert struct.pack("<f", actual) == struct.pack("<f", _bf16_u16_to_float(bits))
    assert _decode_float_slice(container(b""), "BF16") == []
    assert _decode_float_slice(container(b"x"), "BF16") == []


def _old_consume(buffer, chunk, *, flush=False):
    combined = buffer + chunk
    complete_lines = []
    while "\n" in combined:
        line, combined = combined.split("\n", 1)
        complete_lines.append(line)
    if flush and combined:
        complete_lines.append(combined)
        combined = ""
    if not complete_lines:
        return combined, []
    return combined, parse_dataforge_events("\n".join(complete_lines))


@pytest.mark.parametrize("chunk_size", [1, 7, 113, 65536])
def test_linear_telemetry_parser_matches_fragmented_legacy_stream(chunk_size):
    text = (
        '\nordinary log\r\n DATAFORGE_EVENT:{"stage":"start","text":"日本語"}\n'
        'DATAFORGE_EVENT:invalid\nDATAFORGE_EVENT:[]\n'
        'ordinary\u2028DATAFORGE_EVENT:{"stage":"step","value":0.3}\n'
    ) * 20 + 'DATAFORGE_EVENT:{"stage":"completed"}'
    old_buffer = new_buffer = ""
    for start in range(0, len(text), chunk_size):
        chunk = text[start:start + chunk_size]
        expected = _old_consume(old_buffer, chunk)
        actual = consume_dataforge_event_lines(new_buffer, chunk)
        assert actual == expected
        old_buffer, new_buffer = expected[0], actual[0]
    assert consume_dataforge_event_lines(new_buffer, "", flush=True) == _old_consume(old_buffer, "", flush=True)
    assert consume_dataforge_event_lines("", "", flush=True) == ("", [])


@pytest.fixture
def run_service(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "_RUN_SUMMARIES", OrderedDict())
    return StudioService(tmp_path)


def _run(run_id="run-a", **overrides):
    fields = dict(
        run_id=run_id, kind="finetune", status="completed", execution_mode="local",
        base_model="test/model", runtime_spec="local", created_at="2026-12-04T00:00:00Z",
        updated_at="2026-12-04T00:00:00Z", config_summary={"nested": ["original"]},
        events=({"stage": "train_step", "step": 1}, {"stage": "training_completed", "loss": 0.2}),
    )
    fields.update(overrides)
    return StudioRunRecord(**fields)


def _count_run_reads(monkeypatch, service):
    reads = []
    original = Path.read_text

    def counted(path, *args, **kwargs):
        if path.parent == service.runs_dir:
            reads.append(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    return reads


def test_run_summary_cache_reuses_files_across_services_without_sharing_mutable_results(run_service, monkeypatch):
    service = run_service
    service._save_run(_run())
    reads = _count_run_reads(monkeypatch, service)
    first = service.runs_list()
    expected = json.loads(json.dumps(first))
    first["runs"][0]["config_summary"]["nested"].append("mutated")
    first["runs"][0]["events"][0]["loss"] = 99
    assert StudioService(service.workspace).runs_list() == expected
    assert reads == ["run-a.json"] * (2 if os.name == "nt" else 1)
    assert expected["runs"][0]["event_count"] == 2
    assert len(service._load_run("run-a").events) == 2


def test_run_summary_cache_invalidates_same_size_rewrite_even_with_restored_mtime(run_service):
    service = run_service
    service._save_run(_run())
    service.runs_list()
    path = service.runs_dir / "run-a.json"
    before = path.stat()
    raw = path.read_bytes().replace(b'"loss": 0.2', b'"loss": 0.9')
    path.write_bytes(raw)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size
    assert service.runs_list()["runs"][0]["events"][0]["loss"] == 0.9


def test_run_summary_cache_detects_atomic_update_new_deleted_and_corrupt_runs(run_service):
    service = run_service
    run = _run()
    service._save_run(run)
    service.runs_list()
    service._save_run(replace(run, status="failed"))
    service._save_run(_run("run-b"))
    assert [r["run_id"] for r in service.runs_list()["runs"]] == ["run-a", "run-b"]
    assert service.runs_list()["runs"][0]["status"] == "failed"
    (service.runs_dir / "run-b.json").unlink()
    assert len(service.runs_list()["runs"]) == 1
    (service.runs_dir / "run-a.json").write_text("{")
    with pytest.raises(json.JSONDecodeError):
        service.runs_list()
    assert os.path.abspath(service.runs_dir / "run-a.json") not in service_module._RUN_SUMMARIES


def test_run_summary_cache_is_bounded_and_workspace_scoped(run_service, tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "_MAX_RUN_SUMMARIES", 2)
    for i in range(4):
        run_service._save_run(_run(f"run-{i}"))
    run_service.runs_list()
    expected_cache_size = 0 if os.name == "nt" else 2
    assert len(service_module._RUN_SUMMARIES) == expected_cache_size
    other = StudioService(tmp_path / "other")
    other._save_run(_run("run-3", status="failed"))
    assert other.runs_list()["runs"][0]["status"] == "failed"
    assert run_service.runs_list()["runs"][3]["status"] == "completed"
    assert len(service_module._RUN_SUMMARIES) == expected_cache_size


def test_run_changed_during_read_is_not_cached(run_service, monkeypatch):
    service = run_service
    service._save_run(_run())
    path = service.runs_dir / "run-a.json"
    original = Path.read_text
    updated = json.dumps(_run(status="failed").to_dict(), indent=2, ensure_ascii=False) + "\n"

    def changed_after_read(candidate, *args, **kwargs):
        text = original(candidate, *args, **kwargs)
        if candidate == path:
            # The read has closed its file. Model an external publisher without
            # re-entering the service's in-process run-record lock.
            service_module.atomic_write_text(path, updated)
        return text

    monkeypatch.setattr(Path, "read_text", changed_after_read)
    assert service.runs_list()["runs"][0]["status"] == "completed"
    assert not service_module._RUN_SUMMARIES
    monkeypatch.setattr(Path, "read_text", original)
    assert service.runs_list()["runs"][0]["status"] == "failed"


def test_run_summary_cache_skips_oversized_and_default_timestamps(run_service, monkeypatch):
    service = run_service
    monkeypatch.setattr(service_module, "_MAX_RUN_SUMMARY_CHARS", 64)
    service._save_run(_run())
    service.runs_list()
    assert not service_module._RUN_SUMMARIES
    monkeypatch.setattr(service_module, "_MAX_RUN_SUMMARY_CHARS", 65536)
    path = service.runs_dir / "run-a.json"
    raw = json.loads(path.read_text())
    raw.pop("created_at")
    path.write_text(json.dumps(raw))
    service.runs_list()
    assert not service_module._RUN_SUMMARIES


@pytest.mark.parametrize("trait", [None, "", "  ", "concise", " concise ", "missing", 123])
def test_pairs_listing_reads_once_and_preserves_trait_filter(run_service, monkeypatch, trait):
    service = run_service
    pairs = [ContrastivePair(pair_id=f"pair-{i}", trait=name, prompt="Question", positive_response="Yes", negative_response="No")
             for i, name in enumerate(["concise", "detailed", "concise"])]
    calls = []

    def listed(**kwargs):
        calls.append(kwargs)
        return pairs

    monkeypatch.setattr(service.pair_store, "list_pairs", listed)
    actual = service.pairs_list(trait=trait)
    target = trait.strip() if isinstance(trait, str) and trait.strip() else None
    expected = [pair.to_dict() for pair in pairs if target is None or pair.trait == target]
    assert actual == {"pairs": expected, "total": len(expected), "traits": ["concise", "detailed"]}
    assert calls == [{}]


def test_run_summary_cache_avoids_thrashing_beyond_capacity_and_bypasses_win32(run_service, monkeypatch):
    service = run_service
    for idx in range(129):
        service._save_run(_run(f"run-{idx:03d}", updated_at=f"2026-01-01T00:{idx // 60:02d}:{idx % 60:02d}Z"))

    reads = 0
    real_read_text = Path.read_text

    def counted_read_text(self: Path, *args, **kwargs):
        nonlocal reads
        if self.parent == service.runs_dir:
            reads += 1
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted_read_text)
    first = service.runs_list()
    assert len(first["runs"]) == 129
    assert reads == 129

    reads = 0
    second = service.runs_list()
    assert [item["run_id"] for item in second["runs"]] == [item["run_id"] for item in first["runs"]]
    if os.name == "nt":
        assert reads == 129
        assert not service_module._RUN_SUMMARIES
    else:
        # With capacity 128, the second scan needs only the evicted entry.
        assert reads == 1

    monkeypatch.setattr(service_module.sys, "platform", "win32")
    reads = 0
    third = service.runs_list()
    assert len(third["runs"]) == 129
    assert reads == 129
