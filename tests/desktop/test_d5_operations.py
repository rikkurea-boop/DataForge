from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from dataforge_workbench.artifacts.local import LocalArtifactStore
from dataforge_workbench.artifacts.record_ndjson import RecordNDJSONWriter
from dataforge_workbench.cli.single_node import init_workspace
from dataforge_workbench.datasets import (
    DatasetExportStage,
    DatasetSplitConfig,
    DatasetSplitStage,
    DeterministicQAStage,
    TrainingCandidateStage,
)
from dataforge_workbench.desktop.adapter import DesktopAdapter
from dataforge_workbench.desktop.data_pages import DatasetReviewService
from dataforge_workbench.desktop.errors import ProtocolFault
from dataforge_workbench.desktop.protocol import DesktopRequest
from dataforge_workbench.domain.artifact import Artifact
from dataforge_workbench.domain.record import Record
from dataforge_workbench.media.models import RecordArtifact
from dataforge_workbench.state import SQLiteStateRepository


def _workspace(tmp_path: Path, texts: list[str]) -> tuple[Path, str, str]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    init_workspace(workspace)
    store = LocalArtifactStore(workspace / "artifacts", create=False)
    asset_id = "d5-source-asset"
    temp = store.put_temp()
    writer = RecordNDJSONWriter(temp)
    for index, text in enumerate(texts):
        writer.write(Record(f"d5-record-{index:04d}", asset_id, text, (), {}, {}, {}))
    temp.close()
    source_ref = store.publish_atomic(temp, artifact_id="d5:source-records:initial")
    source_artifact = Artifact(
        artifact_id=source_ref.artifact_id,
        content_hash=source_ref.content_hash,
        size_bytes=store.stat(source_ref).size_bytes,
        media_type="application/x-ndjson",
        schema_id="dataforge.record.ndjson",
        schema_version="1",
        source_asset_id=asset_id,
        metadata={"record_count": len(texts)},
    )
    source = RecordArtifact(asset_id, source_artifact, source_ref, len(texts))
    candidate = next(TrainingCandidateStage(store).process([source], None))
    qa, accepted = list(DeterministicQAStage(store).process([candidate], None))
    split = next(
        DatasetSplitStage(
            store,
            DatasetSplitConfig(train_basis_points=10000, validation_basis_points=0, test_basis_points=0),
        ).process([accepted], None)
    )
    exports = list(DatasetExportStage(store).process([accepted, split], None))
    with SQLiteStateRepository(workspace / "state" / "dataforge.sqlite") as state:
        for artifact in [source_artifact, candidate.artifact, qa.artifact, accepted.artifact, split.artifact, *(item.artifact for item in exports)]:
            state.register_artifact(artifact)
    dataset = DatasetReviewService(workspace / "state" / "dataforge.sqlite", workspace / "artifacts").dataset_list(limit="20", cursor="")
    manifest = next(item for item in dataset["datasets"] if item["verification_state"] == "VALID")
    return workspace, manifest["manifest_artifact_id"], manifest["manifest_content_hash"]


def _request(workspace: Path, method: str, **payload: str) -> DesktopRequest:
    return DesktopRequest(str(uuid4()), method, {"workspace": str(workspace), **payload})


def test_search_uses_canonical_lexical_results_with_bound_pagination(tmp_path: Path) -> None:
    workspace, manifest_id, manifest_hash = _workspace(
        tmp_path, [f"alpha shared token record {index}" for index in range(24)]
    )
    adapter = DesktopAdapter(start_workers=False)
    payload = {
        "manifest_artifact_id": manifest_id,
        "manifest_content_hash": manifest_hash,
        "query": "alpha shared",
        "limit": "10",
        "cursor": "",
    }

    first = adapter.dispatch(_request(workspace, "search.query", **payload))
    second = adapter.dispatch(
        _request(workspace, "search.query", **{**payload, "cursor": first["page"]["next_cursor"]})
    )

    assert len(first["results"]) == len(second["results"]) == 10
    assert first["page"]["next_cursor"]
    assert first["dataset_id"] == second["dataset_id"]
    assert {row["record_id"] for row in first["results"]}.isdisjoint(
        row["record_id"] for row in second["results"]
    )
    assert all(row["source_asset_id"] == "d5-source-asset" for row in first["results"])
    assert "answer" not in first and "index_identity" not in first


def test_search_empty_results_and_manifest_identity_mismatch_fail_closed(tmp_path: Path) -> None:
    workspace, manifest_id, manifest_hash = _workspace(tmp_path, ["alpha source text"])
    adapter = DesktopAdapter(start_workers=False)
    request = {
        "manifest_artifact_id": manifest_id,
        "manifest_content_hash": manifest_hash,
        "query": "absent-term",
        "limit": "20",
        "cursor": "",
    }
    empty = adapter.dispatch(_request(workspace, "search.query", **request))
    assert empty["results"] == []
    assert empty["page"]["end"] is True
    with pytest.raises(ProtocolFault) as mismatch:
        adapter.dispatch(
            _request(workspace, "search.query", **{**request, "manifest_content_hash": "sha256:wrong"})
        )
    assert mismatch.value.code == "DF477"


def test_export_deep_verifies_uses_native_root_and_never_overwrites(tmp_path: Path) -> None:
    workspace, manifest_id, manifest_hash = _workspace(tmp_path, ["alpha source text"])
    destination = tmp_path / "picked"
    destination.mkdir()
    adapter = DesktopAdapter(start_workers=False)
    prepare = adapter.dispatch(
        _request(workspace, "export.prepare", manifest_artifact_id=manifest_id, manifest_content_hash=manifest_hash)
    )
    assert prepare["verification_state"] == "VALID"
    assert prepare["quality_ceiling"] == "SILVER"

    result = adapter.dispatch(
        _request(workspace, "export.run", manifest_artifact_id=manifest_id, manifest_content_hash=manifest_hash, destination_root=str(destination))
    )
    output = destination / result["output_name"]
    assert result["result"] == "TECHNICAL EXPORT SUCCESS"
    assert result["overwrite"] is False
    assert sorted(path.name for path in output.iterdir()) == ["manifest.json", "test.jsonl", "train.jsonl", "validation.jsonl"]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_id"] == result["dataset_id"]

    with pytest.raises(ProtocolFault) as collision:
        adapter.dispatch(
            _request(workspace, "export.run", manifest_artifact_id=manifest_id, manifest_content_hash=manifest_hash, destination_root=str(destination))
        )
    assert collision.value.code == "DF612"
    assert (output / "manifest.json").is_file()


def test_export_rejects_symlink_destination_root(tmp_path: Path) -> None:
    workspace, manifest_id, manifest_hash = _workspace(tmp_path, ["alpha source text"])
    picked = tmp_path / "picked"
    picked.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(picked, target_is_directory=True)
    with pytest.raises(ProtocolFault) as fault:
        DesktopAdapter(start_workers=False).dispatch(
            _request(workspace, "export.run", manifest_artifact_id=manifest_id, manifest_content_hash=manifest_hash, destination_root=str(alias))
        )
    assert fault.value.code == "DF601"
    assert list(picked.iterdir()) == []


def test_diagnostics_are_read_only_bounded_and_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataforge_workbench.desktop.capabilities as capabilities_module

    monkeypatch.setattr(
        capabilities_module,
        "application_support_dir",
        lambda: tmp_path / "isolated-application-support",
    )
    workspace, _manifest_id, _manifest_hash = _workspace(tmp_path, ["secret source text"])
    db = workspace / "state" / "dataforge.sqlite"
    before = db.read_bytes()
    adapter = DesktopAdapter(start_workers=False)

    status = adapter.dispatch(_request(workspace, "diagnostics.status"))
    doctor = adapter.dispatch(_request(workspace, "diagnostics.doctor"))
    verify = adapter.dispatch(_request(workspace, "diagnostics.verify", kind="artifact", identifier="unknown-artifact"))

    assert status["schema_version"] == "dataforge.diagnostics.v1"
    assert len(doctor["reports"]) == 2
    assert {item["id"] for item in doctor["capabilities"]} == {
        "documents", "media", "asr", "text", "subtitle"
    }
    assert "DF231" in json.dumps(doctor["capabilities"])
    assert doctor["safe_fix_candidate_count"] >= 0
    assert verify["command"] == "verify"
    rendered = json.dumps([status, doctor, verify], sort_keys=True)
    assert "secret source text" not in rendered
    assert str(workspace) not in rendered
    assert db.read_bytes() == before


def test_diagnostic_safe_fix_requires_explicit_bounded_confirmation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace, _manifest_id, _manifest_hash = _workspace(tmp_path, ["alpha source text"])
    import dataforge_workbench.diagnostics.engine as engine_module
    import dataforge_workbench.diagnostics.fixes as fixes_module
    from dataforge_workbench.diagnostics.catalog import make_finding
    from dataforge_workbench.diagnostics.report import DiagnosticReport

    calls: list[str] = []
    original_doctor = engine_module.DiagnosticEngine.doctor
    monkeypatch.setattr(
        engine_module.DiagnosticEngine,
        "doctor",
        lambda self, **kwargs: DiagnosticReport.build(
            "doctor",
            findings=(make_finding("DF014", evidence={"stage_signature": "sig", "producer_stage_execution_id": "stage", "cache_created_at": "now"}),),
        ),
    )
    monkeypatch.setattr(
        fixes_module,
        "apply_stale_cache_fix",
        lambda state_db, finding: (calls.append(finding.code) or make_finding("DF020")),
    )
    result = DesktopAdapter(start_workers=False).dispatch(
        _request(workspace, "diagnostics.fix_safe", confirmation="REVALIDATE_STALE_CACHE_MAPPINGS", expected_count="1")
    )
    assert calls == ["DF014"]
    assert result["applied_count"] == 1

    monkeypatch.setattr(engine_module.DiagnosticEngine, "doctor", original_doctor)
    with pytest.raises(ProtocolFault) as fault:
        DesktopAdapter(start_workers=False).dispatch(
            _request(workspace, "diagnostics.fix_safe", confirmation="REVALIDATE_STALE_CACHE_MAPPINGS", expected_count="1")
        )
    assert fault.value.code == "DF618"
